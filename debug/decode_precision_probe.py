"""
Decoding precision probe (plans/latent_plan.md, phase 1, topic 2): what decoding a VAE's μ in TF32 costs against true fp32.

Each RIR of the diffusion split's validation set is encoded once, in TF32 as a diffusion run encodes, and its μ decoded three
ways on the GPU:
- tf32: the process default, cuDNN's TF32 in every convolution (the decoder has no matrix multiply)
- fp32: the same decode inside cuDNN flags with allow_tf32 off and every other flag kept
- fp64: the decoder in float64, the reference; no double kernel runs in TF32

Reported, in report.txt under --out/<VAE ID>[_n<limit>]/, beside per_rir.csv and each scored decode's metrics_<decode>.csv:
- tf32 and fp32 against fp64: the error energy in dB of each RIR's energy, over the whole array and over the padding (after
  the native end); fp32 at the fp64 level shows the scoped flag gives true fp32
- each decode's padding level, in dB above the VAE's silence floor (vae_eval.py's padding level)
- each decode's time per RIR
- fp64 and tf32 scored against the references with the evaluation's own scoring: each metric's mean error, and per RIR the
  difference between the two decodes' values

TF32 must be on in this process, so it does not import vae/vae_eval.py, which turns it off at import.

CUDA_VISIBLE_DEVICES=0 python3 debug/decode_precision_probe.py --vae vae_Dec03_15-27-03_dsief06
"""

import argparse
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

# The tf32 decode needs TF32 on; the variable is read by the CUDA libraries, so it is checked before torch is imported
if os.environ.get('NVIDIA_TF32_OVERRIDE') is not None:
    raise RuntimeError(f'the tf32 decode needs NVIDIA_TF32_OVERRIDE unset; it is {os.environ["NVIDIA_TF32_OVERRIDE"]!r}')

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from evaluation.build_test_references import check_alignment, collect_metadata, collect_references
from evaluation.lib.result_writers import load_dry_signal, score_rows
from evaluation.run_evaluation import DEFAULT_SPEECH, build_tasks
from utils.acoustic_metrics import DEFAULT_OCTAVE_BANDS, DEFAULT_T60_FIT_RANGE
from vae.vae_data import _subset, build_vae_data
from vae.vae_handler import check_precision, load_vae

DECODES      = ('tf32', 'fp32', 'fp64')     # fp64 is the reference
COMPARED     = ('tf32', 'fp32')             # decodes measured against fp64
SCORED       = ('fp64', 'tf32')             # decodes scored against the references
READ_WORKERS = 16                           # DataLoader workers reading the references, as vae_eval.py
ERROR_FLOOR  = 1e-30                        # floor of an error-energy ratio before dB, for bit-identical decodes

# Scored metrics: those with _gen/_ref/_err columns, by the unit of their error; then those scored as one value
PREFIXED = {'t60': '%', 'edt': '%', 'c50': 'dB', 'c80': 'dB', 'drr': 'dB',
            **{f't60_band_{int(fc)}': '%' for fc in DEFAULT_OCTAVE_BANDS}}
PLAIN    = ('edc_distance', 'lsd_gen', 'lsd_ref', 'lsd_min', 'peak_shift_samples')

STEP1_NOTE = ('Per convolution against fp64, TF32 errs 2.9e-4 relative (-71 dB) and true fp32 4-7e-7 (-124 dB) '
              '(latent_diffusion_design_DETAILED.md, Step 1 measurements, Precision).')


# =============================================================================
# Arguments
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Decode a VAE\'s validation μ in TF32, true fp32 and fp64; compare and score.')
    parser.add_argument('--vae', required=True, metavar='ID', help='a completed VAE, in outputs/vae/<ID>/')
    parser.add_argument('--limit', type=int, help='only the first n validation RIRs, for a flow check')
    parser.add_argument('--batch-size', type=int, default=64, help='RIRs per decoding batch')
    parser.add_argument('--workers', type=int, default=32, help='processes scoring pairs')
    parser.add_argument('--out', type=Path, default=Path('/home/yuvalmad/temp/decode_precision'), help='parent of the output')
    parser.add_argument('--overwrite', action='store_true', help='replace an existing output')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error(f'--limit must be at least 1, got {args.limit}')
    return args


# =============================================================================
# References
# =============================================================================

def read_references(dataset, limit) -> dict:
    """
    The validation references at native length with the per-pair columns scoring reads, in dataset order (as vae_eval.py
    reads them). Raises if rt60, c50 or drr is NaN in any row.
    """
    if limit:
        dataset = _subset(dataset, np.arange(min(limit, len(dataset))), dataset.split_name)
    metadata = collect_metadata(dataset)
    for key in ('rt60', 'c50', 'drr'):
        missing = int(np.isnan(metadata[key]).sum())
        if missing:
            raise ValueError(f'{key} is NaN in {missing:,} of {len(dataset):,} rows')
    collected = collect_references(dataset, READ_WORKERS)
    check_alignment(metadata, collected)
    return {**metadata, **{k: v for k, v in collected.items() if k not in ('sample_id', 'rt60_served')}}


def at_length(refs, n: int) -> np.ndarray:
    """References zero-padded or cropped at the end to n samples, as the dataset crops: [B, n] float32."""
    out = np.zeros((len(refs), n), dtype=np.float32)
    for i, ref in enumerate(refs):
        m = min(len(ref), n)
        out[i, :m] = ref[:m]
    return out


# =============================================================================
# Decoding
# =============================================================================

def true_fp32_convs():
    """cuDNN with TF32 off and its other flags as they are: torch.backends.cudnn.flags sets every flag it is not given to its
    own default, enabled=False among them."""
    c = torch.backends.cudnn
    return c.flags(enabled=c.enabled, benchmark=c.benchmark, benchmark_limit=c.benchmark_limit,
                   deterministic=c.deterministic, allow_tf32=False)


def timed(fn):
    """fn's output and its GPU time in seconds."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - started


def batch_measures(y: dict, ends: torch.Tensor, floor: float) -> dict:
    """
    Per RIR of one batch: tf32's and fp32's error energy against fp64 in dB of the fp64 decode's energy, over the array and
    over the padding; each decode's padding level in dB above the floor's power per sample. NaN without padding.

    Args:
        y:     decoded [B, N] per decode
        ends:  [B] native ends, at most N
        floor: the silence floor's power per sample
    """
    ref = y['fp64']                                                                         # [B, N] float64
    pad = torch.arange(ref.shape[-1], device=ref.device) >= ends[:, None]                   # [B, N]
    has_pad = pad.any(-1)
    energy = ref.square().sum(-1)                                                           # [B]
    out = {}
    for name in COMPARED:
        err = (y[name].double() - ref).square()                                             # [B, N]
        out[f'{name}_err_db'] = 10 * torch.log10((err.sum(-1) / energy).clamp_min(ERROR_FLOOR))
        pad_err = 10 * torch.log10(((err * pad).sum(-1) / energy).clamp_min(ERROR_FLOOR))
        out[f'{name}_pad_err_db'] = pad_err.masked_fill(~has_pad, float('nan'))
    for name in DECODES:
        power = (y[name].double().square() * pad).sum(-1) / pad.sum(-1).clamp_min(1)
        out[f'{name}_pad_level_db'] = (10 * torch.log10(power / floor)).masked_fill(~has_pad, float('nan'))
    return {k: v.cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def decode_all(model, model64, cfg: dict, refs: dict, batch_size: int, device) -> tuple:
    """
    Encode every reference at N samples in TF32 and decode μ three ways (DECODES).

    Returns:
        (decoded {SCORED decode: [n, N], float64 for fp64, float32 otherwise}, per-RIR measures as a DataFrame,
         ms per RIR {decode: float})
    """
    n, floor = cfg['signal']['N'], 10 ** (cfg['loss']['floor_db'] / 10) / cfg['signal']['N']
    references = refs['references']
    decoded = {name: np.zeros((len(references), n), dtype=np.float64 if name == 'fp64' else np.float32) for name in SCORED}
    seconds, sizes, rows = {name: [] for name in DECODES}, [], []
    decoders = {'tf32': lambda mu: model.decode(mu),
                'fp32': lambda mu: _in_true_fp32(model.decode, mu),
                'fp64': lambda mu: model64.decode(mu.double())}

    for start in tqdm(range(0, len(references), batch_size), desc='decoding'):
        chunk = references[start:start + batch_size]
        rir = torch.from_numpy(at_length(chunk, n)).to(device)                              # [B, N]
        ends = torch.tensor([min(len(r), n) for r in chunk], device=device)                 # [B]
        mu, _ = model.encode(rir)                                                           # [B, C, T′]
        y = {}
        for name, decode in decoders.items():
            y[name], elapsed = timed(lambda: decode(mu))                                    # [B, N]
            seconds[name].append(elapsed)
            if name in decoded:
                decoded[name][start:start + len(chunk)] = y[name].cpu().numpy()
        sizes.append(len(chunk))
        rows.append(batch_measures(y, ends, floor))

    measures = pd.DataFrame({k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
    measures.insert(0, 'sample_id', refs['sample_id'])
    skip = 1 if len(sizes) > 1 else 0                                                       # the first batch warms up
    ms = {name: 1000 * sum(s[skip:]) / sum(sizes[skip:]) for name, s in seconds.items()}
    return decoded, measures, ms


def _in_true_fp32(fn, *args):
    with true_fp32_convs():
        return fn(*args)


# =============================================================================
# Scoring
# =============================================================================

def score(decoded: dict, refs: dict, sr: int, dry_signal, workers: int) -> dict:
    """Each SCORED decode against the references with the evaluation's scoring: {decode: per-RIR metrics DataFrame}."""
    frames = {}
    for name in SCORED:
        tasks, identities = build_tasks({'sample_id': refs['sample_id'], 'generated': decoded[name]}, refs)
        rows = score_rows(tasks, identities, sr, dry_signal, DEFAULT_OCTAVE_BANDS, tuple(DEFAULT_T60_FIT_RANGE),
                          workers=workers, desc=f'scoring {name}')
        frames[name] = pd.DataFrame(rows)
    return frames


def metric_table(frames: dict) -> pd.DataFrame:
    """
    Per metric: the mean error of fp64 and of tf32 against the references; per RIR |tf32 − fp64| in the error's unit (% of
    the reference for % metrics), as median, p95 and max; and the RIRs where one decode's value is NaN and the other's not.
    """
    a, b = frames['fp64'], frames['tf32']
    rows = []
    for prefix, unit in PREFIXED.items():
        error = f'{prefix}_perc' if unit == '%' else f'{prefix}_abs'
        delta = (b[f'{prefix}_gen'] - a[f'{prefix}_gen']).abs()
        if unit == '%':
            delta = delta / a[f'{prefix}_ref'].abs() * 100
        rows.append(_metric_row(f'{prefix} ({unit})', a[error], b[error], delta, a[f'{prefix}_gen'], b[f'{prefix}_gen']))
    for name in PLAIN:
        rows.append(_metric_row(name, a[name].abs(), b[name].abs(), (b[name] - a[name]).abs(), a[name], b[name]))
    return pd.DataFrame(rows)


def _metric_row(label, error_a, error_b, delta, value_a, value_b) -> dict:
    d = delta.dropna()
    return {'metric': label, 'mean_error_fp64': error_a.mean(), 'mean_error_tf32': error_b.mean(),
            'delta_median': d.median(), 'delta_p95': d.quantile(0.95), 'delta_max': d.max(),
            'nan_flips': int((value_a.isna() != value_b.isna()).sum())}


# =============================================================================
# Report
# =============================================================================

def spread_text(values) -> str:
    """Median, p95 and max over the defined values, and how many there are."""
    v = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
    if v.empty:
        return 'none defined'
    return f'median {v.median():8.2f}   p95 {v.quantile(0.95):8.2f}   max {v.max():8.2f}   ({len(v):,} RIRs)'


def report_text(header: dict, measures: pd.DataFrame, ms: dict, table: pd.DataFrame) -> str:
    lines = ['DECODING PRECISION PROBE', ''] + [f'{k:<14}{v}' for k, v in header.items()] + ['']

    lines += ['ERROR AGAINST FP64, dB of each RIR\'s energy', STEP1_NOTE]
    for name in COMPARED:
        lines.append(f'  {name}, whole array   {spread_text(measures[f"{name}_err_db"])}')
        lines.append(f'  {name}, padding       {spread_text(measures[f"{name}_pad_err_db"])}')
    lines.append('')

    lines.append('PADDING LEVEL, dB above the silence floor (0 = at the floor)')
    for name in DECODES:
        lines.append(f'  {name:<20}{spread_text(measures[f"{name}_pad_level_db"])}')
    diff = measures['tf32_pad_level_db'] - measures['fp64_pad_level_db']
    lines += [f'  {"tf32 - fp64":<20}{spread_text(diff)}', '']

    lines.append('DECODE TIME, ms per RIR (first batch excluded)')
    lines += [f'  {name:<6}{ms[name]:.3f}' for name in DECODES] + ['']

    lines += ['METRICS: mean error against the references; |tf32 - fp64| per RIR (% of the reference for % metrics)',
              f'  {"metric":<22}{"fp64":>10}{"tf32":>10}{"Δ median":>12}{"Δ p95":>12}{"Δ max":>12}{"NaN flips":>11}']
    for r in table.itertuples():
        lines.append(f'  {r.metric:<22}{r.mean_error_fp64:>10.4f}{r.mean_error_tf32:>10.4f}{r.delta_median:>12.5f}'
                     f'{r.delta_p95:>12.5f}{r.delta_max:>12.5f}{r.nan_flips:>11,}')
    return '\n'.join(lines) + '\n'


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    check_precision('tf32')
    device = torch.device('cuda')

    # ---------- VAE and output ----------
    model, cfg = load_vae(args.vae, device)
    model64 = load_vae(args.vae, device)[0].double()
    target = args.out / f'{args.vae}{f"_n{args.limit}" if args.limit else ""}'
    if target.exists() and not args.overwrite:
        raise FileExistsError(f'{target} exists; pass --overwrite to replace it')
    target.mkdir(parents=True, exist_ok=True)

    # ---------- References ----------
    val = build_vae_data(cfg, crop=False).val
    refs = read_references(val, args.limit)
    print(f'{args.vae}: {len(refs["references"]):,} of {len(val):,} validation RIRs on {torch.cuda.get_device_name()}')

    # ---------- Decode three ways ----------
    decoded, measures, ms = decode_all(model, model64, cfg, refs, args.batch_size, device)

    # ---------- Score fp64 and tf32 ----------
    frames = score(decoded, refs, cfg['signal']['sr'], load_dry_signal(DEFAULT_SPEECH, cfg['signal']['sr']), args.workers)
    table = metric_table(frames)

    # ---------- Write ----------
    identity = cfg['identity']
    header = {'VAE': f'{identity["id"]} ({identity["label"]}), sha256 {identity["sha256"][:12]}',
              'RIRs': f'{len(measures):,} of {len(val):,} validation',
              'GPU': f'{torch.cuda.get_device_name()} (capability {".".join(map(str, torch.cuda.get_device_capability()))})',
              'Encode': 'TF32 (process default)',
              'Decodes': 'tf32 default; fp32 cudnn.flags(allow_tf32=False, other flags kept); fp64 decoder in float64',
              'Batch': str(args.batch_size),
              'torch': torch.__version__,
              'Host': socket.gethostname(),
              'Created': datetime.now().astimezone().isoformat(timespec='seconds')}
    report = report_text(header, measures, ms, table)
    (target / 'report.txt').write_text(report)
    measures.to_csv(target / 'per_rir.csv', index=False)
    for name, frame in frames.items():
        frame.to_csv(target / f'metrics_{name}.csv', index=False)
    print(f'\n{report}\nwritten to {target}')


if __name__ == '__main__':
    main()
