"""
Measure what partial decay flattening does to the signal the model trains on.

Training multiplies each RIR by exp(k*t), with k = 3*ln(10)/rt60, to flatten its decay. The
exponent can be softened to exp(alpha*k*t): alpha 1 is the current full flattening, alpha 0 leaves
the RIR untouched. Two quantities decide what alpha to pick.

The first is the standard deviation. The diffusion schedule forms x_t = sqrt(a_t)*x_0 +
sqrt(1-a_t)*eps with eps standard normal, so what decides how much of the schedule carries signal
is sigma, the standard deviation of x_0. Each alpha therefore implies its own gain g = 1/median(sigma)
that puts the median RIR at sigma = 1.

The second is where the energy sits. Flattening multiplies the energy at time t by exp(2*alpha*k*t),
which at the median rt60 is a factor of 10^5 by the end of a reference's support. It therefore moves
the energy from the direct sound, where the references hold almost all of it, to the end of the
tail — and a uniform loss follows the energy. This reports the share of post-peak energy arriving
within 50 ms under each alpha, together with the clarity that share corresponds to, so the cost of
each exponent is visible next to its gain.

Usage:
  python3 debug/flatten_alpha_probe.py --run outputs/finished/Nov17_19-08-10_dsief08 --workers 16
  python3 debug/flatten_alpha_probe.py --run outputs/finished/Oct24_22-00-05_dsief08 --limit 2000
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from debug.sigma_gain_probe import build_train_mapping

# The exponents reported, from no flattening to the full exponent training uses now
DEFAULT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)

# The clarity boundary, so the early-energy share matches what C50 reads
CLARITY_MS = 50.0

# Set once per worker, so each row carries only its own values
_CTX = {}


# ------------------------------------------------------------------------
#                       Per-RIR measurement
# ------------------------------------------------------------------------

def _init_worker(rir_root: str, sr_target: int, sample_max_sec: float, alphas: tuple):
    _CTX.update(rir_root=rir_root, sr_target=sr_target, alphas=alphas,
                max_len=int(sr_target * sample_max_sec))


def _load_rir(rel_path: str, channel: int):
    """One RIR as the dataset serves it: best channel, resampled, padded then cropped."""
    waveform, sr_orig = sf.read(os.path.join(_CTX['rir_root'], rel_path),
                                dtype='float32', always_2d=True)
    rir = torch.from_numpy(waveform[:, channel])                               # [time]
    if sr_orig != _CTX['sr_target']:
        import torchaudio
        rir = torchaudio.functional.resample(rir[None, :], sr_orig, _CTX['sr_target'])[0]

    max_len = _CTX['max_len']
    return torch.nn.functional.pad(rir, (0, max(0, max_len - rir.shape[-1])))[:max_len]


def _early_share(rir: torch.Tensor, sr: int) -> float:
    """Share of the post-peak energy arriving within CLARITY_MS of the peak."""
    peak = int(rir.abs().argmax())
    energy = rir[peak:].double() ** 2
    boundary = int(sr * CLARITY_MS / 1000.0)
    total = float(energy.sum())
    return float(energy[:boundary].sum()) / total if total > 0 else float('nan')


def _measure(task):
    """(sigma, early-energy share) for every alpha, or NaNs when the file cannot be read."""
    rel_path, channel, rt60 = task
    alphas = _CTX['alphas']
    try:
        rir = _load_rir(rel_path, int(channel))
    except Exception:
        return np.full((len(alphas), 2), np.nan)

    sr = _CTX['sr_target']
    t = torch.arange(rir.shape[-1], dtype=torch.float64) / sr                  # [time] seconds
    k = 3.0 * np.log(10.0) / float(rt60)

    rows = []
    for alpha in alphas:
        scaled = rir.double() * torch.exp(alpha * k * t) if alpha else rir.double()
        rows.append((float(scaled.std()), _early_share(scaled, sr)))
    return np.asarray(rows)


def measure_split(mapping, rir_root, sr_target, sample_max_sec, alphas, workers) -> np.ndarray:
    """Every RIR's sigma and early-energy share under every alpha, shaped [rows, alphas, 2]."""
    tasks = list(zip(mapping['rir_path'], mapping['best_channel'].astype(int), mapping['rt60']))
    out, start = [], time.time()

    with Pool(workers, initializer=_init_worker,
              initargs=(rir_root, sr_target, sample_max_sec, tuple(alphas))) as pool:
        for i, row in enumerate(pool.imap(_measure, tasks, chunksize=32), start=1):
            out.append(row)
            if i % 500 == 0 or i == len(tasks):
                rate = i / max(time.time() - start, 1e-9)
                print(f'  {i:>6} / {len(tasks)} RIRs   {rate:5.0f}/s', flush=True)

    return np.asarray(out)


# ------------------------------------------------------------------------
#                       Reporting
# ------------------------------------------------------------------------

def clarity_of(share: float) -> float:
    """The C50 in dB that an early-energy share corresponds to."""
    return 10.0 * np.log10(share / (1.0 - share)) if 0 < share < 1 else float('nan')


def report(measured: np.ndarray, alphas, reference_c50: float) -> list:
    """One row per alpha: the gain it implies and the clarity the scaled signal is left with."""
    lines = [f'{"alpha":>7}{"median sigma":>15}{"gain 1/median":>15}'
             f'{"early energy":>15}{"its C50 (dB)":>15}{"sigma p99/p1":>15}', '']

    for index, alpha in enumerate(alphas):
        sigma = measured[:, index, 0]
        share = measured[:, index, 1]
        sigma, share = sigma[np.isfinite(sigma)], share[np.isfinite(share)]
        median = float(np.median(sigma))
        p1, p99 = np.percentile(sigma, [1, 99])
        median_share = float(np.median(share))
        lines.append(f'{alpha:>7.2f}{median:>15.4f}{1 / median:>15.3f}'
                     f'{median_share:>14.1%}{clarity_of(median_share):>15.2f}'
                     f'{p99 / p1:>14.1f}x')

    lines += ['',
              f'  The references measure C50 {reference_c50:.2f} dB on the un-scaled signal, so the',
              '  alpha 0 row is the target the scaled signal departs from. Every row below it shows',
              '  how much of the direct sound the flattening trades away for a usable sigma.']
    return lines


# ------------------------------------------------------------------------
#                       Main
# ------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, help='run directory holding run_config.json')
    parser.add_argument('--alphas', type=float, nargs='+', default=list(DEFAULT_ALPHAS),
                        help='flattening exponents to report')
    parser.add_argument('--limit', type=int, default=None,
                        help='measure a random N rows of the training split; the mapping is ordered '
                             'by scene, so a head slice would cover only a handful of rooms')
    parser.add_argument('--seed', type=int, default=42, help='seed for the --limit sample')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--reference-c50', type=float, default=18.07,
                        help='median reference C50, for the target line in the report')
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run)

    # ---------- Load the split ----------
    print(f'Reading {run_dir / "run_config.json"}', flush=True)
    with open(run_dir / 'run_config.json') as handle:
        run_config = json.load(handle)

    mapping, rir_root, sr_target, sample_max_sec = build_train_mapping(run_config)
    scenes_total = mapping['scene'].nunique()
    if args.limit and args.limit < len(mapping):
        mapping = mapping.sample(n=args.limit, random_state=args.seed)
    print(f'{len(mapping):,} training RIRs over {mapping["scene"].nunique()} of {scenes_total} '
          f'scenes, {sr_target} Hz, window {sample_max_sec} s, alphas {args.alphas}\n', flush=True)

    # ---------- Measure ----------
    measured = measure_split(mapping, rir_root, sr_target, sample_max_sec,
                             args.alphas, args.workers)

    # ---------- Report ----------
    lines = ['', 'PARTIAL DECAY FLATTENING', ''] + report(measured, args.alphas, args.reference_c50)
    print('\n'.join(lines))

    out_path = run_dir / 'flatten_alpha_probe.txt'
    out_path.write_text('\n'.join(lines) + '\n')
    print(f'\nWritten to {out_path}')


if __name__ == '__main__':
    main()
