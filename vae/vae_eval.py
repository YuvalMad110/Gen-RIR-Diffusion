"""
The VAE evaluation (plans/vae_plan.md): encode → decode a set of the diffusion split, score the decoded RIRs with the
diffusion evaluation's own functions and settings, and report the VAE-only measures, in one process. Decoding runs in true
fp32: NVIDIA_TF32_OVERRIDE=0 is set before torch is imported, and nothing runs under autocast.

Sets, each written to outputs/vae/<id>/evaluation/<tag>/, with `_n<n>` appended under --limit n:
- --split val (default): val_mu, val_noise0.1, val_noise0.2, gap_e<epoch>_mu
- --split test: test_mu
A set decodes μ, or μ + k·std_c·ε (the noise sets), std_c the per-channel std of μ in vae_config.json and ε drawn at
NOISE_SEED, the same ε for every k. gap_e<epoch>_mu is the train–validation gap set: RIRs of the selected epoch's own draw.

Each set's directory holds the scoring's outputs (metrics.csv, summary.txt, figures/, reverb_speech/), the VAE-only measures
(report.txt, per_rir.csv, figures/padding_spectrum.png) and evaluation_config.json; --save-generations adds generations/.
evaluation/summary_<split>[_n<n>].txt puts the sets side by side against the guidelines.

CUDA_VISIBLE_DEVICES=0 python3 vae/vae_eval.py --vae vae_Dec01_10-00-00_dsief07 --limit 64
"""

import argparse
import inspect
import json
import os
import shutil
import socket
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

# TF32 off in every cuDNN and cuBLAS kernel; read by the CUDA libraries, so set before torch is imported
if 'torch' in sys.modules and os.environ.get('NVIDIA_TF32_OVERRIDE') != '0':
    raise RuntimeError('the evaluation decodes with TF32 off: NVIDIA_TF32_OVERRIDE=0 must be set before torch is imported')
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from evaluation.build_test_references import check_alignment, collect_metadata, collect_references
from evaluation.lib.generation_utils import save_generations
from evaluation.lib.metrics_utils import aggregate
from evaluation.lib.result_writers import (load_dry_signal, report_failures, score_rows, write_figures, write_metrics_csv,
                                           write_reverb_speech)
from evaluation.lib.summary_report import write_summary
from evaluation.run_evaluation import (DEFAULT_PLOT_METRICS, DEFAULT_REVERB_METRICS, DEFAULT_SPEECH, IDENTITY_COLUMNS,
                                       METRICS_NAME, SUMMARY_NAME, build_tasks)
from utils.acoustic_metrics import DEFAULT_OCTAVE_BANDS, DEFAULT_T60_FIT_RANGE, compute_drr
from utils.misc import get_git_hash
from vae.rir_vae import normalise, normalised_edc
from vae.vae_data import _subset, build_vae_data, gap_set
from vae.vae_handler import VAE_ROOT, check_precision, load_vae
from vae.vae_losses import EDC_GUARD, OCTAVE_CENTRES, BandEDC, kl_per_rir

# ---------- Sets ----------
NOISE_LEVELS = (0.1, 0.2)       # k: the noise sets' std as a share of each channel's μ std
NOISE_SEED   = 42               # ε of the noise sets and the white-noise reference of the padding spectrum
GAP_NOTE     = ('not a standard training split: rooms with more than 100 RIRs draw different RIRs every epoch, so theirs are '
                'not seen every epoch')
READ_WORKERS = 16               # DataLoader workers reading the references: about 300 open files, under the container's 1024
SPLIT_NAMES  = {'val': 'validation', 'test': 'test'}

# ---------- Scoring: run_evaluation.py's argument defaults that live only in its parse_args ----------
PLOT_SAMPLES = 3                # pairs per category in each figure
PLOT_MAX_SEC = None             # full time axes

# ---------- Guidelines and goals (plans/latent_diffusion_design.md) ----------
GUIDELINES      = {'c50_abs': 1.0, 'drr_abs': 1.0, 't60_perc': 2.0}     # MAE in dB, dB, and T60 in %
DIRECT_SNR_MIN  = 10.0          # dB, direct sound
SPARSE_SNR_MIN  = 6.0           # dB, sparse part
BAND_LATE_GOAL  = 0.3           # ±dB, median band late level
BAND_DRIFT_GOAL = 0.5           # ±dB, median band drift (≈ 2% T60)
GOAL_TESTS      = {'<': lambda v, g: v < g, '≥': lambda v, g: v >= g, '≤': lambda v, g: v <= g,
                   '|x| ≤': lambda v, g: abs(v) <= g}                   # a goal's form → whether a value meets it

# ---------- Evaluation summary ----------
IMPROVEMENT_WINDOW = 10         # epochs per window of the pre-decay improvement; medians, since single epochs scatter ~4%
DEFINITION_WIDTH   = 120        # characters per line of HOW TO READ and RUN

# ---------- VAE-only measures ----------
SPARSE_END_MS  = 30.0           # the sparse part ends, and the dense decay begins, 30 ms after the peak
DECAY_END_DB   = -40.0          # the dense decay ends at the reference's broadband EDC −40 dB point
DECAY_POINT_DB, LATE_POINT_DB = DEFAULT_T60_FIT_RANGE                   # band level and drift: the T60 fit window's ends
LATE_GUARD_MS  = 20.0           # band late level and drift need this much left before the native end
PADDING_FRAME  = 32             # samples in the loudest padding window
TONALITY_FFT   = 256            # padding spectrum: periodic Hann frames at hop n/2; k·sr/h falls on a bin for h dividing it
ACTIVE_MIN     = 0.01           # a channel is active when μ's variance across RIRs exceeds this (Burda et al.)
BANDS = ('broadband',) + tuple(str(int(fc)) for fc in OCTAVE_CENTRES)  # BandEDC's rows, in order
BAND_LABELS = ('bb',) + tuple(f'{fc / 1000:g}k' if fc >= 1000 else f'{fc:g}' for fc in OCTAVE_CENTRES)


# =============================================================================
# Arguments
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate one completed VAE: decode a set, score it, report the VAE-only measures.')
    parser.add_argument('--vae', required=True, metavar='ID', help='a completed VAE, in outputs/vae/<ID>/')
    parser.add_argument('--split', choices=('val', 'test'), default='val',
                        help='val: μ, the two noise sets and the gap set; test: μ, scored once for the chosen VAE')
    parser.add_argument('--limit', type=int, help='only the first n RIRs of each set; tags end in _n<n>')
    parser.add_argument('--batch-size', type=int, default=64, help='RIRs per decoding batch')
    parser.add_argument('--workers', type=int, default=32, help='processes scoring pairs')
    parser.add_argument('--save-generations', action='store_true', help="keep each decoded set in its tag's generations/")
    parser.add_argument('--overwrite', action='store_true', help='replace outputs already in evaluation/')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error(f'--limit must be at least 1, got {args.limit}')
    return args


# =============================================================================
# Sets and references
# =============================================================================

def limit_suffix(limit) -> str:
    return f'_n{limit}' if limit else ''


def set_tags(cfg: dict, split: str, limit) -> dict:
    """What one evaluation decodes, by reference set: {reference set: [(tag, noise k or None for μ)]}."""
    suffix = limit_suffix(limit)
    if split == 'test':
        return {'test': [(f'test_mu{suffix}', None)]}
    gap = f'gap_e{cfg["training"]["selected_epoch"]}'
    return {'val': [(f'val_mu{suffix}', None)] + [(f'val_noise{k:g}{suffix}', k) for k in NOISE_LEVELS],
            gap:   [(f'{gap}_mu{suffix}', None)]}


def reference_sets(vae_data, cfg: dict, split: str) -> dict:
    """The reference sets set_tags names, at native length: validation and the gap set, or test."""
    if split == 'test':
        return {'test': vae_data.test}
    epoch = cfg['training']['selected_epoch']
    return {'val': vae_data.val, f'gap_e{epoch}': gap_set(vae_data.pool, cfg['data'], epoch, len(vae_data.val))}


def read_references(dataset, limit) -> dict:
    """
    A set's references at native length with the per-pair columns scoring reads, in dataset order: collect_metadata and
    collect_references (evaluation/build_test_references.py) with READ_WORKERS, checked against each other. Raises if rt60,
    c50 or drr is NaN in any row.

    Args:
        dataset: a native-length SoundSpacesDataset
        limit:   only its first `limit` rows, or None
    Returns:
        {'references': object array of 1-D float32, 'sample_id', the IDENTITY_COLUMNS, 'rt60', 'c50', 'drr', 'room_dim',
         'mic_loc', 'speaker_loc'}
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

class NoiseDraw:
    """
    k·std_c·ε for a noise set: ε standard normal [C, T′] per RIR from one generator at NOISE_SEED, drawn RIR by RIR, so the
    draw is independent of the batch size and a --limit run draws the first RIRs' ε.
    """

    def __init__(self, cfg: dict, k: float):
        self.shape = (cfg['latent']['C'], cfg['latent']['T_prime'])
        self.scale = k * torch.tensor(cfg['latent_statistics']['mu_std'], dtype=torch.float32)[:, None]     # [C, 1]
        self.generator = torch.Generator().manual_seed(NOISE_SEED)

    def next(self, batch: int) -> torch.Tensor:
        """The next `batch` RIRs' noise, [B, C, T′] on the CPU."""
        return torch.stack([torch.randn(self.shape, generator=self.generator) for _ in range(batch)]) * self.scale


@torch.no_grad()
def reconstruct(model, cfg: dict, refs: dict, noise_k, batch_size: int, device, desc: str) -> tuple:
    """
    Encode every reference at N samples and decode μ, or μ + k·std_c·ε, measuring each batch.

    Args:
        model:      anything with the VAE's encode and decode (RIRVAE)
        cfg:        the VAE's configuration
        refs:       read_references' output
        noise_k:    k of a noise set, or None to decode μ
        batch_size: RIRs per batch
        device:     where the model runs
        desc:       progress-bar label
    Returns:
        (decoded [n, N] float32 at unit-energy scale, the Measures of every batch)
    """
    n = cfg['signal']['N']
    references = refs['references']
    noise = NoiseDraw(cfg, noise_k) if noise_k is not None else None
    measures = Measures(cfg, device)
    out = np.zeros((len(references), n), dtype=np.float32)
    for start in tqdm(range(0, len(references), batch_size), desc=desc, leave=False):
        chunk = references[start:start + batch_size]
        rir = torch.from_numpy(at_length(chunk, n)).to(device)                                # [B, N]
        ends = torch.tensor([min(len(r), n) for r in chunk], device=device)                   # [B] native ends
        mu, logvar = model.encode(rir)                                                        # [B, C, T′] each
        z = mu if noise is None else mu + noise.next(len(chunk)).to(device)
        y = model.decode(z)                                                                   # [B, N]
        measures.add(normalise(rir), y, mu, logvar, ends)
        out[start:start + len(chunk)] = y.cpu().numpy()
    return out, measures


# =============================================================================
# VAE-only measures
# =============================================================================

def direct_half_window(sr: int) -> int:
    """Half of compute_drr's direct-sound window, in samples (20 at 16 kHz), from its default `direct_window_ms`."""
    return int(inspect.signature(compute_drr).parameters['direct_window_ms'].default * sr / 1000) // 2


def window_snr(x2: torch.Tensor, e2: torch.Tensor, start: torch.Tensor, stop: torch.Tensor) -> torch.Tensor:
    """10·log10 Σx² / Σe² over samples [start, stop) of each RIR; NaN where the window is empty. x2, e2 [B, N]; start, stop [B]."""
    t = torch.arange(x2.shape[-1], device=x2.device)
    inside = (t >= start[:, None]) & (t < stop[:, None])                                     # [B, N]
    snr = 10 * torch.log10((x2 * inside).sum(-1) / (e2 * inside).sum(-1))
    return snr.masked_fill(stop <= start, float('nan'))


def edc_to_end(bands: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
    """Backward-summed energy of band signals [B, 7, N] in fp64, nothing after each RIR's native end counted (inside [B, 1, N])."""
    return (bands.double().square() * inside).flip(-1).cumsum(-1).flip(-1)


def first_at_or_below(curve: torch.Tensor, threshold: torch.Tensor) -> torch.Tensor:
    """First index where a non-increasing curve [..., N] is at or below threshold [..., 1]; N where it never is."""
    return curve.shape[-1] - (curve <= threshold).sum(-1)


class Measures:
    """
    The VAE-only measures (plans/latent_diffusion_design_DETAILED.md, Evaluation measures), accumulated batch by batch on the
    device: per RIR, the waveform SNR of the direct sound, sparse part and dense decay, the peak shift, each band's decay
    level, late level and drift, the padding level and its loudest window; over the set, the padding spectrum and, at β > 0,
    the KL and the active channels.
    """

    def __init__(self, cfg: dict, device):
        sig, lat = cfg['signal'], cfg['latent']
        self.n, self.sr, self.h, self.C = sig['N'], sig['sr'], lat['h'], lat['C']
        self.floor      = 10 ** (cfg['loss']['floor_db'] / 10) / self.n          # the silence floor's power per sample
        self.posterior  = cfg['loss']['beta'] > 0                                # KL and active channels; omitted at β = 0
        self.band_edc   = BandEDC(self.n, self.sr).to(device)
        self.half       = direct_half_window(self.sr)
        self.sparse_end = int(SPARSE_END_MS * self.sr / 1000)
        self.late_guard = int(LATE_GUARD_MS * self.sr / 1000)
        self.t          = torch.arange(self.n, device=device)
        self.hann       = torch.hann_window(TONALITY_FFT, periodic=True, dtype=torch.float64, device=device)
        self.white      = torch.Generator().manual_seed(NOISE_SEED)
        self.rows, self.spectra = {}, {'decoded': 0, 'white': 0, 'rirs': 0}
        if self.posterior:
            frames = lat['T_prime']
            self.centres = torch.arange(frames, device=device) * self.h + (self.h - 1) / 2   # [T′] frame centres, in samples
            self.moments = torch.zeros(2, self.C, frames, dtype=torch.float64, device=device)  # Σμ, Σμ² over live frames
            self.counts  = torch.zeros(frames, dtype=torch.float64, device=device)            # RIRs live at each frame
            self.kl_sum  = torch.zeros(self.C, dtype=torch.float64, device=device)            # KL per channel, summed over RIRs

    @torch.no_grad()
    def add(self, x: torch.Tensor, y: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, ends: torch.Tensor):
        """
        One batch. x [B, N] the references at unit energy; y [B, N] decoded; μ, log σ² [B, C, T′]; ends [B] the native ends,
        at most N.
        """
        row = {'native_end': ends, **self._waveform(x, y, ends), **self._bands(x, y, ends), **self._padding(y, ends)}
        if self.posterior:
            row['kl'] = kl_per_rir(mu.double(), logvar.double())
            self._posterior(mu.double(), logvar.double(), ends)
        for key, value in row.items():
            self.rows.setdefault(key, []).append(value.cpu().numpy())

    def _waveform(self, x, y, ends) -> dict:
        """Peak, peak shift, and the SNR over the direct window [p − 20, p + 20), the sparse part to p + 30 ms and the dense
        decay from there to the reference's broadband EDC −40 dB point (NaN when the reference never falls that far)."""
        p = x.abs().argmax(-1)                                                                # [B] find_direct_sound_idx
        x2, e2 = x.double().square(), (x - y).double().square()                               # [B, N]
        decay_end = first_at_or_below(normalised_edc(x.double()), torch.tensor([10 ** (DECAY_END_DB / 10)], device=x.device))
        windows = {'direct': ((p - self.half).clamp_min(0), (p + self.half).clamp_max(self.n)),
                   'sparse': ((p + self.half).clamp_max(self.n), (p + self.sparse_end).clamp_max(self.n))}
        decay_start = (p + self.sparse_end).clamp_max(self.n)
        windows['decay'] = (decay_start, torch.where(decay_end < ends, decay_end, decay_start))
        return {'peak_idx': p, 'peak_shift': y.abs().argmax(-1) - p,
                **{f'{name}_snr': window_snr(x2, e2, a, b) for name, (a, b) in windows.items()}}

    def _bands(self, x, y, ends) -> dict:
        """
        Per band, signed 10·log10 of y's over x's band EDC, both integrated to the native end: at the reference band's own
        DECAY_POINT_DB point (decay level) and LATE_POINT_DB point (late level, kept only with ≥ LATE_GUARD_MS before the
        native end); drift = late − decay.
        """
        inside = (self.t < ends[:, None])[:, None]                                            # [B, 1, N]
        ex, ey = edc_to_end(self.band_edc.bands(x), inside), edc_to_end(self.band_edc.bands(y), inside)    # [B, 7, N]
        levels = {}
        for name, db in (('decay', DECAY_POINT_DB), ('late', LATE_POINT_DB)):
            at = first_at_or_below(ex, ex[..., :1] * 10 ** (db / 10))                       # [B, 7]
            keep = at < ends[:, None]
            if name == 'late':
                keep &= ends[:, None] - at >= self.late_guard
            idx = at.clamp_max(self.n - 1)[..., None]
            level = 10 * torch.log10((ey.gather(-1, idx)[..., 0] + EDC_GUARD) / (ex.gather(-1, idx)[..., 0] + EDC_GUARD))
            levels[name] = level.masked_fill(~keep, float('nan'))
        levels['drift'] = levels['late'] - levels['decay']
        return {f'{name}_{band}': value[:, i] for name, value in levels.items() for i, band in enumerate(BANDS)}

    def _padding(self, y, ends) -> dict:
        """y's mean power after the native end and its loudest PADDING_FRAME-sample window, in dB above the floor's power per
        sample; NaN without padding. Adds the padding spectrum of the RIRs whose padding is above the floor."""
        power = y.double().square()                                                           # [B, N]
        pad = self.t >= ends[:, None]
        level = 10 * torch.log10((power * pad).sum(-1) / pad.sum(-1) / self.floor)
        window = F.avg_pool1d(power[:, None], PADDING_FRAME, stride=1)[:, 0]                 # [B, N − 31], from sample s
        inside = self.t[:window.shape[-1]] >= ends[:, None]
        loudest = window.masked_fill(~inside, float('-inf')).amax(-1)
        frame = (10 * torch.log10(loudest / self.floor)).masked_fill(~inside.any(-1), float('nan'))
        self._tonality(y, ends, level)
        return {'padding_level': level, 'padding_frame_level': frame}

    def _tonality(self, y, ends, level):
        """
        Add the padding power spectra of the RIRs whose padding is above the floor and holds at least one frame: periodic Hann
        frames of TONALITY_FFT at hop TONALITY_FFT / 2 lying wholly in the padding, averaged per RIR, DC dropped, each RIR's
        spectrum scaled to mean 1 so every RIR counts equally. White noise over the same frames is added beside it.
        """
        hop = TONALITY_FFT // 2
        starts = torch.arange(0, self.n - TONALITY_FFT + 1, hop, device=y.device)            # [F]
        frames_in = (starts >= ends[:, None]).double()                                        # [B, F]
        use = (frames_in.sum(-1) > 0) & (level > 0)
        if not use.any():
            return
        white = torch.randn(y.shape, generator=self.white, dtype=torch.float64).to(y.device)
        for name, signal in (('decoded', y.double()), ('white', white)):
            power = torch.fft.rfft(signal.unfold(-1, TONALITY_FFT, hop) * self.hann).abs().square()     # [B, F, n_fft/2 + 1]
            mean = ((power * frames_in[..., None]).sum(1) / frames_in.sum(1, keepdim=True))[use, 1:]    # [B_used, n_fft/2]
            self.spectra[name] = self.spectra[name] + (mean / mean.mean(-1, keepdim=True)).sum(0)
        self.spectra['rirs'] += int(use.sum())

    def _posterior(self, mu, logvar, ends):
        """Add μ's moments over the frames whose centre lies before the native end, and the KL per channel."""
        live = (self.centres < ends[:, None]).double()                                        # [B, T′]
        self.moments[0] += (mu * live[:, None]).sum(0)
        self.moments[1] += (mu.square() * live[:, None]).sum(0)
        self.counts += live.sum(0)
        self.kl_sum += (0.5 * (mu.square() + logvar.exp() - 1 - logvar)).sum(-1).sum(0)

    # ---------- Results ----------

    def per_rir(self, sample_ids) -> pd.DataFrame:
        """Every per-RIR measure, one row per RIR in set order."""
        return pd.DataFrame({'sample_id': sample_ids, **{k: np.concatenate(v) for k, v in self.rows.items()}})

    def statistics(self, frame: pd.DataFrame) -> dict:
        """The set's statistics of every measure, as report.txt and the evaluation summary print them."""
        shift = frame['peak_shift'].abs()
        stats = {'rirs': len(frame),
                 'direct_snr': spread(frame['direct_snr'], DIRECT_SNR_MIN),
                 'sparse_snr': spread(frame['sparse_snr'], SPARSE_SNR_MIN),
                 'decay_snr': spread(frame['decay_snr']),
                 'peak_shift': {'at 0': float((shift == 0).mean()), '±1': float((shift == 1).mean()),
                                'beyond': float((shift > 1).mean())},
                 **{name: {band: spread(frame[f'{name}_{band}']) for band in BANDS} for name in ('decay', 'late', 'drift')},
                 'padding_level': spread(frame['padding_level'], maximum=0.0),
                 'padding_frame_level': spread(frame['padding_frame_level'], maximum=0.0),
                 'tonality': self._tonality_statistics()}
        if self.posterior:
            pooled = self._channel_variance()
            stats.update(kl=spread(frame['kl']), kl_channel=(self.kl_sum / len(frame)).tolist(),
                         active={'count': int((pooled > ACTIVE_MIN).sum()), 'variance': pooled.tolist()})
        return stats

    def _channel_variance(self) -> torch.Tensor:
        """Per channel, μ's variance across RIRs at each frame, pooled over frames weighted by their RIR count: [C]."""
        live = self.counts > 0
        mean = self.moments[0][:, live] / self.counts[live]
        variance = (self.moments[1][:, live] / self.counts[live] - mean.square()).clamp_min(0)          # [C, frames]
        return (variance * self.counts[live]).sum(-1) / self.counts[live].sum()

    def _tonality_statistics(self):
        """Flatness, crest and the levels at k·sr/h of the averaged padding spectrum and of white noise; None with no RIR."""
        rirs = self.spectra['rirs']
        if not rirs:
            return None
        spectra = {name: (self.spectra[name] / rirs).cpu().numpy() for name in ('decoded', 'white')}   # [n_fft/2], bins 1…
        freqs = np.arange(1, TONALITY_FFT // 2 + 1) * self.sr / TONALITY_FFT
        lines = {k * self.sr / self.h: int(round(k * TONALITY_FFT / self.h)) - 1 for k in range(1, self.h // 2 + 1)}
        out = {'rirs': rirs, 'freqs': freqs, 'spectra': spectra}
        for name, s in spectra.items():
            median = np.median(s)
            out[name] = {'flatness': float(np.exp(np.log(s).mean()) / s.mean()),
                         'crest_db': float(10 * np.log10(s.max() / median)),
                         'lines_db': {f: float(10 * np.log10(s[b] / median)) for f, b in lines.items()}}
        return out


def spread(values, minimum=None, maximum=None) -> dict:
    """
    Over the defined values (NaN dropped, ±inf kept): their count, the count missing, median, p5, p95 and max (nearest-rank),
    and the share at or above `minimum` or at or below `maximum`.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    out = {'n': int(v.size), 'missing': int(len(values) - v.size)}
    if v.size:
        out.update(zip(('median', 'p5', 'p95'), np.percentile(v, [50, 5, 95], method='nearest').tolist()), max=float(v.max()))
        if minimum is not None:
            out['share'] = float((v >= minimum).mean())
        if maximum is not None:
            out['share'] = float((v <= maximum).mean())
    return out


# =============================================================================
# Scoring
# =============================================================================

def score_set(target: Path, generated: np.ndarray, refs: dict, header: dict, title_base: dict, sr: int, dry_signal,
              workers: int, n_total: int) -> dict:
    """
    Score decoded RIRs against their references with run_evaluation.py's sequence and settings, writing metrics.csv,
    summary.txt, figures/ and reverb_speech/ into target.

    Args:
        target:     the set's directory
        generated:  [n, N] decoded RIRs, in refs' order
        refs:       read_references' output
        header:     summary.txt's header fields, 'Model' first
        title_base: the parts every figure title carries
        sr:         sample rate
        dry_signal: the speech convolved with both RIRs before the LSD
        workers:    scoring processes
        n_total:    RIRs in the whole set, so a --limit run reads as partial
    Returns:
        aggregate's statistics
    """
    generations = {'sample_id': refs['sample_id'], 'generated': generated}
    tasks, identities = build_tasks(generations, refs)
    rows = score_rows(tasks, identities, sr, dry_signal, DEFAULT_OCTAVE_BANDS, tuple(DEFAULT_T60_FIT_RANGE), workers=workers)
    stats = aggregate([{k: v for k, v in row.items() if k not in IDENTITY_COLUMNS} for row in rows])
    report_failures(stats, len(rows))
    write_metrics_csv(target / METRICS_NAME, rows, IDENTITY_COLUMNS)
    write_summary(str(target / SUMMARY_NAME), stats, header, len(rows), n_total, DEFAULT_OCTAVE_BANDS)
    write_figures(target, rows, generations, refs, sr, title_base, DEFAULT_PLOT_METRICS, PLOT_SAMPLES, PLOT_MAX_SEC,
                  DEFAULT_OCTAVE_BANDS, DEFAULT_T60_FIT_RANGE)
    write_reverb_speech(target, rows, generations, refs, sr, DEFAULT_REVERB_METRICS, [DEFAULT_SPEECH])
    return stats


def decoding_label(noise_k) -> str:
    return 'μ' if noise_k is None else f'μ + {noise_k:g}·std_c·ε, ε at seed {NOISE_SEED}'


def header_fields(cfg: dict, tag: str, noise_k) -> dict:
    """summary.txt's header for one set."""
    identity = cfg['identity']
    return {'Model': identity['id'],
            'Generations': tag,
            'VAE': f'{identity["label"]}, epoch {cfg["training"]["selected_epoch"]}, sha256 {identity["sha256"][:12]}',
            'Decoding': f'{decoding_label(noise_k)}; fp32, TF32 off',
            'Split': cfg['data']['split_id'],
            'LSD signal': f'speech convolved — {Path(DEFAULT_SPEECH).name}'}


# =============================================================================
# One set
# =============================================================================

def evaluate_set(model, cfg: dict, refs: dict, tag: str, noise_k, target: Path, dry_signal, args, device, n_total: int) -> dict:
    """
    Decode one set, score it and write its measures into target, replacing what is there.

    Args:
        model:      the VAE, or a stand-in with its encode and decode
        cfg:        the VAE's configuration
        refs:       read_references' output for the set's references
        tag:        the set's name
        noise_k:    k of a noise set, or None to decode μ
        target:     evaluation/<tag>/
        dry_signal: speech for the LSD
        args:       batch_size, workers, limit, save_generations
        device:     where the model runs
        n_total:    RIRs in the whole reference set
    Returns:
        {'scores': aggregate's statistics, 'measures': Measures.statistics, 'rirs', 'n_total', 'noise_k'}
    """
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    sr = cfg['signal']['sr']

    # ---------- Decode ----------
    started = time.time()
    generated, measures = reconstruct(model, cfg, refs, noise_k, args.batch_size, device, f'{tag}: decoding')
    print(f'{tag}: decoded {len(generated):,} RIRs ({decoding_label(noise_k)}) in {time.time() - started:.0f} s')

    # ---------- Score ----------
    scores = score_set(target, generated, refs, header_fields(cfg, tag, noise_k), {'Model': cfg['identity']['id'], '': tag},
                       sr, dry_signal, args.workers, n_total)

    # ---------- VAE-only measures ----------
    frame = measures.per_rir(refs['sample_id'])
    frame.to_csv(target / 'per_rir.csv', index=False)
    stats = measures.statistics(frame)
    (target / 'report.txt').write_text(measures_report(cfg, tag, noise_k, stats, len(frame), n_total))
    if stats['tonality'] is not None:
        plot_padding_spectrum(target / 'figures' / 'padding_spectrum.png', stats['tonality'], cfg, tag)

    # ---------- Record ----------
    record = evaluation_record(cfg, tag, noise_k, args, len(generated), n_total, device)
    with open(target / 'evaluation_config.json', 'w') as f:
        json.dump(record, f, indent=2)
    if args.save_generations:
        save_generations(target / 'generations', refs['sample_id'], generated, record)
    print(f'{tag}: written to {target}')
    return {'scores': scores, 'measures': stats, 'rirs': len(generated), 'n_total': n_total, 'noise_k': noise_k}


def evaluation_record(cfg: dict, tag: str, noise_k, args, n_scored: int, n_total: int, device) -> dict:
    """What produced a set: the VAE and its hashes, the decoding, the scoring settings and the session."""
    identity = cfg['identity']
    return {'vae': identity['id'], 'label': identity['label'], 'sha256': identity['sha256'],
            'encoder_sha256': identity['encoder_sha256'], 'selected_epoch': cfg['training']['selected_epoch'],
            'tag': tag, 'split_id': cfg['data']['split_id'], 'decoding': 'mu' if noise_k is None else 'mu+noise',
            'noise_k': noise_k, 'noise_seed': NOISE_SEED if noise_k is not None else None,
            'precision': 'fp32: NVIDIA_TF32_OVERRIDE=0, no autocast', 'limit': args.limit, 'n_scored': n_scored,
            'n_set': n_total, 'sr_target': cfg['signal']['sr'], 'generated_length': cfg['signal']['N'],
            'lsd_speech': DEFAULT_SPEECH, 'speech4reverb': [DEFAULT_SPEECH], 'octave_bands': list(DEFAULT_OCTAVE_BANDS),
            't60_fit_range': list(DEFAULT_T60_FIT_RANGE), 'created': datetime.now().astimezone().isoformat(timespec='seconds'),
            'host': socket.gethostname(), 'device': str(device), 'git_hash': get_git_hash()}


# =============================================================================
# Reports
# =============================================================================

def num(value, decimals: int = 2, signed: bool = False) -> str:
    """A number for a report, '—' where there is none."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return '—'
    return f'{value:{"+" if signed else ""}.{decimals}f}'


def pct(value) -> str:
    return '—' if value is None else f'{100 * value:.1f}%'


def measures_report(cfg: dict, tag: str, noise_k, s: dict, n_scored: int, n_total: int) -> str:
    """report.txt: every VAE-only measure of one set."""
    identity, lat = cfg['identity'], cfg['latent']
    scope = f'{n_scored:,}' + ('' if n_scored == n_total else f' of {n_total:,}')
    lines = [f'VAE-ONLY MEASURES — {tag}', '',
             f'VAE        {identity["id"]} ({identity["label"]}), epoch {cfg["training"]["selected_epoch"]}',
             f'Decoding   {decoding_label(noise_k)}; fp32, TF32 off', f'RIRs       {scope}',
             'Signals    x and x̂ at unit-energy scale over N samples; p = argmax |x|; native end = min(native length, N)']
    if tag.startswith('gap_'):
        lines.append(f'Gap set    {GAP_NOTE}')

    # ---------- Waveform ----------
    lines += ['', 'WAVEFORM SNR (dB, Σx² / Σ(x − x̂)² over the part)', '',
              f'{"part":<34}{"n":>7}{"median":>9}{"p5":>9}{"p95":>9}{"minimum":>10}{"meeting":>9}']
    for key, label, minimum in (('direct_snr', 'direct sound [p − 20, p + 20)', DIRECT_SNR_MIN),
                                ('sparse_snr', 'sparse part [p + 20, p + 30 ms)', SPARSE_SNR_MIN),
                                ('decay_snr', 'dense decay [p + 30 ms, EDC −40 dB)', None)):
        v = s[key]
        lines.append(f'{label:<34}{v["n"]:>7,}{num(v.get("median")):>9}{num(v.get("p5")):>9}{num(v.get("p95")):>9}'
                     f'{"—" if minimum is None else f"{minimum:g} dB":>10}{pct(v.get("share")) if minimum else "—":>9}')
    shift = s['peak_shift']
    lines += ['', 'peak shift, argmax |x̂| − p: ' + ', '.join(f'{k} {pct(v)}' for k, v in shift.items()) + ' (minimum: 0)']

    # ---------- Bands ----------
    lines += ['', f'BAND LEVELS (dB, x̂\'s over x\'s band EDC, both integrated to the native end; goals on the median)', '',
              f'{"":<36}' + ''.join(f'{b:>9}' for b in BAND_LABELS)]
    for name, label, goal in (('decay', f'decay level at {DECAY_POINT_DB:g} dB', None),
                              ('late', f'late level at {LATE_POINT_DB:g} dB', BAND_LATE_GOAL),
                              ('drift', 'drift (late − decay)', BAND_DRIFT_GOAL)):
        for stat in ('median', 'p5', 'p95'):
            title = f'{label} {stat}' + (f', ±{goal:g}' if goal and stat == 'median' else '')
            lines.append(f'{title:<36}' + ''.join(f'{num(s[name][b].get(stat), signed=True):>9}' for b in BANDS))
    lines.append(f'{f"late: dropped (< {LATE_GUARD_MS:g} ms left)":<36}' + ''.join(f'{s["late"][b]["missing"]:>9,}' for b in BANDS))

    # ---------- Padding ----------
    level, frame = s['padding_level'], s['padding_frame_level']
    lines += ['', f'PADDING (after the native end; dB above the floor\'s power per sample, 10^({cfg["loss"]["floor_db"]:g}/10) / N)', '',
              f'{"RIRs with padding":<23}{level["n"]:,} of {s["rirs"]:,}',
              f'{"mean level":<23}median {num(level.get("median"))}, p95 {num(level.get("p95"))}, '
              f'max {num(level.get("max"))}; at or below 0 dB {pct(level.get("share"))} (minimum: ≤ 0 dB)',
              f'{f"loudest {PADDING_FRAME} samples":<23}median {num(frame.get("median"))}, p95 {num(frame.get("p95"))}, '
              f'max {num(frame.get("max"))} ({frame["n"]:,} RIRs with ≥ {PADDING_FRAME} padding samples)']

    # ---------- Tonality ----------
    tonal = s['tonality']
    lines += ['', 'PADDING TONALITY']
    if tonal is None:
        lines.append('no RIR has padding above the floor that holds a whole frame')
    else:
        d, w = tonal['decoded'], tonal['white']
        lines += [f'spectrum averaged over {tonal["rirs"]:,} RIRs whose padding is above the floor, Hann {TONALITY_FFT} '
                  f'at hop {TONALITY_FFT // 2}, each RIR scaled to mean 1; white noise over the same frames beside it', '',
                  f'spectral flatness      decoded {d["flatness"]:.3f}, white noise {w["flatness"]:.3f}',
                  f'crest (peak / median)  decoded {d["crest_db"]:.2f} dB, white noise {w["crest_db"]:.2f} dB',
                  f'level at k·{cfg["signal"]["sr"]}/h, dB above the median:',
                  '  ' + ', '.join(f'{f:g} Hz {v:+.2f}' for f, v in d['lines_db'].items())]

    # ---------- Posterior ----------
    if 'kl' in s:
        kl, active = s['kl'], s['active']
        lines += ['', 'POSTERIOR', '',
                  f'KL per RIR (nats)      median {num(kl.get("median"))}, p5 {num(kl.get("p5"))}, p95 {num(kl.get("p95"))}',
                  'mean KL per channel    ' + ' '.join(f'{v:.2f}' for v in s['kl_channel']),
                  f'active channels        {active["count"]} of {lat["C"]} (variance of μ across RIRs > {ACTIVE_MIN:g}, '
                  'frames before the native end, pooled by RIR count)',
                  'variance per channel   ' + ' '.join(f'{v:.3g}' for v in active['variance'])]
    else:
        lines += ['', 'POSTERIOR: KL and active channels omitted at β = 0']
    return '\n'.join(lines) + '\n'


def plot_padding_spectrum(path: Path, tonal: dict, cfg: dict, tag: str):
    """The averaged padding spectrum beside white noise's, in dB above each one's median, with k·sr/h marked."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, colour in (('white', 'tab:gray'), ('decoded', 'tab:orange')):
        s = tonal['spectra'][name]
        ax.plot(tonal['freqs'], 10 * np.log10(s / np.median(s)), color=colour, lw=1, label=f'{name} (crest {tonal[name]["crest_db"]:.1f} dB)')
    for f in tonal['decoded']['lines_db']:
        ax.axvline(f, color='tab:red', lw=0.5, alpha=0.4)
    ax.set_xlabel('Hz')
    ax.set_ylabel('dB above the median')
    ax.set_title(f'{cfg["identity"]["id"]} · {tag} · padding spectrum over {tonal["rirs"]:,} RIRs; red: k·{cfg["signal"]["sr"]}/h',
                 fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def validation_improvement(cfg: dict) -> str:
    """
    The validation reconstruction's median over the last two IMPROVEMENT_WINDOW-epoch windows before the decay, from the
    run's history.csv; medians, since single epochs scatter by a few percent.
    """
    decay = cfg['training']['decay_start_epoch']
    history = pd.read_csv(VAE_ROOT / cfg['identity']['id'] / 'history.csv').set_index('epoch')['val_rec']
    w = min(IMPROVEMENT_WINDOW, decay // 2)
    if w < 1:
        return f'no epochs to compare before the decay (it starts at epoch {decay})'
    a, b = history.loc[decay - 2 * w:decay - w - 1].median(), history.loc[decay - w:decay - 1].median()
    return (f'validation reconstruction, median of epochs {decay - 2 * w}–{decay - w - 1} → {decay - w}–{decay - 1}: '
            f'{a:.4g} → {b:.4g} ({(b - a) / a:+.1%})')


def judged(value, form: str, goal: float, decimals: int = 3, signed: bool = False) -> str:
    """A value with ✓ when it meets the goal `form goal` (GOAL_TESTS) and ✗ when it misses it; '—' where there is none."""
    if value is None or np.isnan(value):
        return '—'
    return f'{num(value, decimals, signed)} {"✓" if GOAL_TESTS[form](value, goal) else "✗"}'


def hz_label(fc: float) -> str:
    return f'{fc / 1000:g} kHz' if fc >= 1000 else f'{fc:g} Hz'


def worst_band(levels: dict):
    """The band median largest in magnitude, from {band: spread}; None where no band has one."""
    medians = [s['median'] for s in levels.values() if 'median' in s]
    return max(medians, key=abs) if medians else None


def definition_lines(pairs) -> list:
    """Each (term, text) as a hanging-indent block: the terms in a column, each text wrapped beside its term."""
    indent = max(len(term) for term, _ in pairs) + 4
    return [textwrap.fill(text, DEFINITION_WIDTH, initial_indent=f'  {term:<{indent - 4}}  ', subsequent_indent=' ' * indent)
            for term, text in pairs]


def set_descriptions(results: dict, cfg: dict, split: str) -> list:
    """(tag, what the set is) per set, in the summary's column order."""
    mu_tag = next((tag for tag, r in results.items() if r['noise_k'] is None and not tag.startswith('gap_')), None)
    out, first_noise = [], True
    for tag, r in results.items():
        if tag.startswith('gap_'):
            text = (f'{r["rirs"]:,} training RIRs of epoch {cfg["training"]["selected_epoch"]}\'s draw, decoded from μ; '
                    f'against {mu_tag}, the train–validation gap. {GAP_NOTE[0].upper() + GAP_NOTE[1:]}')
        elif r['noise_k'] is not None:
            text = (f'μ + {r["noise_k"]:g}·std·ε, std per latent channel, one ε at seed {NOISE_SEED}: robustness to '
                    'imprecise latents; reported, never selected on') if first_noise else f'the same at {r["noise_k"]:g}'
            first_noise = False
        else:
            text = f'{SPLIT_NAMES[split]} RIRs decoded from μ: the VAE\'s reconstruction'
        out.append((tag, text))
    return out


def measure_definitions(cfg: dict) -> list:
    """(term, definition) per VAE-only measure, from the constants that define them."""
    sr = cfg['signal']['sr']
    half_ms = direct_half_window(sr) / sr * 1000
    out = [('direct SNR', f'10·log10 Σx² / Σ(x − x̂)² over the {2 * half_ms:g} ms around p'),
           ('sparse SNR', f'the same from p + {half_ms:g} ms to p + {SPARSE_END_MS:g} ms: the early reflections'),
           ('decay SNR', f'the same from p + {SPARSE_END_MS:g} ms to the reference\'s {DECAY_END_DB:g} dB decay point'),
           ('peak shift', f'the decoded peak\'s position minus p, in samples (1 sample = {1e6 / sr:g} µs)'),
           ('band decay level', f'per band, x̂\'s energy left after the reference\'s {DECAY_POINT_DB:g} dB decay point over '
                                'x\'s, in dB; + is too loud'),
           ('band late level', f'the same after the {LATE_POINT_DB:g} dB point: the late tail; RIRs whose point lies under '
                               f'{LATE_GUARD_MS:g} ms before their end are dropped'),
           ('band drift', f'late level − decay level: the tail\'s slope error; {BAND_DRIFT_GOAL:g} dB ≈ 2% T60'),
           ('worst band', 'the band whose median is largest in magnitude, of broadband and the octaves; every band is in '
                          'BAND LEVELS PER BAND'),
           ('padding level', f'x̂\'s mean power after the RIR\'s real end, where x is zero, in dB above a floor of '
                             f'{cfg["loss"]["floor_db"]:g} dB of the RIR\'s energy spread over its samples; ≤ 0 is below '
                             'the floor'),
           (f'padding loudest {PADDING_FRAME / sr * 1000:g} ms', f'the loudest {PADDING_FRAME}-sample window of the padding, '
                                                                 'on the same scale'),
           ('padding crest', 'peak over median of the padding spectrum, averaged over the RIRs whose padding is above the '
                             'floor; white noise over the same frames reads about 1 dB, tonal hiss reads high')]
    if cfg['loss']['beta'] > 0:
        out += [('KL per RIR', 'KL(q(z|x) ‖ N(0, 1)) summed over channels and frames, in nats'),
                ('active channels', f'channels whose μ varies across RIRs by more than {ACTIVE_MIN:g} (variance; Burda et al.)')]
    return out


def write_evaluation_summary(path: Path, cfg: dict, results: dict, split: str):
    """
    The sets of one evaluation side by side: the scores and the VAE-only measures against their goals, T60 and the band levels
    per band, then how to read them and the run's details.
    """
    identity, lat, t = cfg['identity'], cfg['latent'], cfg['training']
    sc = {tag: r['scores'] for tag, r in results.items()}
    m = {tag: r['measures'] for tag, r in results.items()}
    col = max(15, *(len(tag) + 2 for tag in results))
    lines = [f'VAE EVALUATION — {identity["id"]} ({identity["label"]}), epoch {t["selected_epoch"]}, {SPLIT_NAMES[split]} split',
             '✓ meets the goal, ✗ misses it. Sets, measures and run details are explained at the end.']

    def section(title: str):
        lines.extend(['', title])

    def row(label: str, goal: str, cells):
        lines.append(f'{label:<36}{goal:<10}' + ''.join(str(c).rjust(col) for c in cells))

    def head(label: str = '', goal: str = ''):
        row(label, goal, results)

    # ---------- Scores ----------
    section('SCORES (mean over the set)')
    head(goal='goal')
    for key, label in (('c50_abs', 'C50 MAE (dB)'), ('drr_abs', 'DRR MAE (dB)'), ('t60_perc', 'T60 (%)')):
        row(label, f'< {GUIDELINES[key]:g}', [judged(s[key]['mean'], '<', GUIDELINES[key]) for s in sc.values()])
    row('EDT (%)', '', [num(s['edt_perc']['mean'], 3) for s in sc.values()])
    row('LSD @min (dB)', '', [num(s['lsd_min']['mean'], 3) for s in sc.values()])

    # ---------- VAE-only measures ----------
    section('VAE-ONLY MEASURES (median over the set)')
    head(goal='goal')
    for key, label, minimum in (('direct_snr', 'direct SNR (dB)', DIRECT_SNR_MIN),
                                ('sparse_snr', 'sparse SNR (dB)', SPARSE_SNR_MIN)):
        row(label, f'≥ {minimum:g}', [judged(s[key].get('median'), '≥', minimum, 2) for s in m.values()])
        row(f'  share of RIRs ≥ {minimum:g} dB', '', [pct(s[key].get('share')) for s in m.values()])
    row('decay SNR (dB)', '', [num(s['decay_snr'].get('median')) for s in m.values()])
    row('peak shift 0 / ±1 / beyond (%)', '', ['/'.join(f'{100 * v:.1f}' for v in s['peak_shift'].values()) for s in m.values()])
    row('band decay level, worst band (dB)', '', [num(worst_band(s['decay']), 3, signed=True) for s in m.values()])
    for name, label, goal in (('late', 'band late level, worst band (dB)', BAND_LATE_GOAL),
                              ('drift', 'band drift, worst band (dB)', BAND_DRIFT_GOAL)):
        row(label, f'|x| ≤ {goal:g}', [judged(worst_band(s[name]), '|x| ≤', goal, signed=True) for s in m.values()])
    row('padding level (dB re floor)', '≤ 0',
        [judged(s['padding_level'].get('median'), '≤', 0.0, 2, signed=True) for s in m.values()])
    row('  p95 / max', '', [f'{num(s["padding_level"].get("p95"))} / {num(s["padding_level"].get("max"))}' for s in m.values()])
    row(f'padding loudest {PADDING_FRAME / cfg["signal"]["sr"] * 1000:g} ms, max (dB)', '',
        [num(s['padding_frame_level'].get('max')) for s in m.values()])
    row('padding crest, decoded / white (dB)', '',
        ['—' if s['tonality'] is None else f'{s["tonality"]["decoded"]["crest_db"]:.1f} / {s["tonality"]["white"]["crest_db"]:.1f}'
         for s in m.values()])
    row('  over RIRs above the floor', '', [0 if s['tonality'] is None else f'{s["tonality"]["rirs"]:,}' for s in m.values()])
    if cfg['loss']['beta'] > 0:
        row('KL per RIR (nats)', '', [num(s['kl'].get('median'), 1) for s in m.values()])
        row(f'active channels (of {lat["C"]})', '', [s['active']['count'] for s in m.values()])

    # ---------- T60 per band ----------
    section('T60 PER BAND (%, mean over the set)')
    head()
    for fc in DEFAULT_OCTAVE_BANDS:
        row(hz_label(fc), '', [num(s[f't60_band_{int(fc)}_perc']['mean'], 3) for s in sc.values()])

    # ---------- Band levels per band ----------
    section('BAND LEVELS PER BAND (dB, median over the set)')
    names = ('broadband',) + tuple(hz_label(fc) for fc in OCTAVE_CENTRES)
    for name, label, goal in (('decay', 'decay level', None), ('late', 'late level', BAND_LATE_GOAL),
                              ('drift', 'drift', BAND_DRIFT_GOAL)):
        head(label, '' if goal is None else f'|x| ≤ {goal:g}')
        for band, band_name in zip(BANDS, names):
            cells = [s[name][band].get('median') for s in m.values()]
            row(f'  {band_name}', '', [num(v, 3, signed=True) if goal is None else judged(v, '|x| ≤', goal, signed=True)
                                       for v in cells])

    # ---------- How to read ----------
    section('HOW TO READ')
    section('Sets')
    lines.extend(definition_lines(set_descriptions(results, cfg, split)))
    section('VAE-only measures: decoded x̂ against reference x, both at unit energy; p = the reference\'s peak')
    lines.extend(definition_lines(measure_definitions(cfg)))
    lines += ['  Band goals apply to the median: per RIR, the noise draw alone scatters the low bands by about 1.5 dB.',
              '  LSD charges for the tail\'s exact noise draw; reported, never selected on.']

    # ---------- Run ----------
    section('RUN')
    first = next(iter(results.values()))
    lines.extend(definition_lines([
        ('VAE', f'{identity["id"]} ({identity["label"]}), sha256 {identity["sha256"][:12]}'),
        ('Shape', f'h {lat["h"]}, C {lat["C"]}, r {lat["r"]:g}, T′ {lat["T_prime"]}; β {cfg["loss"]["beta"]:g}; inputs '
                  f'{cfg["architecture"]["encoder_inputs"]}; trained {t["precision"]}, decoded fp32 with TF32 off'),
        ('Epochs', f'selected {t["selected_epoch"]} (validation reconstruction {t["selected_val_rec"]:.4g}), last '
                   f'{t["last_epoch"]}, decay from {t["decay_start_epoch"]}'),
        ('Pre-decay', validation_improvement(cfg)),
        ('RIRs', f'{first["rirs"]:,} per set' + ('' if first['rirs'] == first['n_total'] else ' (--limit)'))]))
    if cfg['loss']['beta'] == 0:
        lines.append('  β = 0: KL and active channels omitted')
    path.write_text('\n'.join(lines) + '\n')


# =============================================================================
# Main
# =============================================================================

def check_targets(paths, overwrite: bool):
    """Raise if any output is already there, unless --overwrite; each is replaced as its set is written."""
    existing = [str(p) for p in paths if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(f'already written: {", ".join(existing)}; pass --overwrite to replace')


def main():
    args = parse_args()
    check_precision('fp32')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---------- VAE and outputs ----------
    model, cfg = load_vae(args.vae, device)
    eval_dir = VAE_ROOT / args.vae / 'evaluation'
    sets = set_tags(cfg, args.split, args.limit)
    summary_path = eval_dir / f'summary_{args.split}{limit_suffix(args.limit)}.txt'
    check_targets([eval_dir / tag for tags in sets.values() for tag, _ in tags] + [summary_path], args.overwrite)
    print(f'evaluating {args.vae} ({cfg["identity"]["label"]}) on {device}: '
          + ', '.join(tag for tags in sets.values() for tag, _ in tags))

    # ---------- References ----------
    datasets = reference_sets(build_vae_data(cfg, crop=False), cfg, args.split)
    dry_signal = load_dry_signal(DEFAULT_SPEECH, cfg['signal']['sr'])

    # ---------- Decode, score and measure each set ----------
    results = {}
    for name, tags in sets.items():
        print(f'\n{name}: reading {min(args.limit or len(datasets[name]), len(datasets[name])):,} references at native length')
        refs = read_references(datasets[name], args.limit)
        for tag, noise_k in tags:
            results[tag] = evaluate_set(model, cfg, refs, tag, noise_k, eval_dir / tag, dry_signal, args, device,
                                        len(datasets[name]))

    # ---------- Summary across the sets ----------
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_evaluation_summary(summary_path, cfg, results, args.split)
    print(f'\n{summary_path.read_text()}')


if __name__ == '__main__':
    main()
