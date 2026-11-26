"""
Measure the amplitude of the scaled RIRs the model trains on, and pick the constant gain that
brings it to the scale the diffusion schedule expects.

The scheduler forms its training input as `x_t = sqrt(a_t) * x_0 + sqrt(1 - a_t) * eps`, where eps
is standard normal. The noise therefore always has a standard deviation of 1, so what decides how
much of the schedule carries any signal is the standard deviation of x_0 relative to 1. Writing
sigma for that standard deviation, the power ratio between the two parts is

    SNR(t) = a_t * sigma^2 / (1 - a_t)

and the timestep where SNR falls below 1 is where noise starts to dominate. Past it the model can
score well by echoing its input, since the input is almost all noise, and it needs none of the
conditioning to do so. A sigma far below 1 pushes that timestep very early and wastes most of the
schedule.

This measures sigma over the training split a run used — every RIR loaded, resampled, cropped and
scaled exactly as the dataset and the collate do — and reports the gain g = 1 / median(sigma) that
puts the median RIR at sigma = 1, together with where the crossover timestep lands before and
after. Per-sample statistics are reported alongside, since one constant moves the median but
leaves the spread untouched.

Usage:
  python3 debug/sigma_gain_probe.py --run outputs/finished/Oct24_22-00-05_dsief08 --workers 16
  python3 debug/sigma_gain_probe.py --run outputs/finished/Oct24_22-00-05_dsief08 --limit 2000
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

from utils.signal_proc import scale_rir

# Quantiles the amplitude distribution is reported at
REPORT_QUANTILES = (1, 5, 25, 50, 75, 95, 99)

# Set once per worker by _init_worker, so each row carries only its own values
_CTX = {}


# ------------------------------------------------------------------------
#                       Split
# ------------------------------------------------------------------------

def build_train_mapping(run_config: dict):
    """The rows of the training split the run trained on, with their RIR paths and rt60.

    The dataset is constructed with the run's own settings so the split is identical, but its
    __getitem__ is never called — images are not needed here and are the expensive part.

    Returns:
        (mapping DataFrame, rir_root, sr_target, sample_max_sec)
    """
    from data.soundspaces import create_soundspaces_datasets

    a         = run_config['args']
    ie_config = run_config.get('image_encoder_config')

    train_dataset, _, _ = create_soundspaces_datasets(
        scene_dataset=a['scene_dataset'], mapping_csv=a['mapping_csv'],
        geometry_csv=a['geometry_csv'], rir_root=a['data_path'], image_root=a['image_root'],
        max_pairs_per_room=a['max_pairs_per_room'], balance_split_by=a['balance_split_by'],
        min_rt60=a['min_rt60'], max_scaled_peak=a['max_scaled_peak'],
        max_void_indoor=a['max_void_indoor'], max_void_outdoor=a['max_void_outdoor'],
        max_room_void=a['max_room_void'], scenes=a['scenes'], split=True,
        split_by_room=a['split_by_room'], train_ratio=a['train_ratio'],
        eval_ratio=a['eval_ratio'], test_ratio=a['test_ratio'], random_seed=a['random_seed'],
        sample_max_sec=a['sample_max_sec'], sr_target=a['sr_target'],
        rir_view_type=None if a['rir_view_type'] == 'none' else a['rir_view_type'],
        room_overview_type=None if a['room_overview_type'] == 'none' else a['room_overview_type'],
        room_overview_config=a['room_overview_config'],
        image_size=tuple(ie_config['image_size']) if ie_config and 'image_size' in ie_config else None,
        use_rt60=a['use_rt60_condition'],
    )
    return (train_dataset.mapping, train_dataset.rir_root,
            train_dataset.sr_target, train_dataset.sample_max_sec)


# ------------------------------------------------------------------------
#                       Per-RIR amplitude
# ------------------------------------------------------------------------

def _init_worker(rir_root: str, sr_target: int, sample_max_sec: float, scale: bool, scale_exponent: float):
    _CTX.update(rir_root=rir_root, sr_target=sr_target, scale_exponent=scale_exponent,
                max_len=int(sr_target * sample_max_sec), scale=scale)


def _sigma_of(task) -> float:
    """Standard deviation of one scaled RIR, or NaN when the file cannot be read.

    The RIR is read, reduced to its best channel, resampled, zero-padded then cropped to the
    training window and scaled by exp(k*t) — the same sequence the dataset and the collate apply.
    """
    rel_path, channel, rt60 = task
    try:
        waveform, sr_orig = sf.read(os.path.join(_CTX['rir_root'], rel_path),
                                    dtype='float32', always_2d=True)
    except Exception:
        return float('nan')

    rir = torch.from_numpy(waveform[:, channel]).unsqueeze(0)                  # [1, time]
    if sr_orig != _CTX['sr_target']:
        import torchaudio
        rir = torchaudio.functional.resample(rir, sr_orig, _CTX['sr_target'])

    max_len = _CTX['max_len']
    rir     = torch.nn.functional.pad(rir, (0, max(0, max_len - rir.shape[-1])))[:, :max_len]

    if _CTX['scale']:
        rir = scale_rir(rir, _CTX['sr_target'], torch.tensor([rt60], dtype=torch.float32), _CTX['scale_exponent'])

    return float(rir.std())


def measure_sigmas(mapping, rir_root, sr_target, sample_max_sec, scale, scale_exponent, workers) -> np.ndarray:
    """Standard deviation of every RIR in the split, in mapping order."""
    tasks = list(zip(mapping['rir_path'], mapping['best_channel'].astype(int), mapping['rt60']))
    out, start = [], time.time()

    with Pool(workers, initializer=_init_worker,
              initargs=(rir_root, sr_target, sample_max_sec, scale, scale_exponent)) as pool:
        for i, sigma in enumerate(pool.imap(_sigma_of, tasks, chunksize=64), start=1):
            out.append(sigma)
            if i % 5000 == 0 or i == len(tasks):
                elapsed = time.time() - start
                left    = elapsed / i * (len(tasks) - i)
                print(f'  {i:,}/{len(tasks):,}  [{elapsed / 60:.1f}m elapsed, {left / 60:.1f}m left]',
                      flush=True)

    return np.asarray(out, dtype=np.float64)


# ------------------------------------------------------------------------
#                       Report
# ------------------------------------------------------------------------

def crossover_timestep(sigma: float, n_timesteps: int) -> int:
    """First timestep at which SNR(t) falls below 1, for data of standard deviation `sigma`."""
    from diffusers import DDPMScheduler

    alphas = DDPMScheduler(num_train_timesteps=n_timesteps).alphas_cumprod
    snr    = alphas / (1 - alphas) * sigma ** 2
    below  = (snr < 1).nonzero()
    return int(below[0]) if len(below) else n_timesteps


def build_report(sigma: np.ndarray, n_failed: int, n_timesteps: int, scale: bool,
                 run: str, workers: int) -> tuple:
    """The report text and the gain it recommends."""
    good   = sigma[np.isfinite(sigma) & (sigma > 0)]
    median = float(np.median(good))
    gain   = 1.0 / median
    log    = np.log(good)

    lines = ['AMPLITUDE GAIN PROBE', '',
             f'Run:      {run}',
             f'Measured: {len(good):,} RIRs of the training split'
             + (f' ({n_failed:,} unreadable or silent)' if n_failed else ''),
             f'Settings: scale_rir {scale}, workers {workers}, n_timesteps {n_timesteps}', '',
             'AMPLITUDE OF THE SCALED RIRs', '',
             '  sigma is one RIR\'s standard deviation over its 0.6 s training window, after',
             '  exp(k*t) scaling. A quantile q means q% of RIRs fall BELOW the value shown.', '']

    values = np.percentile(good, REPORT_QUANTILES)
    lines.append('  ' + ''.join(f'{f"p{q}":>12}' for q in REPORT_QUANTILES))
    lines.append('  ' + ''.join(f'{v:12.4f}' for v in values))
    lines += ['',
              f'  mean {good.mean():.4f}   median {median:.4f}   min {good.min():.5f}   max {good.max():.1f}',
              f'  spread: 1 sd of log-sigma is {log.std():.3f}, so a typical RIR sits within a factor',
              f'          of {np.exp(log.std()):.2f}x of the median either way', '',
              'SUGGESTED GAIN', '',
              f'  g = 1 / median(sigma) = {gain:.3f}', '',
              '  Multiply x_0 by g after scale_rir, divide the generated RIR by g. The median RIR',
              '  then has sigma = 1, which is the scale the schedule is built around.', '',
              'WHERE THE SNR CROSSOVER LANDS', '',
              '  The crossover is the first timestep where SNR(t) = a_t*sigma^2/(1-a_t) drops below',
              '  1, meaning the added noise becomes louder than the signal. Training samples t',
              '  uniformly, so the share of the schedule past the crossover is the share of steps',
              '  that teach the model little.', '',
              f'  {"":>22}{"sigma":>10}{"crossover t":>14}{"% past it":>12}']

    rows = [('median, as trained', median), ('median, after gain', median * gain),
            ('p1, after gain', float(np.percentile(good, 1)) * gain),
            ('p99, after gain', float(np.percentile(good, 99)) * gain)]
    for name, s in rows:
        t_cross = crossover_timestep(s, n_timesteps)
        lines.append(f'  {name:>22}{s:10.3f}{t_cross:14d}'
                     f'{100 * (n_timesteps - t_cross) / n_timesteps:11.1f}%')

    lines += ['',
              '  A single constant moves the median onto the schedule but leaves the spread, so the',
              '  p1 and p99 rows show how far the tails still sit from it.', '']
    return '\n'.join(lines), gain


# ------------------------------------------------------------------------
#                       Entry point
# ------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Measure RIR amplitude and pick the diffusion gain")
    parser.add_argument('--run', required=True, help='run directory holding run_config.json')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--limit', type=int, default=None,
                        help='measure only the first N rows of the split (smoke test)')
    parser.add_argument('--no-scale', action='store_true',
                        help='skip exp(k*t) scaling, measuring the raw RIRs instead')
    parser.add_argument('--scale-exponent', type=float, default=1.0,
                        help='share of the decay the scaling flattens; 1 cancels it')
    args = parser.parse_args()

    # ---------- Load the run's split ----------
    run_config = json.load(open(os.path.join(args.run, 'run_config.json')))
    mapping, rir_root, sr_target, sample_max_sec = build_train_mapping(run_config)
    if args.limit:
        mapping = mapping.head(args.limit)
    print(f'Training split {len(mapping):,} rows, {sr_target} Hz, '
          f'{sample_max_sec}s window, scale_rir {not args.no_scale}', flush=True)

    # ---------- Measure every RIR ----------
    sigma    = measure_sigmas(mapping, rir_root, sr_target, sample_max_sec,
                              not args.no_scale, args.scale_exponent, args.workers)
    n_failed = int((~np.isfinite(sigma) | (sigma <= 0)).sum())

    # ---------- Report ----------
    report, gain = build_report(sigma, n_failed, run_config['model_config']['n_timesteps'],
                                not args.no_scale, args.run, args.workers)
    print('\n' + report)

    out_path = os.path.join(args.run, 'sigma_gain_probe.txt')
    with open(out_path, 'w') as handle:
        handle.write(report)
    print(f'Written to {out_path}\nSuggested gain: {gain:.3f}')


if __name__ == '__main__':
    main()
