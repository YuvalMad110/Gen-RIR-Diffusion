"""
Measure how far up the diffusion schedule the denoised estimate still carries the sample's own clarity.

The clarity and decay-curve loss terms are not read off the noise prediction. They are read off the clean
signal that prediction implies, reconstructed in one algebraic step:

    x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_hat) / sqrt(alpha_bar_t)

which is a single shot from x_t, not the sampler's iterative walk. Subtracting the forward process shows the
error exactly:

    x0_hat - x0 = sqrt((1 - alpha_bar_t) / alpha_bar_t) * (eps - eps_hat)

so the noise-prediction error is amplified by the inverse square root of the signal-to-noise ratio. That is the
epsilon form; a v-prediction run reconstructs x0_hat = sqrt(alpha_bar_t) * x_t - sqrt(1 - alpha_bar_t) * v_hat, whose
error sqrt(1 - alpha_bar_t) * (v - v_hat) carries no amplification. Both run through the trainer's own reconstruction,
which reads the form from the run's scheduler. At the top
of the schedule x_t holds no information about x0, the best possible estimate is the dataset mean, and the
clarity of that mean says nothing about this sample. Somewhere between the two the term stops being
informative, and the per-sample weight min(SNR(t), gamma) is meant to cover the difference.

Nothing measured where that happens. This probe does: it holds the timestep fixed instead of drawing it at
random, and for each rung of a ladder reports how well the estimate's clarity tracks the reference's across the
batch. The correlation is the quantity that matters — once the estimate collapses toward the dataset mean its
clarity stops varying with the sample, and the standard deviation column shows that collapse directly.

Forward passes only, so it runs without gradients.

Usage:
  python3 debug/timestep_trust_probe.py --run outputs/finished/Nov17_19-08-10_dsief08 --gpu 0
  python3 debug/timestep_trust_probe.py --run outputs/finished/Oct24_22-00-05_dsief08 --gpu 0 --batches 8
"""

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.run_train_utils import resolve_edc_loss
from RIRDiffusionModel import build_noise_scheduler
from trainer import DiffusionTrainer
from utils.dataset_utils import build_condition_tensor
from utils.inference_data_loading import load_pretrained_model
from utils.domain_conversion import DomainConverter
from utils.signal_proc import _peak_anchored_energy, batch_c50, normalised_edc

# Denser at the bottom, where both clamps sit and where the estimate is still worth something
TIMESTEP_LADDER = (0, 10, 20, 40, 60, 80, 100, 130, 160, 200, 250, 300, 400, 500, 600, 700, 800, 900, 999)

# Correlation levels the report locates on the ladder
CORR_LEVELS = (0.8, 0.5, 0.2)


# =============================================================================
# Setup
# =============================================================================

def stratify_by_rt60(dataset, fraction: float):
    """A subset holding `fraction` of the split, spread evenly over rt60.

    rt60 sets the un-scaling exponent and so the decay shape the terms read, which makes it the one variable
    worth matching when the whole split is too slow to measure.

    Args:
        dataset:  The split to subset
        fraction: Share of the split to keep, in (0, 1]; 1.0 keeps all of it

    Returns:
        The dataset itself at fraction 1.0, otherwise a Subset of it.
    """
    if fraction >= 1.0:
        return dataset
    order = np.argsort(dataset.mapping['rt60'].to_numpy(), kind='stable')
    keep  = max(1, round(len(order) * fraction))
    return Subset(dataset, order[(np.arange(keep) * len(order) // keep)].tolist())


def build_train_dataloader(run_config: dict, batch_size: int, workers: int, fraction: float):
    """The training split and collate the run used, serving waveforms rather than spectrograms.

    Args:
        run_config: The run's run_config.json, whose 'args' carry every setting that shapes the split
        batch_size: Samples per batch
        workers:    Dataloader worker processes
        fraction:   Share of the rt60-sorted split to draw from; 1.0 draws from all of it

    Returns:
        A DataLoader over the training split, yielding the dict the trainer's forward step reads.
    """
    from data.dataset_collate_fn import scale_collate_fn
    from data.soundspaces import create_soundspaces_datasets

    a = run_config['args']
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

    collate_fn = scale_collate_fn(sr=a['sr_target'], db_cutoff=a['db_cutoff'], apply_zero_tail=a['apply_zero_tail'],
                                  use_rt60=a['use_rt60_condition'])

    drawn  = stratify_by_rt60(train_dataset, fraction)
    loader = DataLoader(drawn, batch_size=batch_size, shuffle=True, num_workers=workers,
                        collate_fn=collate_fn, drop_last=True, pin_memory=True)
    print(f'Training split {len(train_dataset):,} samples, drawing from {len(drawn):,} '
          f'({fraction:.0%}, spread over rt60), batches of {batch_size}')
    return loader


def build_term_source(run_config: dict, scheduler, edc_loss: dict):
    """A stand-in carrying the attributes the trainer's loss methods read.

    The methods are taken from DiffusionTrainer itself so the probe measures the code training runs, and the
    stand-in avoids building the run directories a real trainer creates.

    Args:
        run_config: The run's run_config.json
        scheduler:  The noise scheduler the timesteps are drawn against
        edc_loss:   Resolved decay-curve settings; its weight is not read here

    Returns:
        An object exposing _denoised_waveforms and _edc_term.
    """
    domain_converter = DomainConverter.from_run_config(run_config)
    source = types.SimpleNamespace(
        noise_scheduler=scheduler, domain_converter=domain_converter, sr=domain_converter.sr,
        edc_loss=edc_loss, loss_weighting=run_config['model_config'].get('loss_weighting'))
    source._denoised_waveforms = types.MethodType(DiffusionTrainer._denoised_waveforms, source)
    source._timestep_weight    = types.MethodType(DiffusionTrainer._timestep_weight, source)
    source._edc_term           = types.MethodType(DiffusionTrainer._edc_term, source)
    return source


def cache_batches(dataloader, batches: int) -> list:
    """The batches every rung of the ladder is measured on, held so the comparison is over one fixed set."""
    held = []
    for batch in dataloader:
        held.append(batch)
        if len(held) >= batches:
            break
    if not held:
        raise SystemExit('The dataloader yielded no batch')
    return held


# =============================================================================
# Measuring
# =============================================================================

def decay_curve_offsets(predicted, reference, sr: float, edc_loss: dict):
    """Each sample's mean signed decay-curve difference and its mean squared difference.

    Reproduces batch_edc_error's construction, which normalises both curves to start at 1, so the
    difference carries decay shape alone and no absolute level. The squared column reproduces the term's
    own value; the signed column is the part of it a single shared offset could remove.

    Args:
        predicted: The RIRs the noise estimate implies [batch, time]
        reference: The batch's own RIRs [batch, time]
        sr:        Sample rate
        edc_loss:  Resolved decay-curve settings

    Returns:
        (offset, square), both over the valid samples: the mean signed difference in dB and the mean
        squared difference, per sample.
    """
    width = min(predicted.shape[-1], reference.shape[-1])
    predicted, reference = predicted[..., :width], reference[..., :width]

    predicted_peak = predicted.abs().argmax(dim=-1)                           # [batch]
    reference_peak = reference.abs().argmax(dim=-1)                           # [batch]
    points = width - torch.maximum(predicted_peak, reference_peak)            # [batch]

    predicted_energy = _peak_anchored_energy(predicted, predicted_peak, points)
    reference_energy = _peak_anchored_energy(reference, reference_peak, points)
    predicted_edc    = normalised_edc(predicted_energy, edc_loss['energy_floor'])   # [batch, time]
    reference_edc    = normalised_edc(reference_energy, edc_loss['energy_floor'])

    if edc_loss['form'] == 'db':
        floor      = 10.0 ** (-edc_loss['floor_db'] / 10.0)
        difference = 10.0 * (predicted_edc.clamp_min(floor).log10() - reference_edc.clamp_min(floor).log10())
    else:
        difference = predicted_edc - reference_edc

    inside = torch.arange(width, device=predicted.device) < points.unsqueeze(-1)    # [batch, time]
    counts = points.clamp_min(1)
    offset = (difference * inside).sum(dim=-1) / counts
    square = ((difference ** 2) * inside).sum(dim=-1) / counts

    valid = ((points >= int(edc_loss['min_post_peak_ms'] * sr / 1000))
             & (predicted_energy.sum(dim=-1) > edc_loss['energy_floor'])
             & (reference_energy.sum(dim=-1) > edc_loss['energy_floor']))
    return offset[valid].cpu().numpy(), square[valid].cpu().numpy()


def measure_timestep(held: list, model, source, scheduler, device, timestep: int,
                     src_trgt_dist_cond: bool, eps: float) -> dict:
    """Clarity of the one-shot denoised estimate against the reference, at one fixed timestep.

    Every sample in the batch is noised to the same timestep, so the per-sample weight is constant and the
    decay-curve term's normalised average reduces to its plain mean at that timestep.

    Args:
        held:               The cached batches
        model:              The trained model, in evaluation mode
        source:             The stand-in exposing the loss methods
        scheduler:          The noise scheduler
        device:             Device to run on
        timestep:           The timestep every sample is noised to
        src_trgt_dist_cond: Whether the conditioning vector carries the source-target distance
        eps:                Added to both clarity energies before the log

    Returns:
        The aggregated clarity statistics and the mean decay-curve error, over every valid sample.
    """
    generated, reference, decay, sigma, offsets, squares = [], [], [], [], [], []

    for batch in held:
        rir       = source.domain_converter.waveform_to_model(batch['rir'].to(device), rt60=batch.get('rt60'))
        condition = build_condition_tensor(batch, device, src_trgt_dist_cond)
        images    = batch['images'].to(device) if 'images' in batch else None

        noise      = torch.randn_like(rir)
        timesteps  = torch.full((rir.shape[0],), timestep, device=device, dtype=torch.long)
        noisy_rirs = scheduler.add_noise(rir, noise, timesteps)

        noise_pred = model(noisy_rirs, timesteps, condition, images=images)['sample']
        predicted, truth, _ = source._denoised_waveforms(noise_pred, noisy_rirs, timesteps, batch)

        predicted_c50, predicted_valid = batch_c50(predicted, source.sr, eps=eps)
        truth_c50, truth_valid         = batch_c50(truth, source.sr, eps=eps)

        keep = predicted_valid & truth_valid
        generated.append(predicted_c50[keep].cpu().numpy())
        reference.append(truth_c50[keep].cpu().numpy())
        decay.append(float(source._edc_term(noise_pred, noisy_rirs, timesteps, batch)))
        sigma.append(rir.flatten(1).std(dim=1).cpu().numpy())

        offset, square = decay_curve_offsets(predicted, truth, source.sr, source.edc_loss)
        offsets.append(offset)
        squares.append(square)

    generated, reference = np.concatenate(generated), np.concatenate(reference)
    offsets,   squares   = np.concatenate(offsets),   np.concatenate(squares)
    alpha_bar   = float(scheduler.alphas_cumprod[timestep])
    correlation = float(np.corrcoef(generated, reference)[0, 1]) if generated.size > 2 else np.nan
    decay_bias  = float(offsets.mean()) if offsets.size else np.nan
    decay_total = float(squares.mean()) if squares.size else np.nan

    return {'timestep': timestep, 'alpha_bar': alpha_bar, 'n': int(generated.size),
            'sigma': float(np.median(np.concatenate(sigma))), 'corr': correlation,
            'mae': float(np.abs(generated - reference).mean()),
            'bias': float((generated - reference).mean()),
            'std_gen': float(generated.std(ddof=1)), 'std_ref': float(reference.std(ddof=1)),
            'decay': float(np.mean(decay)), 'decay_n': int(squares.size),
            'decay_bias': decay_bias, 'decay_total': decay_total,
            'decay_offset_std': float(offsets.std(ddof=1)) if offsets.size > 1 else np.nan,
            'decay_bias_share': decay_bias ** 2 / decay_total if decay_total else np.nan}


def sweep(held: list, model, source, scheduler, device, src_trgt_dist_cond: bool, eps: float) -> list:
    """Every rung of the ladder, reporting as it goes."""
    results, started = [], time.time()

    with torch.no_grad():
        for timestep in TIMESTEP_LADDER:
            measured = measure_timestep(held, model, source, scheduler, device, timestep,
                                        src_trgt_dist_cond, eps)
            results.append(measured)
            elapsed = time.time() - started
            left    = elapsed / len(results) * (len(TIMESTEP_LADDER) - len(results))
            print(f'  t {timestep:>4}  corr {measured["corr"]:+.3f}  C50 MAE {measured["mae"]:7.3f}  '
                  f'std gen {measured["std_gen"]:6.3f}  decay {measured["decay"]:.4e}  '
                  f'[{elapsed / 60:.1f}m elapsed, {left / 60:.1f}m left]')

    return results


def locate_crossings(results: list) -> dict:
    """The first timestep on the ladder whose clarity correlation falls below each level."""
    found = {}
    for level in CORR_LEVELS:
        below = [r['timestep'] for r in results if not np.isnan(r['corr']) and r['corr'] < level]
        found[level] = below[0] if below else None
    return found


# =============================================================================
# Reporting
# =============================================================================

def report(results: list, run_dir: str, batch_size: int, batches: int, edc_loss: dict) -> str:
    """The ladder, the clamps the current settings place on it, and what each column means."""
    sigma = float(np.median([r['sigma'] for r in results]))
    ratio = np.array([r['alpha_bar'] / (1 - r['alpha_bar']) for r in results])

    settings = ', '.join(f'{k} {v}' for k, v in sorted(edc_loss.items()) if k != 'weight')
    lines = [
        'TIMESTEP TRUST PROBE',
        '',
        f'Run:      {run_dir}',
        f'Measured: {batches} batches of {batch_size}, {results[0]["n"]:,} valid samples per timestep',
        f'Settings: {settings}',
        f'Signal:   median sigma of the model input {sigma:.4f}',
        '',
        'CLARITY OF THE DENOISED ESTIMATE BY TIMESTEP',
        '',
        f'  {"t":>5}{"alpha_bar":>12}{"SNR":>10}{"w(g=5)":>9}{"w(g=20)":>9}'
        f'{"corr":>8}{"C50 MAE":>10}{"C50 bias":>10}{"std gen":>9}{"std ref":>9}{"decay err":>12}',
    ]
    for row, unit_snr in zip(results, ratio):
        true_snr = unit_snr * sigma ** 2
        lines.append(f'  {row["timestep"]:>5}{row["alpha_bar"]:>12.6f}{true_snr:>10.3f}'
                     f'{min(unit_snr, 5.0):>9.3f}{min(unit_snr, 20.0):>9.3f}'
                     f'{row["corr"]:>8.3f}{row["mae"]:>10.3f}{row["bias"]:>10.3f}'
                     f'{row["std_gen"]:>9.3f}{row["std_ref"]:>9.3f}{row["decay"]:>12.4e}')

    crossings = locate_crossings(results)
    lines += ['', 'WHERE THE CORRELATION FALLS BELOW', '']
    for level, timestep in crossings.items():
        where = f't = {timestep}' if timestep is not None else 'never on this ladder'
        lines.append(f'  {level:<6.2f}{where}')

    lines += ['', 'DECAY CURVE BY TIMESTEP', '',
              f'  {"t":>5}{"term":>13}{"bias (dB)":>12}{"offset std":>12}{"bias share":>12}']
    for row in results:
        lines.append(f'  {row["timestep"]:>5}{row["decay_total"]:>13.4e}{row["decay_bias"]:>12.4f}'
                     f'{row["decay_offset_std"]:>12.4f}{row["decay_bias_share"]:>12.3f}')

    lines += [
        '',
        'WHAT THESE ARE',
        '',
        '  alpha_bar         the scheduler\'s cumulative signal coefficient at that timestep.',
        '  SNR               alpha_bar * sigma^2 / (1 - alpha_bar), the ratio of signal to noise power in',
        '                    the model input. The weight in the code drops sigma^2 and so reads high.',
        '  w(g=5), w(g=20)   the per-sample weight each clamp assigns, min(alpha_bar / (1 - alpha_bar), g).',
        '                    Flat until the ratio falls under the clamp, declining with it after.',
        '  corr              correlation between the clarity of the denoised estimate and that of the',
        '                    reference, across every valid sample. This is the one that matters: it says',
        '                    whether the estimate is still sample-specific or has collapsed to a constant.',
        '  C50 MAE, bias     mean absolute and signed clarity error in dB, the quantity the clarity term',
        '                    carries at that timestep.',
        '  std gen, std ref  spread of the two clarity values across samples. Estimates collapsing toward',
        '                    the dataset mean show up as std gen falling while std ref holds.',
        '  decay err         the decay-curve term\'s value, its plain mean since one timestep is shared.',
        '  term              the same error recomputed per sample, whose mean matches decay err above. A',
        '                    gap between the two means this probe has drifted from batch_edc_error.',
        '  bias (dB)         mean signed curve difference over every sample and point; positive means the',
        '                    estimate decays slower than the reference. Both curves are normalised to start',
        '                    at 1, so this is a decay-rate difference and carries no level offset.',
        '  offset std        spread across samples of each sample\'s own mean signed difference.',
        '  bias share        bias^2 / term, the share of the term one global offset would account for. Near',
        '                    1 the term is asking for a single correction; near 0 it reads decay shape.',
        '',
        '  Every sample is noised to the stated timestep rather than a random one, and the estimate is the',
        '  one-shot reconstruction the loss terms read, not the sampler\'s iterative result.',
    ]
    return '\n'.join(lines)


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--run', required=True, help='run directory holding run_config.json')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batches', type=int, default=4, help='batches held and measured at every timestep')
    parser.add_argument('--batch-size', type=int, default=None, help="default: the run's own")
    parser.add_argument('--fraction', type=float, default=0.2,
                        help='share of the training split the batches are drawn from, spread over rt60')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--form', choices=('db', 'linear'), default='db', help='decay-curve error form')
    parser.add_argument('--floor-db', type=float, default=30.0, help="'db' form only")
    parser.add_argument('--min-post-peak-ms', type=float, default=250.0)
    parser.add_argument('--energy-floor', type=float, default=1e-20)
    parser.add_argument('--c50-eps', type=float, default=1e-10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    # ---------- Load the trained model ----------
    model, run_config = load_pretrained_model(args.run, device)
    model.eval()
    batch_size = args.batch_size or run_config['args']['batch_size']
    print(f'Device {device}   batch {batch_size}')

    # ---------- Hold the batches every timestep is measured on ----------
    dataloader = build_train_dataloader(run_config, batch_size, args.workers, args.fraction)
    held       = cache_batches(dataloader, args.batches)
    print(f'Holding {len(held)} batches')

    # ---------- Sweep the ladder ----------
    scheduler = build_noise_scheduler(run_config['model_config'])
    settings  = {'form': args.form, 'weight': 1.0, 'min_snr_gamma': 5.0,
                 'min_post_peak_ms': args.min_post_peak_ms, 'energy_floor': args.energy_floor}
    if args.form == 'db':
        settings['floor_db'] = args.floor_db
    edc_loss = resolve_edc_loss(settings)
    source   = build_term_source(run_config, scheduler, edc_loss)
    print(f'\nSweeping {len(TIMESTEP_LADDER)} timesteps …')
    results = sweep(held, model, source, scheduler, device,
                    run_config['model_config']['src_trgt_dist_cond'], args.c50_eps)

    # ---------- Render ----------
    text = report(results, args.run, batch_size, len(held), edc_loss)
    print('\n' + text)
    path = Path(args.run) / 'timestep_trust_probe.txt'
    path.write_text(text + '\n')
    print(f'\nWritten to {path}')


if __name__ == '__main__':
    main()
