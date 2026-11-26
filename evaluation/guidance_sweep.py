#!/usr/bin/env python3
"""
Guidance Scale Sweep — evaluate a trained RIR diffusion model across a range of
classifier-free guidance scales and compare results per-RIR.

Scores the generation sets pre_generate.py stored for the run. A set is used only when every
setting that decides its waveforms, apart from the guidance scale, is the sweep's own. A scale
with no such set stops the sweep, unless --enable_generation is given to generate it here.
On a --nSamples subset, one missing scale means generating them all (if --enable_generation is given), so every scale shares its noise.

Produces two comparison tables:
  1. Average Score (+rank): mean metric value per scale, ranked.
  2. Average Rank: per-RIR ranking of scales, then averaged.

Usage:
    python3 evaluation/guidance_sweep.py --model_dir Nov17_19-08-10_dsief08 --batch_size 108 --scales 1 1.5 2 3 4
    python3 evaluation/guidance_sweep.py --model_dir Nov17_19-08-10_dsief08 --batch_size 108 --guidance_max 4 --enable_generation
"""

import argparse
import os
import sys
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils.signal_proc import model_output_to_rir, unscale_rir
from utils.inference_data_loading import (
    load_pretrained_model, data_params_from_run_config,
    build_test_dataloader, _normalize_batch_to_dict,
)
from utils.dataset_utils import build_condition_tensor
from utils.acoustic_metrics import (align_rir_lengths, compute_edc, DEFAULT_OCTAVE_BANDS,
                                    DEFAULT_T60_FIT_RANGE)
from utils.misc import get_israel_time, get_full_path
from evaluation.build_test_references import load_test_references, resolve_split_id
from evaluation.lib.generation_utils import differing_settings, effective_sampler, list_sets, load_generations
from evaluation.lib.metrics_utils import aggregate
from evaluation.lib.result_writers import load_dry_signal, score_rows
from evaluation.pre_generate import collect_settings, resolve_unscaling
from evaluation.run_evaluation import IDENTITY_COLUMNS
import matplotlib.pyplot as plt


# Mapping from metric key to (display_name, extractor, lower_is_better)
# The extractor reads score_pair's flat row, the same row run_evaluation scores into metrics.csv
RANKING_METRICS = {
    't60_perc': ('T60% Error', lambda m: m['t60_perc'], True),
    'edt': ('|EDT| Error (s)', lambda m: m['edt_abs'], True),
    'drr': ('|DRR| Error (dB)', lambda m: m['drr_abs'], True),
    'lsd': ('LSD (dB)', lambda m: m['lsd_min'], True),
    'c50': ('|C50| Error (dB)', lambda m: m['c50_abs'], True),
    'c80': ('|C80| Error (dB)', lambda m: m['c80_abs'], True),
    'edc_distance': ('EDC Dist (dB²)', lambda m: m['edc_distance'], True),
    'cosine_similarity': ('Cosine Sim', lambda m: m['cosine_similarity'], False),
}


# =============================================================================
# Batch processing
# =============================================================================

def prepare_batch(batch, device, src_trgt_dist_cond: bool = False):
    """The conditioning tensor and the sample ids of one dataloader batch.

    Handles both GTU tuple batches and SoundSpaces dict batches. The reference RIRs come from the
    test reference store rather than from here, so the batch's own waveforms are never read.

    Returns:
        (conditions [B, cond_dim] on device, sample ids as a list of str)
    """
    batch = _normalize_batch_to_dict(batch)
    conditions = build_condition_tensor(batch, device, src_trgt_dist_cond)
    return conditions, [str(s) for s in batch['sample_id']]


def generate_for_scale(model, conditions, guidance_scale, sample_size, data_info,
                       num_inference_steps, use_ddim, clip_sample, rt60=None, images=None):
    """Generate RIRs for one guidance scale, un-scaled the way the run was trained.

    The decay is restored from the rt60 the model was conditioned on, matching what
    pre_generate writes, so these waveforms are on the same footing as a stored generation set.

    Returns:
        A list of 1-D numpy arrays, one per sample, in batch order.
    """
    batch_size = conditions.shape[0]
    shape = (batch_size, model.config['in_channels'], *sample_size)

    generated = model.generate(
        cond=conditions, shape=shape, num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale, clip_sample=clip_sample, verbose=False, use_ddim=use_ddim, images=images)

    waveforms = model_output_to_rir(generated, data_info['rir_domain'], data_info['hop_length'],
                                    data_info['n_fft'], data_info['rir_gain'])        # [B, T]
    if rt60 is not None:
        waveforms = unscale_rir(waveforms.cpu(), data_info['sr_target'], rt60, data_info['scale_exponent'])
    return [w for w in waveforms.cpu().numpy().astype(np.float32)]


def get_noise_state(device):
    """The state of the RNG that model.generate draws its noise from on this device."""
    return torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state()


def set_noise_state(state, device):
    """Restore a state taken by get_noise_state, so the next generation repeats its noise."""
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state, device)
    else:
        torch.set_rng_state(state)


def subset_test_split(test_dataset, test_dataloader, n_samples, seed):
    """Cut the test split to a random subset drawn across all its rooms, in split order.

    Returns:
        (dataset, dataloader) over the subset, or the ones given when n_samples covers the split.
    """
    if n_samples >= len(test_dataset):
        return test_dataset, test_dataloader

    indices = np.sort(np.random.default_rng(seed).choice(len(test_dataset), size=n_samples, replace=False))
    subset = torch.utils.data.Subset(test_dataset, indices.tolist())
    dataloader = torch.utils.data.DataLoader(
        subset, batch_size=test_dataloader.batch_size, shuffle=False, num_workers=test_dataloader.num_workers,
        collate_fn=test_dataloader.collate_fn, drop_last=False, pin_memory=test_dataloader.pin_memory)
    return subset, dataloader


def build_tasks_by_id(waveforms: dict, store: dict, store_index: dict, sample_ids: list):
    """Pair each generated RIR with its own reference, matched by sample id.

    Matching by id rather than by row is what lets a sweep score a subset of the split: the
    store holds every test pair, while a sweep may cover only some of them.

    Returns:
        (tasks, identities) in sample_ids order, shaped for score_rows.
    """
    rows = [store_index[sample_id] for sample_id in sample_ids]
    identities = [{column: store[column][row] for column in IDENTITY_COLUMNS} for row in rows]
    tasks = [(waveforms[sample_id], store['references'][row],
              {key: store[key][row] for key in ('rt60', 'c50', 'drr')})
             for sample_id, row in zip(sample_ids, rows)]
    return tasks, identities


# =============================================================================
# Stored generation sets
# =============================================================================

def find_stored_sets(run_dir, settings_by_scale: dict) -> tuple:
    """The stored generation set each scale can be scored from, chosen by its recorded settings.

    A set serves a scale only when every setting that decides its waveforms equals the sweep's.
    When several do, the newest is taken.

    Args:
        run_dir:           the run's directory
        settings_by_scale: {scale: the settings the sweep fixes for it, as collect_settings returns them}

    Returns:
        (found, near_misses). found is {scale: (set directory, its config, how many sets matched)}.
        near_misses is {scale: [a line per set at that scale that differs in one or two settings]}.
    """
    stored = list_sets(run_dir)
    found, near_misses = {}, {}

    for scale, settings in settings_by_scale.items():
        matching, near_misses[scale] = [], []
        for set_dir, config in stored:
            differing = differing_settings(config, settings)
            if not differing:
                matching.append((set_dir, config))
            elif len(differing) <= 2 and 'guidance_scale' not in differing:
                detail = '; '.join(f'{key} {config.get(key)!r}, sweep uses {settings[key]!r}' for key in differing)
                near_misses[scale].append(f'{set_dir.name}: {detail}')
        if matching:
            newest_dir, newest_config = max(matching, key=lambda entry: entry[1].get('created', ''))
            found[scale] = (newest_dir, newest_config, len(matching))

    return found, near_misses


def pre_generate_command(scales, args) -> str:
    """The pre_generate.py call that creates the stored sets the sweep needs for these scales."""
    command = (f"python3 evaluation/pre_generate.py --run-dir {args.run_dir} "
               f"--guidance-scale {' '.join(f'{s:g}' for s in scales)} "
               f"--num-inference-steps {args.num_inference_steps} --seed {args.seed} --batch-size {args.batch_size} "
               f"{'--clip-sample' if args.clip_sample else '--no-clip-sample'}")
    return f'{command} --use-ddim' if args.use_ddim else command


def resolve_scales_to_generate(scales, found: dict, near_misses: dict, args, is_subset: bool) -> list:
    """The scales this sweep has to generate, stopping it when generation is needed but not enabled.

    On a subset of the split a generated scale cannot share its noise with a stored full-split
    set, so one missing scale means generating them all.

    Returns:
        A list of scales, empty when every scale has a stored set.
    """
    missing = [scale for scale in scales if scale not in found]
    if not missing:
        return []

    for scale in missing:
        print(f"  scale {scale:g}: no stored set matches the sweep's settings")
        for line in near_misses[scale]:
            print(f"    close: {line}")

    if not args.enable_generation:
        raise SystemExit(f"\nNo stored generations for scale(s) {', '.join(f'{s:g}' for s in missing)}, and "
                         f"--enable_generation was not given. Generate them first with:\n"
                         f"  {pre_generate_command(missing, args)}")
    return list(scales) if is_subset else missing


def load_stored_waveforms(set_dir) -> dict:
    """A stored set's waveforms as {sample_id: waveform}."""
    stored = load_generations(set_dir)
    return dict(zip((str(s) for s in stored['sample_id']), stored['generated']))


# =============================================================================
# Sample selection for visualization
# =============================================================================

def select_top_scales(avg_score_table, scales, metric_key='t60', n=3):
    """Return the top-n scales based on average score for a given metric."""
    ranks = avg_score_table[metric_key]['ranks']
    sorted_indices = np.argsort(ranks)[:n]
    return [scales[i] for i in sorted_indices]


def select_best_per_scale(results, top_scales, metric_key='t60'):
    """For each top scale, select the sample with the best score (no overlap).

    Returns:
        indices: list of sample indices (one per top scale)
        overlap_info: list of (scale, original_best_idx, used_idx) for cases where overlap was resolved
    """
    _, extractor, lower_is_better = RANKING_METRICS[metric_key]
    used = set()
    indices = []
    overlap_info = []

    for scale in top_scales:
        values = np.array([extractor(m) for m in results[scale]])
        # Sort: ascending for lower_is_better, descending otherwise
        order = np.argsort(values) if lower_is_better else np.argsort(-values)
        original_best = order[0]
        for candidate in order:
            if candidate not in used:
                if candidate != original_best:
                    overlap_info.append((scale, int(original_best), int(candidate)))
                used.add(candidate)
                indices.append(int(candidate))
                break

    return indices, overlap_info


def select_global_medians(results, top_scales, metric_key='t60', n=3, exclude_indices=None):
    """Select n samples that are most consistently 'median' across top scales.

    For each sample, compute sum of |rank - median_rank| across top scales.
    Pick the n samples with the smallest sum (excluding already-used indices).
    """
    _, extractor, lower_is_better = RANKING_METRICS[metric_key]
    exclude = set(exclude_indices or [])
    n_samples = len(results[top_scales[0]])
    median_rank = (n_samples + 1) / 2.0

    # Compute rank per sample per top scale, then sum distance from median
    total_offset = np.zeros(n_samples)
    for scale in top_scales:
        values = np.array([extractor(m) for m in results[scale]])
        ranks = rankdata(values) if lower_is_better else rankdata(-values)
        total_offset += np.abs(ranks - median_rank)

    # Pick n with lowest offset, excluding used indices
    order = np.argsort(total_offset)
    selected = []
    for idx in order:
        if idx not in exclude:
            selected.append(int(idx))
            exclude.add(idx)
            if len(selected) == n:
                break

    return selected


# =============================================================================
# Plotting
# =============================================================================

def collect_selected(sample_indices, scored_ids, top_scales, generated, store, store_index):
    """The scored waveforms of the selected samples at the top scales, with their native-length references.

    Args:
        sample_indices: positions in scored_ids, the order every scale's results are in
        scored_ids:     the sample id of every scored row
        generated:      {scale: {sample_id: waveform}}, the waveforms that were scored

    Returns:
        ref_waveforms: dict {idx: 1D numpy array}
        gen_waveforms: dict {(idx, scale): 1D numpy array}
    """
    ref_waveforms = {idx: store['references'][store_index[scored_ids[idx]]] for idx in sample_indices}
    gen_waveforms = {(idx, scale): generated[scale][scored_ids[idx]] for idx in sample_indices for scale in top_scales}
    return ref_waveforms, gen_waveforms


def plot_sweep_samples(sample_indices, labels, top_scales, ref_waveforms, gen_waveforms, sr, save_path):
    """Plot waveforms + EDC overlay for selected samples across top scales.

    Layout: len(sample_indices) rows x 5 columns
    Cols: Real waveform | Scale A waveform | Scale B waveform | Scale C waveform | EDC overlay
    """
    n_rows = len(sample_indices)
    n_cols = 1 + len(top_scales) + 1  # Real + scales + EDC
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    # Colors: green=real, then scale colors
    scale_colors = ['#1f77b4', '#d62728', '#ff7f0e']  # blue, red, orange

    # Column headers
    col_titles = ['Real'] + [f'Scale {s:g}' for s in top_scales] + ['EDC Comparison']
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight='bold')

    for row, (idx, label) in enumerate(zip(sample_indices, labels)):
        ref = ref_waveforms[idx]
        t_ref = np.arange(len(ref)) / sr * 1000

        # Col 0: Real waveform
        axes[row, 0].plot(t_ref, ref, color='green', linewidth=0.5)
        axes[row, 0].set_ylabel(label, fontsize=8, fontweight='bold')
        axes[row, 0].grid(True, alpha=0.3)

        # EDC overlay — start with real
        edc_col = len(top_scales) + 1
        edc_ref = compute_edc(ref)
        t_edc = np.arange(len(edc_ref)) / sr * 1000
        axes[row, edc_col].plot(t_edc, edc_ref, color='green', linewidth=1.2, label='Real')

        # Cols 1..n: Generated waveforms per scale + EDC overlay
        for k, scale in enumerate(top_scales):
            gen = gen_waveforms[(idx, scale)]
            gen_al, _ = align_rir_lengths(gen, ref, mode='pad')
            t_gen = np.arange(len(gen_al)) / sr * 1000

            axes[row, k + 1].plot(t_gen, gen_al, color=scale_colors[k], linewidth=0.5)
            axes[row, k + 1].grid(True, alpha=0.3)

            edc_gen = compute_edc(gen_al)
            t_edc_gen = np.arange(len(edc_gen)) / sr * 1000
            axes[row, edc_col].plot(t_edc_gen, edc_gen, color=scale_colors[k],
                                    linewidth=1.0, linestyle='--', label=f'{scale:g}')

        axes[row, edc_col].legend(fontsize=7, loc='upper right')
        axes[row, edc_col].grid(True, alpha=0.3)
        axes[row, edc_col].set_ylim([-80, 5])
        axes[row, edc_col].set_ylabel('Energy (dB)', fontsize=8)

        # X-axis labels only on last row
        if row == n_rows - 1:
            for j in range(n_cols):
                axes[row, j].set_xlabel('Time (ms)', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved sweep sample plot: {save_path}")


# =============================================================================
# Analysis
# =============================================================================

def compute_analysis(results, scales, metric_keys):
    """Compute both comparison tables from per-scale per-sample metrics.

    Args:
        results: dict {scale: [per-sample metric dicts]}
        scales: list of guidance scale values
        metric_keys: list of metric keys to analyze (e.g. ['t60', 'edt', 'drr', 'lsd'])

    Returns:
        avg_score_table: dict {metric_key: {'scores': [float per scale], 'ranks': [int per scale]}}
        avg_rank_table: dict {metric_key: [float mean_rank per scale]}
    """
    n_samples = len(results[scales[0]])
    n_scales = len(scales)

    avg_score_table = {}
    avg_rank_table = {}

    for key in metric_keys:
        _, extractor, lower_is_better = RANKING_METRICS[key]

        # Build scores matrix [n_samples x n_scales]
        scores = np.full((n_samples, n_scales), np.nan)
        for j, scale in enumerate(scales):
            for i, m in enumerate(results[scale]):
                val = extractor(m)
                if val is not None and not np.isnan(val):
                    scores[i, j] = val

        # --- Method 1: Average Score -> Rank ---
        avg_scores = np.nanmean(scores, axis=0)  # [n_scales]
        # Rank the averages (1=best)
        if lower_is_better:
            score_ranks = rankdata(avg_scores, method='average').astype(int)
        else:
            score_ranks = rankdata(-avg_scores, method='average').astype(int)
        avg_score_table[key] = {'scores': avg_scores, 'ranks': score_ranks}

        # --- Method 2: Per-RIR Rank -> Average Rank ---
        # For each sample, rank scales
        rank_matrix = np.full((n_samples, n_scales), np.nan)
        for i in range(n_samples):
            row = scores[i]
            valid = ~np.isnan(row)
            if valid.sum() < 2:
                continue
            if lower_is_better:
                rank_matrix[i, valid] = rankdata(row[valid], method='average')
            else:
                rank_matrix[i, valid] = rankdata(-row[valid], method='average')

        avg_ranks = np.nanmean(rank_matrix, axis=0)  # [n_scales]
        avg_rank_table[key] = avg_ranks

    return avg_score_table, avg_rank_table


def format_generations(scales, settings_by_scale, found, to_generate):
    """The summary lines naming the settings every scale shares and where each scale's RIRs came from."""
    shared = {k: v for k, v in settings_by_scale[scales[0]].items() if k != 'guidance_scale'}
    lines = ["", "=" * 80, "GENERATIONS", "=" * 80, "Settings shared by every scale:"]
    lines += [f"  {key}: {value}" for key, value in shared.items()]
    lines += ["", "Source of each scale:"]
    for scale in scales:
        if scale in to_generate:
            lines.append(f"  {scale:g}: generated in this run")
            continue
        set_dir, config, n_matching = found[scale]
        lines.append(f"  {scale:g}: {set_dir.name}, created {config.get('created')}, {config.get('n_samples')} samples"
                     + (f" (newest of {n_matching} matching sets)" if n_matching > 1 else ""))
    return lines


def format_summary(scales, metric_keys, avg_score_table, avg_rank_table, n_samples, args, generation_lines,
                   top_scales=None, selected_labels=None, selected_ids=None, overlap_info=None):
    """Format the full sweep summary as a string."""
    lines = []
    lines.append("=" * 80)
    lines.append("GUIDANCE SCALE SWEEP — RESULTS")
    lines.append("=" * 80)
    lines.append(f"Timestamp: {get_israel_time('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Scales: {[f'{s:g}' for s in scales]}")
    lines.append(f"Samples evaluated: {n_samples}")
    lines.append(f"Metrics: {metric_keys}")
    lines.append("")

    # --- Table 1: Average Score + Rank ---
    lines.append("-" * 80)
    lines.append("TABLE 1: Average Score per Scale (+ rank)")
    lines.append("-" * 80)

    header = f"{'Scale':>6s}"
    for key in metric_keys:
        name = RANKING_METRICS[key][0]
        header += f" | {name:>14s} (rank)"
    lines.append(header)
    lines.append("-" * len(header))

    for j, scale in enumerate(scales):
        row = f"{scale:>6g}"
        for key in metric_keys:
            score = avg_score_table[key]['scores'][j]
            rank = avg_score_table[key]['ranks'][j]
            row += f" | {score:14.4f} ({rank:>2d})  "
        lines.append(row)

    lines.append("")

    # --- Table 2: Average Rank ---
    lines.append("-" * 80)
    lines.append("TABLE 2: Average Rank per Scale (per-RIR ranking, then averaged)")
    lines.append("-" * 80)

    # The cells are average ranks, so the metric's unit is dropped from its name
    header = f"{'Scale':>6s}"
    for key in metric_keys:
        name = RANKING_METRICS[key][0].split(' (')[0]
        header += f" | {name:>18s}"
    lines.append(header)
    lines.append("-" * len(header))

    for j, scale in enumerate(scales):
        row = f"{scale:>6g}"
        for key in metric_keys:
            avg_rank = avg_rank_table[key][j]
            row += f" | {avg_rank:18.2f}"
        lines.append(row)

    # --- Visualization Info ---
    if top_scales and selected_labels and selected_ids:
        lines.append("")
        lines.append("=" * 80)
        lines.append("SAMPLE VISUALIZATION")
        lines.append("=" * 80)
        lines.append(f"Top scales (by {args.vis_metric} avg score): {top_scales}")
        for label, sample_id in zip(selected_labels, selected_ids):
            lines.append(f"  {label}: {sample_id}")
        if overlap_info:
            lines.append("")
            lines.append("Overlap resolutions (best-per-scale):")
            for sc, orig, used in overlap_info:
                lines.append(f"  Scale {sc:g}: original best={orig}, used={used}")

    # --- Generations ---
    lines += generation_lines

    # --- Config ---
    lines.append("")
    lines.append("=" * 80)
    lines.append("CONFIGURATION")
    lines.append("=" * 80)
    lines.append(f"Model: {args.model_path}")
    lines.append(f"Scheduler: {args.sampler.upper()}")
    lines.append(f"Inference steps: {args.num_inference_steps}")
    lines.append(f"Clip sample: {'on' if args.clip_sample else 'off'}")
    lines.append(f"Batch size: {args.batch_size}")
    if args.scales:
        lines.append(f"Scale list: {' '.join(f'{s:g}' for s in args.scales)}")
    else:
        lines.append(f"Scale range: {args.guidance_min} to {args.guidance_max} step {args.guidance_step}")
    lines.append(f"Visualization: top {args.n_top_scales} scales, metric={args.vis_metric}, n_medians={args.n_medians}")

    return "\n".join(lines)


def save_csvs(save_path, scales, metric_keys, avg_score_table, avg_rank_table, results):
    """Save ranking tables and full per-sample metrics as CSVs."""
    # Rankings CSV — both methods side by side
    with open(save_path / 'sweep_rankings.csv', 'w') as f:
        # Header
        cols = ['scale']
        for key in metric_keys:
            name = RANKING_METRICS[key][0]
            cols += [f'{name}_avg_score', f'{name}_score_rank', f'{name}_avg_rank']
        f.write(','.join(cols) + '\n')
        for j, scale in enumerate(scales):
            vals = [f'{scale:g}']
            for key in metric_keys:
                vals.append(f"{avg_score_table[key]['scores'][j]:.6f}")
                vals.append(f"{avg_score_table[key]['ranks'][j]}")
                vals.append(f"{avg_rank_table[key][j]:.4f}")
            f.write(','.join(vals) + '\n')

    # Full per-sample metrics CSV
    n_samples = len(results[scales[0]])
    with open(save_path / 'sweep_all_metrics.csv', 'w') as f:
        cols = ['sample_idx', 'sample_id', 'scale'] + [RANKING_METRICS[k][0] for k in metric_keys]
        f.write(','.join(cols) + '\n')
        for j, scale in enumerate(scales):
            for i, m in enumerate(results[scale]):
                vals = [str(i), m['sample_id'], f'{scale:g}']
                for key in metric_keys:
                    extractor = RANKING_METRICS[key][1]
                    val = extractor(m)
                    vals.append(f"{val:.6f}" if val is not None and not np.isnan(val) else "nan")
                f.write(','.join(vals) + '\n')


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Guidance Scale Sweep Evaluation")
    parser.add_argument("--model_dir", type=str,
                        default='/home/yuvalmad/Projects/Gen-RIR-Diffusion/outputs/finished/Dec24_20-02-59_dsief07',
                        help="Path to run output directory (contains run_config.json + model_best.pth.tar)")
    parser.add_argument("--nSamples", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=200)
    parser.add_argument("--use_ddim", action="store_true")
    parser.add_argument("--clip-sample", action=argparse.BooleanOptionalAction, default=False, help='Clip the predicted signal to ±1 at every step')
    parser.add_argument("--batch_size", type=int, default=16, help='Generation batch size; a stored set is used only if it was generated with the same one')
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help='Seed for the sampling noise; a stored set is used only if it was generated with the same one')
    parser.add_argument("--enable_generation", action="store_true", help='Generate the scales that have no stored set; without it a missing scale stops the sweep')
    parser.add_argument("--octave-bands", type=float, nargs='+', default=list(DEFAULT_OCTAVE_BANDS), help='Centre frequencies for the per-band T60')
    parser.add_argument("--t60-fit-range", type=float, nargs=2, default=list(DEFAULT_T60_FIT_RANGE), help='dB window the T60 is fitted over')
    parser.add_argument("--debug_mode", type=bool, default=False)
    parser.add_argument("--speech_path", type=str, default='/dsi/gannot-lab/gannot-lab1/datasets/LibriSpeech/LibriSpeech/test-clean/4992/41797/4992-41797-0013.flac')
    # Sweep-specific
    parser.add_argument("--scales", type=float, nargs='+', default=None, help='Guidance scales to sweep; overrides --guidance_min, --guidance_max and --guidance_step')
    parser.add_argument("--guidance_min", type=float, default=1.0)
    parser.add_argument("--guidance_max", type=float, default=8.0)
    parser.add_argument("--guidance_step", type=float, default=0.5)
    parser.add_argument("--sweep_metrics", type=str, nargs='+', default=['t60_perc', 'c50', 'drr', 'lsd'],
                        help="Metrics to evaluate and rank. Options: t60_perc, edt, drr, c50, c80, lsd, edc_distance, cosine_similarity")
    # Visualization
    parser.add_argument("--vis_metric", type=str, default='t60_perc',
                        help="Metric used to select top scales and representative samples for plots")
    parser.add_argument("--n_top_scales", type=int, default=3, help="Number of top scales to visualize")
    parser.add_argument("--n_medians", type=int, default=3, help="Number of global-median samples to visualize")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = get_full_path(args.model_dir, 'outputs/finished')
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    # Build list of scales
    if args.scales:
        scales = list(dict.fromkeys(args.scales))      # a repeated scale is one scale
    else:
        scales = [round(float(s), 2) for s in np.arange(args.guidance_min, args.guidance_max + 1e-9, args.guidance_step)]

    # Validate metrics
    for key in args.sweep_metrics:
        assert key in RANKING_METRICS, f"Unknown metric '{key}'. Options: {list(RANKING_METRICS.keys())}"
    assert args.vis_metric in RANKING_METRICS, f"Unknown vis_metric '{args.vis_metric}'"

    # Both tables compare scales against each other, so one scale leaves nothing to report
    if len(scales) < 2:
        raise SystemExit(
            f"A sweep needs at least two guidance scales, got {scales}. Give more in --scales or widen the range, "
            f"or score a single setting with pre_generate.py and run_evaluation.py.")

    # Load model
    print("Loading model...")
    model, run_config = load_pretrained_model(model_dir, device)
    data_info = data_params_from_run_config(run_config)
    src_trgt_dist_cond = run_config['model_config'].get('src_trgt_dist_cond', False)
    args.num_inference_steps = args.num_inference_steps or model.n_timesteps
    args.model_path = str(model_dir / 'model_best.pth.tar')  # for summary reporting

    assert getattr(model, 'guidance_enabled', False), \
        "Model was not trained with CFG — guidance sweep requires a CFG-trained model."

    # The LSD's dry speech, loaded the way run_evaluation loads it
    dry_signal = load_dry_signal(args.speech_path, data_info['sr_target'])

    # Debug mode
    if args.debug_mode:
        print("[DEBUG MODE] Overriding settings for fast run")
        args.nSamples = 32
        args.num_inference_steps = 2
        args.batch_size = 16
        scales = scales[:3]

    args.sampler = effective_sampler(args.use_ddim, args.num_inference_steps, model.n_timesteps)

    # Reproducible split
    torch.manual_seed(data_info['random_seed'])
    np.random.seed(data_info['random_seed'])

    # Dataset — the split_id identifies the full test split, so it is resolved before any subsetting
    data_info['nSamples'] = None
    test_dataset, test_dataloader = build_test_dataloader(
        data_info, args.batch_size, args.workers, run_config=run_config
    )
    split_id, _ = resolve_split_id(run_config, test_dataset)
    if args.nSamples is not None:
        test_dataset, test_dataloader = subset_test_split(test_dataset, test_dataloader, args.nSamples,
                                                          data_info['random_seed'])

    # The settings every scale must have, and the stored sets that have them
    args.run_dir, args.limit = model_dir, None          # read by collect_settings; only full-split sets are used
    settings_by_scale = {scale: collect_settings(args, scale, run_config, model, split_id) for scale in scales}
    found, near_misses = find_stored_sets(model_dir, settings_by_scale)
    to_generate = resolve_scales_to_generate(scales, found, near_misses, args,
                                             is_subset=isinstance(test_dataset, torch.utils.data.Subset))

    # Output directory
    folder_name = f"guidance_sweep_{get_israel_time()}"
    save_path = model_dir / 'evaluation' / folder_name
    save_path.mkdir(parents=True, exist_ok=True)

    sample_size = tuple(model.sample_size)
    sr = data_info['sr_target']
    unscaling = resolve_unscaling(run_config)

    # The store holds each reference at its native length together with the rt60, C50 and DRR the
    # preparation scripts measured on it, so nothing about the reference is re-measured here
    store = load_test_references(split_id)
    store_index = {str(sample_id): i for i, sample_id in enumerate(store['sample_id'])}

    # ==========================================================================
    # Sweep: load the stored scales, then one pass over the dataloader with an inner loop over the rest
    # ==========================================================================
    model.eval()
    generated = {}
    for scale in scales:
        if scale in to_generate:
            generated[scale] = {}
            continue
        set_dir = found[scale][0]
        print(f"  scale {scale:g}: using stored set {set_dir.name}")
        generated[scale] = load_stored_waveforms(set_dir)

    if to_generate:
        print(f"Generating {len(to_generate)} scale(s) over {len(test_dataset)} samples, "
              f"{len(test_dataloader)} batches...")
        torch.manual_seed(args.seed)
        with torch.no_grad():
            for batch in tqdm(test_dataloader, desc="Sweep"):
                conditions, sample_ids = prepare_batch(batch, device, src_trgt_dist_cond)
                batch_dict = _normalize_batch_to_dict(batch)
                images = batch_dict['images'].to(device) if 'images' in batch_dict else None
                rt60 = batch_dict['rt60'].cpu() if unscaling == 'condition_rt60' else None

                # Every scale starts this batch from the same noise
                noise_state = get_noise_state(device)
                for scale in to_generate:
                    set_noise_state(noise_state, device)
                    waveforms = generate_for_scale(
                        model, conditions, scale, sample_size, data_info,
                        args.num_inference_steps, args.use_ddim, args.clip_sample, rt60, images=images)
                    generated[scale].update(zip(sample_ids, waveforms))

    # ---------- Score every scale the way run_evaluation does ----------
    print("Scoring...")
    # The store and the test split are both in mapping row order, so a subset's indices address the store
    rows = test_dataset.indices if isinstance(test_dataset, torch.utils.data.Subset) else range(len(test_dataset))
    scored_ids = sorted(str(store['sample_id'][row]) for row in rows)
    results = {}
    for i, scale in enumerate(scales, start=1):
        tasks, identities = build_tasks_by_id(generated[scale], store, store_index, scored_ids)
        results[scale] = score_rows(tasks, identities, sr, dry_signal, args.octave_bands,
                                    tuple(args.t60_fit_range), workers=args.workers,
                                    desc=f'Scoring guidance {scale:g} (set {i} of {len(scales)})')

    n_evaluated = len(scored_ids)

    # ==========================================================================
    # Analysis
    # ==========================================================================
    print("Computing analysis...")
    avg_score_table, avg_rank_table = compute_analysis(results, scales, args.sweep_metrics)

    # ==========================================================================
    # Visualization: select top scales and representative samples
    # ==========================================================================
    print("Selecting samples for visualization...")
    top_scales = select_top_scales(avg_score_table, scales, metric_key=args.vis_metric, n=args.n_top_scales)
    best_indices, overlap_info = select_best_per_scale(results, top_scales, metric_key=args.vis_metric)
    median_indices = select_global_medians(results, top_scales, metric_key=args.vis_metric,
                                           n=args.n_medians, exclude_indices=best_indices)

    all_selected = best_indices + median_indices
    labels = ([f'Best for {s:g}' for s in top_scales] +
              [f'Global Median #{i+1}' for i in range(len(median_indices))])

    selected_ids = [scored_ids[idx] for idx in all_selected]
    overlap_info = [(scale, scored_ids[original], scored_ids[used]) for scale, original, used in overlap_info]
    ref_waveforms, gen_waveforms = collect_selected(all_selected, scored_ids, top_scales, generated, store, store_index)
    plot_sweep_samples(all_selected, labels, top_scales, ref_waveforms, gen_waveforms,
                       sr, save_path / 'sweep_samples.png')

    # ==========================================================================
    # Save all outputs
    # ==========================================================================
    summary = format_summary(scales, args.sweep_metrics, avg_score_table, avg_rank_table,
                             n_evaluated, args, format_generations(scales, settings_by_scale, found, to_generate),
                             top_scales=top_scales,
                             selected_labels=labels, selected_ids=selected_ids,
                             overlap_info=overlap_info)
    with open(save_path / 'sweep_summary.txt', 'w') as f:
        f.write(summary + "\n")
    save_csvs(save_path, scales, args.sweep_metrics, avg_score_table, avg_rank_table, results)

    print(f"Done. Results saved to: {save_path}")


if __name__ == "__main__":
    main()
