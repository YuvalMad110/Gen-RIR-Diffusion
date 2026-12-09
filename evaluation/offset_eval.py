"""
Measure the constant offset in a generation set and how much it moves the reported metrics.

A generated RIR's offset is the mean of the signal the model produced, before un-scaling: the
stored waveform multiplied back by exp(a*k*t) and by rir_gain, averaged over the model's window.
Un-scaling turns a constant there into a smooth curve that decays at the conditioning rt60, which
adds late energy and can give a good T60 whatever the model generated for the tail.

For each set the script reports the offsets of the generated and the reference RIRs, rescores the
set with every offset removed, and compares that against the set's stored metrics.csv pair by
pair, overall and by offset size. Figures show selected RIRs with and without their offset.
Nothing in the generation set or its evaluation is changed. Everything lands in
<run>/evaluation/offset_eval_<tag>/, versioned _v2, _v3 on a rerun:

    report.txt                 the offset definition, three tables and their legends
    offset_by_size.png         the smallest, median and largest offsets
    offset_by_t60_change.png   the most improved, median and most worsened T60 after removal
    offset_by_c50_change.png   the same by C50
    offset_by_lsd_change.png   the same by LSD

Usage:
  python3 evaluation/offset_eval.py --run-dir Nov17_19-08-10_dsief08 --tag ddim200_g2_s42_noclip ddim200_g2_s42 --workers 19
  python3 evaluation/offset_eval.py --run-dir Oct24_22-00-05_dsief08 --tag ddim200_g2_s42_noclip --limit 500
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation.build_test_references import load_test_references
from evaluation.lib.generation_utils import generation_dir, load_generations
from evaluation.lib.metrics_utils import aggregate
from evaluation.lib.result_plots import (EDC_YLIM, GEN_COLOUR, REF_COLOUR, _axis_limit, _draw_fit_window,
                                         _plot_waveform)
from evaluation.lib.result_writers import load_dry_signal, resolve_output_dir, score_rows
from evaluation.run_evaluation import (DEFAULT_SPEECH, IDENTITY_COLUMNS, build_tasks,
                                       check_generations_match_store)
from utils.acoustic_metrics import DEFAULT_OCTAVE_BANDS, DEFAULT_T60_FIT_RANGE, compute_edc
from utils.domain_conversion import DomainConverter
from utils.misc import get_full_path
from utils.signal_proc import decay_rate_from_t60

SIZE_PERCENTILES = (25, 50, 75, 95, 99)

# RIRs flattened per chunk, so a full split never holds its float64 envelopes at once
CHUNK = 1000

# The offset-removed signal, drawn beside the reference and the generated colours of result_plots
REMOVED_COLOUR = 'tab:green'

# RIRs drawn per category in every figure
PER_CATEGORY = 3

# The metrics a figure selects its RIRs by, as the change in their per-pair error after removal
CHANGE_FIGURES = (('t60', 't60_perc', 'T60 % error'), ('c50', 'c50_abs', '|C50 error|'), ('lsd', 'lsd_min', 'LSD'))


# =============================================================================
# Arguments
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='Measure the generated offset and rescore with it removed')
    parser.add_argument('--run-dir', type=str, required=True, help='Run directory, or a bare folder name under outputs/finished/')
    parser.add_argument('--tag', type=str, nargs='+', required=True, help='Generation set(s) to evaluate, each with a stored evaluation')
    parser.add_argument('--workers', type=int, default=8, help='Processes scoring pairs in parallel')
    parser.add_argument('--limit', type=int, default=None, help='Evaluate only the first N pairs, for a quick check')

    args = parser.parse_args()
    args.run_dir = get_full_path(args.run_dir, 'outputs/finished')
    return args


# =============================================================================
# Offsets
# =============================================================================

def fit_to_length(references, length: int) -> np.ndarray:
    """The references cropped or zero-padded to the model's window, as the dataset serves them in training.

    Returns:
        [N, length] float64
    """
    out = np.zeros((len(references), length), dtype=np.float64)
    for i, reference in enumerate(references):
        n = min(len(reference), length)
        out[i, :n] = reference[:n]
    return out


def decay_envelope(rt60, length: int, sr: int, scale_exponent: float, sign: float) -> np.ndarray:
    """exp(sign * a * k * t) per RIR, with k from its rt60, over the model's window. [N, length]"""
    k = scale_exponent * decay_rate_from_t60(np.asarray(rt60, dtype=np.float64))
    t = np.arange(length, dtype=np.float64) / sr
    return np.exp(sign * k[:, None] * t[None, :])


def measure_offsets(waveforms: np.ndarray, rt60, sr: int, scale_exponent: float, rir_gain: float) -> np.ndarray:
    """The mean of each waveform after flattening it and applying rir_gain, i.e. in the model domain.

    Args:
        waveforms: [N, T] un-scaled RIRs at the model's window length
        rt60:      [N] the conditioning rt60 each was un-scaled with

    Returns:
        [N] offsets
    """
    offsets = np.empty(len(waveforms), dtype=np.float64)
    for start in range(0, len(waveforms), CHUNK):
        stop = start + CHUNK
        envelope = decay_envelope(rt60[start:stop], waveforms.shape[1], sr, scale_exponent, +1.0)
        offsets[start:stop] = (waveforms[start:stop] * envelope * rir_gain).mean(axis=1)
    return offsets


def remove_offsets(generated: np.ndarray, offsets: np.ndarray, rt60, sr: int, scale_exponent: float,
                   rir_gain: float) -> np.ndarray:
    """Subtract each offset in the model domain and restore the decay: generated - offset / rir_gain * exp(-a*k*t).

    Returns:
        [N, T] float32, ready to score
    """
    out = np.empty(generated.shape, dtype=np.float32)
    for start in range(0, len(generated), CHUNK):
        stop = start + CHUNK
        envelope = decay_envelope(rt60[start:stop], generated.shape[1], sr, scale_exponent, -1.0)
        out[start:stop] = generated[start:stop] - (offsets[start:stop, None] / rir_gain) * envelope
    return out


# =============================================================================
# Stored scores
# =============================================================================

def load_stored_metrics(run_dir, tag: str, generation_config: dict, sample_ids) -> tuple:
    """The stored per-pair metrics of this set, from the newest full evaluation scored with this script's settings.

    An evaluation qualifies when it scored this very set (same creation time), the whole split, and with
    the default speech, bands and T60 window this script scores with.

    Returns:
        (evaluation directory, list of per-pair metric dicts in sample_ids order)
    """
    root = Path(run_dir) / 'evaluation'
    candidates = []
    for path in [root / tag] + sorted(root.glob(f'{tag}_v*')):
        config_path = path / 'evaluation_config.json'
        if not config_path.exists() or not (path / 'metrics.csv').exists():
            continue
        with open(config_path) as f:
            config = json.load(f)
        if (config['generation'].get('created') == generation_config.get('created')
                and config['n_scored'] == config['n_split'] and config['lsd_speech'] == DEFAULT_SPEECH
                and list(config['octave_bands']) == list(DEFAULT_OCTAVE_BANDS)
                and list(config['t60_fit_range']) == list(DEFAULT_T60_FIT_RANGE)):
            candidates.append((config['created'], path))

    if not candidates:
        raise SystemExit(f'no full evaluation of {tag} with the default scoring settings under {root}; '
                         f'score it with run_evaluation.py first')

    path = max(candidates)[1]
    frame = pd.read_csv(path / 'metrics.csv').set_index('sample_id').loc[list(sample_ids)]
    metrics = frame.drop(columns=[c for c in IDENTITY_COLUMNS if c in frame.columns])
    return path, metrics.to_dict(orient='records')


# =============================================================================
# Report
# =============================================================================

def _column(rows: list, key: str) -> np.ndarray:
    return np.array([row.get(key, np.nan) for row in rows], dtype=np.float64)


def _share_improved(stored: list, removed: list, key: str) -> float:
    """Share of pairs, among those finite both times, whose error got smaller."""
    before, after = _column(stored, key), _column(removed, key)
    both = np.isfinite(before) & np.isfinite(after)
    return float((after[both] < before[both]).mean() * 100) if both.any() else np.nan


def format_offsets(gen_offsets: np.ndarray, ref_offsets: np.ndarray) -> list:
    """Table 1: the offsets' bias, the spread of their size, and how often a generated one exceeds almost every reference's."""
    ref_p99 = float(np.percentile(np.abs(ref_offsets), 99))
    beyond = float((np.abs(gen_offsets) > ref_p99).mean() * 100)

    header = (f"{'':<12}{'mean':>9}{'% > 0':>9}   |offset|:" + ''.join(f'{f"p{p}":>9}' for p in SIZE_PERCENTILES)
              + f"{'%( |gen_offset| > ref_p99 )':>30}")
    lines = ['OFFSET (model domain)', '-' * len(header), header]
    for label, values, share in (('generated', gen_offsets, f'{beyond:.1f}%'), ('reference', ref_offsets, '—')):
        positive = f'{(values > 0).mean() * 100:.1f}%'
        lines.append(f'{label:<12}{values.mean():>9.3f}{positive:>9}{"":12}'
                     + ''.join(f'{np.percentile(np.abs(values), p):>9.3f}' for p in SIZE_PERCENTILES) + f'{share:>30}')
    lines += ['',
              '  mean        the signed average offset: the bias. Positive means the offsets lean upward',
              '  % > 0       share of RIRs whose offset is positive',
              '  p25 … p99   percentiles of the offset size (sign ignored): the size that 25%, 50%, 75%, 95%, 99% of RIRs stay below',
              f'  ref_p99     {ref_p99:.3f}: the reference row\'s p99, the size that 99% of the references stay below',
              '  %( |gen_offset| > ref_p99 )   share of generated RIRs whose offset size is bigger than ref_p99,',
              '              i.e. bigger than the offsets of 99% of the real RIRs']
    return lines


def format_scores(stored_stats: dict, removed_stats: dict, stored: list, removed: list) -> list:
    """Table 2: every headline metric stored against offset removed, with the share of pairs that improved."""
    def mean(stats, key):
        entry = stats.get(key, np.nan)
        return entry['mean'] if isinstance(entry, dict) else entry

    # The kind decides which direction is better: an error shrinks, a correlation grows, a bias moves toward zero
    rows = [('T60 %', 't60_perc', 't60_perc', 2, 'error'), ('T60 corr', 't60_corr', None, 3, 'higher'),
            ('C50 MAE (dB)', 'c50_abs', 'c50_abs', 3, 'error'), ('C50 bias (dB)', 'c50_err', None, 3, 'bias'),
            ('DRR MAE (dB)', 'drr_abs', 'drr_abs', 3, 'error'), ('DRR bias (dB)', 'drr_err', None, 3, 'bias'),
            ('LSD @min (dB)', 'lsd_min', 'lsd_min', 3, 'error')]
    rows += [row for fc in DEFAULT_OCTAVE_BANDS for row in
             ((f'T60 {int(fc)} Hz MAE (s)', f't60_band_{int(fc)}_abs', f't60_band_{int(fc)}_abs', 4, 'error'),
              (f'T60 {int(fc)} Hz %', f't60_band_{int(fc)}_perc', f't60_band_{int(fc)}_perc', 2, 'error'))]

    header = f"{'metric':<22}{'improvement':>14}{'stored':>12}{'offset removed':>18}{'pairs improved':>18}"
    lines = ['SCORES', '-' * len(header), header]
    for label, key, per_pair, decimals, kind in rows:
        before, after = mean(stored_stats, key), mean(removed_stats, key)
        improvement = {'error': before - after, 'higher': after - before, 'bias': abs(before) - abs(after)}[kind]
        improved = f'{_share_improved(stored, removed, per_pair):.1f}%' if per_pair else '—'
        lines.append(f'{label:<22}{improvement:>+14.{decimals}f}{before:>12.{decimals}f}{after:>18.{decimals}f}{improved:>18}')
    lines += ['',
              '  improvement     how much removing the offset helped: positive is better, negative is worse.',
              '                  stored − removed for an error, removed − stored for T60 corr, |stored| − |removed| for a bias',
              '  stored          the score in the set\'s metrics.csv',
              '  offset removed  the same pairs, rescored after subtracting each RIR\'s offset',
              '  pairs improved  share of RIRs whose error got smaller',
              '  MAE             mean |generated − reference|;  bias  mean (generated − reference)',
              '  T60 %           mean |T60 generated − T60 reference| / T60 reference × 100',
              '  T60 corr        correlation of generated and reference T60 across RIRs',
              '  LSD @min        log-spectral distance on convolved speech, both cut to the shorter RIR',
              '  T60 <band> MAE  the T60 MAE in that octave band']
    return lines


def format_quartiles(gen_offsets: np.ndarray, stored: list, removed: list) -> list:
    """Table 3: the errors in each quarter of the RIRs, sorted by offset size, before and after removal."""
    size = np.abs(gen_offsets)
    edges = np.quantile(size, [0, 0.25, 0.5, 0.75, 1])
    group = np.clip(np.searchsorted(edges, size, side='right') - 1, 0, 3)

    metrics = (('T60 %', 't60_perc'), ('C50 MAE', 'c50_abs'), ('DRR MAE', 'drr_abs'))
    header = f"{'quartile':<10}{'|offset| range':>20}" + ''.join(f'{label + "  stored → removed":>30}' for label, _ in metrics)
    lines = ['BY OFFSET SIZE', '-' * len(header), header]
    for q in range(4):
        members = group == q
        cells = ''
        for _, key in metrics:
            before, after = np.nanmean(_column(stored, key)[members]), np.nanmean(_column(removed, key)[members])
            cells += f'{f"{before:.2f} → {after:.2f}":>30}'
        lines.append(f'{f"Q{q + 1}":<10}{f"{edges[q]:.3f} – {edges[q + 1]:.3f}":>20}' + cells)
    lines += ['',
              '  The RIRs sorted by offset size (sign ignored) and split into four equal groups: Q1 the smallest',
              '  offsets, Q4 the largest. Each cell is the group\'s mean error with the stored set and with the offset removed.']
    return lines


def format_figure_legend() -> list:
    """What each figure selects and what each of its columns shows."""
    return ['FIGURES',
            '-' * 100,
            f'  offset_by_size.png         the {PER_CATEGORY} smallest, {PER_CATEGORY} median and {PER_CATEGORY} largest offsets (sign ignored)',
            '  offset_by_<metric>_change.png   RIRs by the change in their error after removal (removed − stored):',
            f'                             the {PER_CATEGORY} most improved, {PER_CATEGORY} median and {PER_CATEGORY} most worsened, for T60 %, |C50 error| and LSD',
            '',
            '  Columns, one row per RIR:',
            '    1  the reference waveform',
            '    2  the generated waveform and the offset-removed one, overlaid on the same axis',
            '    3  the model domain (signal × exp(a·k·t) × rir_gain), both RIRs, with each offset drawn as a dashed line;',
            '       the y axis is clipped to the 99th percentile of |signal| so the tail stays visible',
            '    4  the energy decay curves of all three, with the T60 fit window dotted',
            '    5  each metric\'s reference value and its error, stored and with the offset removed, and both offsets']


def format_header(run_dir, tag: str, generation_config: dict, evaluation_dir: Path, n_pairs: int, n_split: int,
                  rir_domain: str, scale_exponent: float, rir_gain: float, length: int) -> list:
    """The report's opening: what was evaluated, and exactly how an offset is defined and removed."""
    produced = ("the model's raw output" if rir_domain == 'waveform'
                else "the waveform the model's spectrogram output converts to")
    g = generation_config
    clip = {True: 'on', False: 'off'}.get(g.get('clip_sample'), 'not recorded')
    return ['=' * 100, 'OFFSET EVALUATION', '=' * 100, '',
            f'Run:            {Path(run_dir).name}',
            f'Generations:    {tag}  ({g["sampler"]}, {g["num_inference_steps"]} steps, guidance {g["guidance_scale"]:g}, '
            f'seed {g["seed"]}, clip {clip})',
            f'Stored scores:  {evaluation_dir.name}/metrics.csv',
            f'Pairs:          {n_pairs:,} of {n_split:,}', '',
            'Definition',
            f'  offset          = mean over the {length:,} samples of  generated × exp(a·k·t) × rir_gain',
            f'                    with k = 3·ln(10) / rt60 from the conditioning rt60, a = scale_exponent ({scale_exponent:g}),',
            f'                    rir_gain = {rir_gain:g}. The signal averaged is {produced}.',
            f'  reference offset  the same, on the reference cropped or zero-padded to {length:,} samples, as in training.',
            '  offset removed  generated − offset / rir_gain × exp(−a·k·t): the offset subtracted in the model domain',
            '                    and the decay restored.', '']


# =============================================================================
# Figure selection
# =============================================================================

def _three_ways(order: np.ndarray, labels: tuple) -> list:
    """The first, middle and last PER_CATEGORY of an ordering, as (label, index) rows."""
    count = min(PER_CATEGORY, order.size)
    start = max(0, order.size // 2 - count // 2)
    groups = (order[:count], order[start:start + count], order[-count:][::-1])
    return [(label, int(index)) for label, group in zip(labels, groups) for index in group]


def select_by_size(gen_offsets: np.ndarray) -> list:
    """The smallest, median and largest offsets, sign ignored."""
    order = np.argsort(np.abs(gen_offsets))
    return _three_ways(order, ('smallest |offset|', 'median |offset|', 'largest |offset|'))


def select_by_change(stored: list, removed: list, key: str) -> list:
    """The RIRs whose error improved most, changed a median amount, and worsened most after removal."""
    change = _column(removed, key) - _column(stored, key)
    usable = np.flatnonzero(np.isfinite(change))
    order = usable[np.argsort(change[usable])]
    return _three_ways(order, ('most improved', 'median change', 'most worsened'))


# =============================================================================
# Figures
# =============================================================================

def _plot_generated_pair(ax, generated, removed, sr: int, xlim: float) -> None:
    """The generated waveform and its offset-removed copy on one axis; they differ by the decaying offset curve."""
    t = np.arange(len(generated)) / sr
    ax.plot(t, generated, lw=0.5, color=GEN_COLOUR, alpha=0.8, label='generated')
    ax.plot(t, removed, lw=0.5, color=REMOVED_COLOUR, alpha=0.8, label='offset removed')
    ax.set_xlim(0, xlim)
    ax.set_title('generated and offset removed', fontsize=8)
    ax.set_xlabel('s', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc='upper right')


def _plot_model_domain(ax, gen_flat, ref_flat, gen_offset: float, ref_offset: float, sr: int) -> None:
    """Both RIRs in the model domain, each offset as a dashed line, the y axis clipped so the tail stays visible."""
    t = np.arange(len(gen_flat)) / sr
    ax.plot(t, ref_flat, lw=0.4, color=REF_COLOUR, alpha=0.6)
    ax.plot(t, gen_flat, lw=0.4, color=GEN_COLOUR, alpha=0.6)
    ax.axhline(ref_offset, color=REF_COLOUR, ls='--', lw=1.2, label=f'ref offset {ref_offset:+.3f}')
    ax.axhline(gen_offset, color=GEN_COLOUR, ls='--', lw=1.2, label=f'gen offset {gen_offset:+.3f}')

    limit = max(np.percentile(np.abs(np.concatenate([gen_flat, ref_flat])), 99), 1.5 * abs(gen_offset))
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-limit, limit)
    ax.set_title('model domain (y clipped at p99 of |signal|)', fontsize=8)
    ax.set_xlabel('s', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc='upper right')


def _plot_three_edcs(ax, reference, generated, removed, sr: int, xlim: float) -> None:
    """The energy decay curves of the reference, the generated and the offset-removed RIR, with the T60 fit window."""
    for signal, colour, label in ((reference, REF_COLOUR, 'reference'), (generated, GEN_COLOUR, 'generated'),
                                  (removed, REMOVED_COLOUR, 'offset removed')):
        edc = compute_edc(np.asarray(signal, dtype=np.float64))
        ax.plot(np.arange(len(edc)) / sr, edc, lw=0.9, color=colour, label=label)
    _draw_fit_window(ax, DEFAULT_T60_FIT_RANGE)
    ax.set_xlim(0, xlim)
    ax.set_ylim(*EDC_YLIM)
    ax.set_title('EDC', fontsize=8)
    ax.set_xlabel('s', fontsize=7)
    ax.set_ylabel('dB', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc='upper right')


def _comparison_lines(identity: dict, stored: dict, removed: dict, gen_offset: float, ref_offset: float) -> list:
    """Each metric's reference value and its error stored and removed, the two offsets, and the scenario."""
    def cell(value, spec):
        return spec.format(value) if value is not None and np.isfinite(value) else '—'

    lines = [f'{"":<9}{"ref":>9}{"err stored":>12}{"err removed":>13}']
    for label, prefix, spec in (('T60 s', 't60', '{:.3f}'), ('C50 dB', 'c50', '{:.2f}'), ('DRR dB', 'drr', '{:.2f}')):
        lines.append(f'{label:<9}{cell(stored.get(f"{prefix}_ref"), spec):>9}'
                     f'{cell(stored.get(f"{prefix}_err"), "{:+.3f}"):>12}{cell(removed.get(f"{prefix}_err"), "{:+.3f}"):>13}')
    lines.append(f'{"LSD dB":<9}{"":>9}{cell(stored.get("lsd_min"), "{:.3f}"):>12}{cell(removed.get("lsd_min"), "{:.3f}"):>13}')
    lines += ['', f'offset   gen {gen_offset:+.3f}   ref {ref_offset:+.3f}',
              f"scene    {identity.get('scene', '—')}",
              f"room     {identity.get('room_id', '—')}  ({identity.get('room_type', '—')})",
              f"distance {identity.get('distance_m', np.nan):.2f} m"]
    return lines


def _plot_comparison_box(ax, lines: list) -> None:
    """The comparison text inside a framed panel."""
    ax.axis('off')
    ax.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.92, boxstyle='round,pad=0.015', transform=ax.transAxes,
                                facecolor='#f6f6f4', edgecolor='#9a9a9a', lw=0.9, zorder=0))
    ax.text(0.05, 0.93, '\n'.join(lines), transform=ax.transAxes, va='top', ha='left', fontsize=7.5,
            family='monospace', zorder=1)


def plot_offset_rows(selected: list, data: dict, title: str, save_path) -> None:
    """One row per selected RIR: reference, generated with offset removed, model domain, three EDCs, the numbers.

    Args:
        selected:  (category label, index) rows, as the select_ functions return them
        data:      the per-pair arrays and rows evaluate_set builds
        title:     the figure's title
        save_path: where the png goes
    """
    sr = data['sr']
    fig, axes = plt.subplots(len(selected), 5, figsize=(24, 2.7 * len(selected)), squeeze=False,
                             gridspec_kw={'width_ratios': [1, 1.2, 1.2, 1, 1.3]})

    for row_axes, (category, i) in zip(axes, selected):
        reference = np.asarray(data['references'][i], dtype=np.float64)
        generated, removed = data['generated'][i], data['removed_waveforms'][i]
        xlim = _axis_limit(sr, None, reference, generated)

        _plot_waveform(row_axes[0], reference, sr, REF_COLOUR,
                       f'{category} · {data["sample_ids"][i]}\nref {len(reference) / sr:.2f} s', xlim)
        _plot_generated_pair(row_axes[1], generated, removed, sr, xlim)
        _plot_model_domain(row_axes[2], data['gen_flat'](i), data['ref_flat'](i),
                           data['gen_offsets'][i], data['ref_offsets'][i], sr)
        _plot_three_edcs(row_axes[3], reference, generated, removed, sr, xlim)
        _plot_comparison_box(row_axes[4], _comparison_lines(data['identities'][i], data['stored'][i],
                                                            data['removed'][i], data['gen_offsets'][i],
                                                            data['ref_offsets'][i]))

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def write_figures(target_dir: Path, data: dict, title_base: str) -> list:
    """The by-size figure and one by-change figure per metric in CHANGE_FIGURES.

    Returns:
        The file names written.
    """
    figures = [('offset_by_size.png', select_by_size(data['gen_offsets']), 'selected by offset size')]
    figures += [(f'offset_by_{name}_change.png', select_by_change(data['stored'], data['removed'], key),
                 f'selected by change in {label} after removal') for name, key, label in CHANGE_FIGURES]

    for file_name, selected, selection in figures:
        plot_offset_rows(selected, data, f'{title_base} · {selection}', target_dir / file_name)
    return [file_name for file_name, _, _ in figures]


# =============================================================================
# Main
# =============================================================================

def evaluate_set(run_dir, tag: str, run_config: dict, args) -> None:
    """Measure, remove and rescore one generation set, and write its report and figures."""
    # ---------- Load the set, its references and its stored scores ----------
    generations = load_generations(generation_dir(run_dir, tag))
    config = generations['config']
    if config['unscaling'] != 'condition_rt60':
        raise SystemExit(f'{tag} was un-scaled as {config["unscaling"]!r}; the offset is defined only for condition_rt60')
    if args.limit:
        generations = {**generations, 'sample_id': generations['sample_id'][:args.limit],
                       'generated': generations['generated'][:args.limit]}

    references = load_test_references(config['split_id'])
    check_generations_match_store(generations, references)
    n = len(generations['sample_id'])
    sample_ids = [str(s) for s in generations['sample_id']]
    evaluation_dir, stored = load_stored_metrics(run_dir, tag, config, sample_ids)
    print(f'  stored scores: {evaluation_dir.name}/metrics.csv')

    # ---------- Offsets ----------
    sr, length = config['sr_target'], generations['generated'].shape[1]
    domain_converter = DomainConverter.from_run_config(run_config)
    scale_exponent, rir_gain = domain_converter.scale_exponent, domain_converter.rir_gain
    rt60 = np.asarray(references['rt60'][:n], dtype=np.float64)

    generated = generations['generated'].astype(np.float64)
    ref_fitted = fit_to_length(references['references'][:n], length)
    gen_offsets = measure_offsets(generated, rt60, sr, scale_exponent, rir_gain)
    ref_offsets = measure_offsets(ref_fitted, rt60, sr, scale_exponent, rir_gain)
    print(f'  offsets: generated median {np.median(gen_offsets):.3f}, reference median {np.median(ref_offsets):.3f}')

    # ---------- Rescore with the offsets removed ----------
    removed_waveforms = remove_offsets(generated, gen_offsets, rt60, sr, scale_exponent, rir_gain)
    tasks, identities = build_tasks({'sample_id': generations['sample_id'], 'generated': removed_waveforms},
                                    references, n)
    rows = score_rows(tasks, identities, sr, load_dry_signal(DEFAULT_SPEECH, sr), DEFAULT_OCTAVE_BANDS,
                      tuple(DEFAULT_T60_FIT_RANGE), workers=args.workers)
    removed = [{k: v for k, v in row.items() if k not in IDENTITY_COLUMNS} for row in rows]

    # ---------- Report ----------
    target_dir = resolve_output_dir(Path(run_dir) / 'evaluation', f'offset_eval_{tag}' + (f'_n{args.limit}' if args.limit else ''))
    target_dir.mkdir(parents=True)
    lines = format_header(run_dir, tag, config, evaluation_dir, n, len(references['sample_id']),
                          run_config['model_config']['rir_domain'], scale_exponent, rir_gain, length)
    lines += format_offsets(gen_offsets, ref_offsets) + ['', '']
    lines += format_scores(aggregate(stored), aggregate(removed), stored, removed) + ['', '']
    lines += format_quartiles(gen_offsets, stored, removed) + ['', '']
    lines += format_figure_legend() + ['', '=' * 100]
    (target_dir / 'report.txt').write_text('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))

    # ---------- Figures ----------
    def flattened(signal_row):
        return lambda i: signal_row[i] * decay_envelope(rt60[i:i + 1], length, sr, scale_exponent, +1.0)[0] * rir_gain

    data = {'sr': sr, 'sample_ids': sample_ids, 'identities': identities, 'stored': stored, 'removed': removed,
            'references': references['references'][:n], 'generated': generated, 'removed_waveforms': removed_waveforms,
            'gen_offsets': gen_offsets, 'ref_offsets': ref_offsets,
            'gen_flat': flattened(generated), 'ref_flat': flattened(ref_fitted)}
    written = write_figures(target_dir, data, f'{Path(run_dir).name} · {tag}')
    print(f'\nWritten to {target_dir}:\n  report.txt  ' + '  '.join(written))


def main():
    args = parse_args()
    with open(Path(args.run_dir) / 'run_config.json') as f:
        run_config = json.load(f)
    if run_config['model_config']['rir_domain'] == 'latent':
        raise SystemExit('A latent run has no generated offset to measure: the offset comes from scale_rir and rir_gain, '
                         'and a latent run uses neither.')

    for tag in args.tag:
        print(f'\n---------- {Path(args.run_dir).name} · {tag} ----------')
        evaluate_set(args.run_dir, tag, run_config, args)


if __name__ == '__main__':
    main()
