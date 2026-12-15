"""Figure 4: CNN seed robustness and participant-level generalization.

Run from the neuro-nudge repository root:
  python figures/create_figure4_journal.py \
      --seed-csv results/condition_cnn_multiseed_50/all_seeds_validation.csv \
      --participant-csv results/condition_spectral_subject_50/participant_validation_comparison.csv \
      --out-dir figures

This script reads saved measured validation results. It never trains models.
Outputs high-resolution PNG, vector PDF, and editable SVG.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

OUT_NAME = 'Figure_4_Robustness_and_Generalization_Journal'
MODES = ['ordinary', 'power_normalized']
MODELS = ['cnn_ordinary', 'cnn_power_normalized', 'absolute_log_power']
SUBJECTS = [f'S{i:03d}' for i in range(36, 43)]
SEEDS = [42, 123, 2026]


def load_data(seed_csv: Path, participant_csv: Path):
    if not seed_csv.is_file():
        raise FileNotFoundError(f'Missing seed results: {seed_csv}')
    if not participant_csv.is_file():
        raise FileNotFoundError(f'Missing participant results: {participant_csv}')
    sd = pd.read_csv(seed_csv)
    pp = pd.read_csv(participant_csv)
    for cols, frame, label in [
        (['seed', 'mode', 'val_balanced_accuracy'], sd, 'seed CSV'),
        (['model', 'subject', 'balanced_accuracy'], pp, 'participant CSV'),
    ]:
        missing = set(cols) - set(frame.columns)
        if missing:
            raise ValueError(f'{label} lacks columns: {sorted(missing)}')
    sd = sd.loc[sd['mode'].isin(MODES) & sd['seed'].isin(SEEDS)].copy()
    pp = pp.loc[pp['model'].isin(MODELS) & pp['subject'].isin(SUBJECTS)].copy()
    if len(sd) != 6 or sd.duplicated(['seed', 'mode']).any():
        raise ValueError('Expected exactly six unique seed/mode combinations (3 seeds x 2 CNNs).')
    if len(pp) != 21 or pp.duplicated(['subject', 'model']).any():
        raise ValueError('Expected exactly 21 unique subject/model rows (7 x 3).')
    if not np.isfinite(sd['val_balanced_accuracy']).all() or not np.isfinite(pp['balanced_accuracy']).all():
        raise ValueError('Nonfinite balanced accuracy in input CSV.')
    if not (sd['val_balanced_accuracy'].between(0, 1).all() and pp['balanced_accuracy'].between(0, 1).all()):
        raise ValueError('Expected balanced accuracy as 0-to-1 fractions, not 0-to-100 percentages.')
    s = sd.pivot(index='seed', columns='mode', values='val_balanced_accuracy').loc[SEEDS, MODES] * 100
    p = pp.pivot(index='subject', columns='model', values='balanced_accuracy').loc[SUBJECTS, MODELS] * 100
    # Both panels must share the identical seed-42 CNN results.
    for mode, model in zip(MODES, MODELS[:2]):
        if abs(s.loc[42, mode] - float(p[model].mean())) > 0.015:
            raise ValueError(f'Seed-42 overall/subject-level mean disagreement for {mode}.')
    return s, p


def create(seed_df, part_df, out_dir: Path):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9,
        'axes.labelsize': 9.2,
        'xtick.labelsize': 8.6,
        'ytick.labelsize': 8.6,
        'legend.fontsize': 8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.linewidth': 0.8,
        'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(7.45, 6.75), facecolor='white')
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.05],
                          left=0.145, right=0.975, top=0.915, bottom=0.105, hspace=0.47)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # (A) Seed comparison. A bar-chart baseline begins at zero to avoid overstating gaps.
    xx = np.arange(len(SEEDS), dtype=float)
    width = 0.31
    for vals, offset, face, edge, name in [
        (seed_df['ordinary'].to_numpy(), -width/2, '#B7B7B7', '#666666', 'Ordinary CNN'),
        (seed_df['power_normalized'].to_numpy(), width/2, '#4A4A4A', '#303030', 'RMS-normalized CNN'),
    ]:
        bars = ax1.bar(xx + offset, vals, width=width, color=face, edgecolor=edge,
                       linewidth=0.7, label=name, zorder=3)
        for bar, val in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width()/2, val + 1.0, f'{val:.1f}',
                     ha='center', va='bottom', fontsize=8.4)
    ax1.axhline(50, color='#777777', linestyle=(0, (4, 3)), linewidth=0.9, zorder=4)
    ax1.set_ylim(0, 75)
    ax1.set_yticks([0, 20, 40, 60])
    ax1.set_xticks(xx, [str(x) for x in SEEDS])
    ax1.set_ylabel('Validation balanced accuracy (%)')
    ax1.set_xlabel('Training seed', labelpad=4)
    ax1.legend(loc='upper right', frameon=False, ncol=1, borderpad=0, handlelength=1.5, bbox_to_anchor=(1, 1.015))
    fig.text(0.045, 0.965, '(A)', fontsize=10.5, ha='left', va='top')
    ax1.spines[['top', 'right']].set_visible(False)
    ax1.tick_params(axis='both', direction='out', length=3, width=0.8)

    # (B) Seven held-out validation participants: selected classifiers only.
    x = np.arange(len(SUBJECTS))
    styles = [
        ('cnn_ordinary', 'Ordinary CNN', '#9A9A9A', 's', '--'),
        ('cnn_power_normalized', 'RMS-normalized CNN', '#252525', 'o', '-'),
        ('absolute_log_power', 'Absolute mu/beta power', '#676767', '^', ':'),
    ]
    for model, label, col, marker, ls in styles:
        ax2.plot(x, part_df[model].to_numpy(), label=label, color=col,
                 linewidth=1.65, linestyle=ls, marker=marker, markersize=5.1,
                 markeredgewidth=0.7, markeredgecolor=col, markerfacecolor='white', zorder=3)
    ax2.axhline(50, color='#777777', linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    ax2.set_xticks(x, SUBJECTS)
    ax2.set_xlim(-0.2, 6.2)
    ax2.set_ylim(35, 80)
    ax2.yaxis.set_major_locator(MultipleLocator(10))
    ax2.set_ylabel('Validation balanced accuracy (%)')
    ax2.set_xlabel('Validation participant', labelpad=5)
    ax2.legend(frameon=False, loc='upper right', ncol=1, borderpad=0,
               handlelength=2.3, labelspacing=0.35, bbox_to_anchor=(1, 1.02))
    fig.text(0.045, 0.496, '(B)', fontsize=10.5, ha='left', va='top')
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.tick_params(axis='both', direction='out', length=3, width=0.8)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf', 'svg']:
        kw = {'dpi': 600} if ext == 'png' else {}
        fig.savefig(out_dir / f'{OUT_NAME}.{ext}', facecolor='white', bbox_inches='tight', pad_inches=0.12, **kw)
    plt.close(fig)
    print('Saved:', out_dir.resolve() / f'{OUT_NAME}.png')
    print('Three-seed mean BA (%):')
    print(seed_df.mean().round(3).to_string())
    print('Participants:', ', '.join(SUBJECTS))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed-csv', type=Path,
                    default=Path('results/condition_cnn_multiseed_50/all_seeds_validation.csv'))
    ap.add_argument('--participant-csv', type=Path,
                    default=Path('results/condition_spectral_subject_50/participant_validation_comparison.csv'))
    ap.add_argument('--out-dir', type=Path, default=Path('figures'))
    args = ap.parse_args()
    seed_df, part_df = load_data(args.seed_csv, args.participant_csv)
    create(seed_df, part_df, args.out_dir)

if __name__ == '__main__':
    main()
