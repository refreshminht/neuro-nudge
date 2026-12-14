"""Execution vs. imagery: CNN robustness across seeds and validation participants.

(A) Validation balanced accuracy of the ordinary and RMS-normalized CNNs for
each of the three seeds (42, 123, 2026).
(B) Balanced accuracy of each validation participant (S036-S042) for both CNNs
(seed 42) and the absolute mu/beta spectral baseline.

Reads results/final_presentation/statistics/participant_model_ba.csv
(written by src/paired_model_comparison.py); no models are retrained.

Run:  python -m src.plot_seed_robustness
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BA = ROOT / 'results' / 'final_presentation' / 'statistics' / 'participant_model_ba.csv'
OUT = ROOT / 'figures' / 'final_presentation'

CNNS = ['Ordinary CNN', 'RMS-normalized CNN']
SPECTRAL = 'Absolute mu/beta spectral'
STYLE = {'Ordinary CNN': ('white', '///'),
         'RMS-normalized CNN': ('#4d4d4d', ''),
         SPECTRAL: ('#bdbdbd', '')}
LABEL = {'Ordinary CNN': 'Ordinary CNN', 'RMS-normalized CNN': 'RMS-normalized CNN',
         SPECTRAL: 'Mu/beta spectral baseline'}


def main():
    d = pd.read_csv(BA)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={'width_ratios': [2, 3]})

    # (A) mean over participants for each seed (equal trials per participant,
    # so this equals the pooled validation balanced accuracy)
    seeds = [42, 123, 2026]
    w = 0.38
    for k, m in enumerate(CNNS):
        vals = [d[(d.model == m) & (d.seed == s)].balanced_accuracy_pct.mean() for s in seeds]
        x = np.arange(len(seeds)) + (k - 0.5) * w
        fill, hatch = STYLE[m]
        a.bar(x, vals, w, color=fill, hatch=hatch, edgecolor='black', label=LABEL[m])
        for xi, v in zip(x, vals):
            a.text(xi, v + 1.2, f'{v:.1f}', ha='center', fontsize=9)
    a.set_xticks(range(len(seeds)))
    a.set_xticklabels([f'Seed {s}' for s in seeds], fontsize=10.5)
    a.set_ylabel('Validation balanced accuracy (%)', fontsize=11)
    a.set_title('Across random seeds', fontsize=11.5)

    # (B) per participant: CNNs at seed 42, spectral baseline (no seed)
    models = CNNS + [SPECTRAL]
    subjects = sorted(d.subject.unique())
    w = 0.27
    for k, m in enumerate(models):
        sub = d[(d.model == m) & (d.seed == (0 if m == SPECTRAL else 42))].set_index('subject')
        x = np.arange(len(subjects)) + (k - 1) * w
        fill, hatch = STYLE[m]
        b.bar(x, sub.loc[subjects, 'balanced_accuracy_pct'], w, color=fill, hatch=hatch,
              edgecolor='black', label=LABEL[m])
    b.set_xticks(range(len(subjects)))
    b.set_xticklabels(subjects, fontsize=10)
    b.set_title('Across validation participants (CNN seed 42)', fontsize=11.5)
    b.legend(fontsize=9, loc='upper right', frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.0))

    for ax, letter in ((a, 'A'), (b, 'B')):
        ax.axhline(50, color='black', linestyle='--', linewidth=1)
        ax.set_ylim(0, 100)
        ax.spines[['top', 'right']].set_visible(False)
        ax.text(-0.1, 1.04, letter, transform=ax.transAxes, fontsize=14, fontweight='bold')
    a.legend(fontsize=9, loc='upper left', frameon=False)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig_seed_robustness.{ext}', dpi=200)
    print('saved', OUT / 'fig_seed_robustness.png')


if __name__ == '__main__':
    main()
