"""Execution vs. imagery: development validation vs. excluded run pair.

Protocol: train on execution R03/R07 and imagery R04/R08 from S001-S028,
select checkpoints on S029-S035 (development validation), then evaluate on
execution R11 and imagery R12 from S036-S042 (excluded-run evaluation).

The per-model results files for this experiment are not in this repository,
so the six balanced accuracies reported in the final report are entered
below. Replace them with values read from the results files if those are added.

Run:  python -m src.plot_excluded_run
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'final_presentation'

MODELS = ['Ordinary CNN', 'RMS-normalized\nCNN', 'Absolute mu/beta\nspectral baseline']
DEV = [54.52, 59.05, 50.95]        # development validation, S029-S035
EXCLUDED = [51.43, 50.48, 54.76]   # excluded runs R11/R12, S036-S042


def main():
    fig, ax = plt.subplots(figsize=(7, 4.0))
    x = np.arange(len(MODELS))
    w = 0.38
    for vals, off, fill, hatch, label in (
            (DEV, -0.5, '#4d4d4d', '', 'Development validation (R03/R07 vs. R04/R08)'),
            (EXCLUDED, 0.5, 'white', '///', 'Excluded runs (R11 vs. R12)')):
        xs = x + off * w
        ax.bar(xs, vals, w, color=fill, hatch=hatch, edgecolor='black', label=label)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 1.2, f'{v:.1f}%', ha='center', fontsize=10)
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Balanced accuracy (%)', fontsize=11)
    ax.legend(fontsize=9, loc='upper right', frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig_excluded_run.{ext}', dpi=200)
    print('saved', OUT / 'fig_excluded_run.png')


if __name__ == '__main__':
    main()
