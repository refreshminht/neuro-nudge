"""Report Figures 5 and 8 in the grayscale/hatch style of the other report figures.

Figure 5: execution-vs-imagery balanced accuracy for the five EEG representations
(seven held-out participants, 15 sensorimotor channels).
Figure 8: (a) paired participant-level differences (fig_M3, from
src/paired_model_comparison.py) stacked over (b) training-seed robustness and
excluded-run evaluation.

The five representation accuracies and the excluded-run values come from
Ozgur's results files, which are not in this repository, so they are entered
below. Seed values are read from participant_model_ba.csv.

Run:  python -m src.plot_fig05_fig08
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BA = ROOT / 'results' / 'final_presentation' / 'statistics' / 'participant_model_ba.csv'
OUT = ROOT / 'figures' / 'final_presentation'

REPRESENTATIONS = [('Ordinary\nCNN', 53.81, ('white', '///')),
                   ('RMS-normalized\nCNN', 59.05, ('#4d4d4d', '')),
                   ('Absolute\nmu/beta power', 55.87, ('#bdbdbd', '')),
                   ('Mu/beta\nratio', 52.06, ('white', '...')),
                   ('Relative\nspectral shape', 48.25, ('white', '\\\\\\'))]
DEV = {'Ordinary CNN': 54.52, 'RMS CNN': 59.05, 'Absolute power': 50.95}
EXCLUDED = {'Ordinary CNN': 51.43, 'RMS CNN': 50.48, 'Absolute power': 54.76}


def finish(ax, ylabel=True):
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_ylim(0, 80)
    if ylabel:
        ax.set_ylabel('Validation balanced accuracy (%)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)


def fig05():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (label, v, (fill, hatch)) in enumerate(REPRESENTATIONS):
        ax.bar(i, v, 0.62, color=fill, hatch=hatch, edgecolor='black')
        ax.text(i, v + 1.2, f'{v:.2f}%', ha='center', fontsize=10)
    ax.set_xticks(range(len(REPRESENTATIONS)))
    ax.set_xticklabels([r[0] for r in REPRESENTATIONS], fontsize=9.5)
    finish(ax)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig05_representations.{ext}', dpi=200)
    plt.close(fig)


def fig08():
    d = pd.read_csv(BA)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    seeds, w = [42, 123, 2026], 0.38
    styles = [('Ordinary CNN', 'Ordinary CNN', ('white', '///')),
              ('RMS-normalized CNN', 'RMS-normalized CNN', ('#4d4d4d', ''))]
    for k, (model, label, (fill, hatch)) in enumerate(styles):
        vals = [d[(d.model == model) & (d.seed == s)].balanced_accuracy_pct.mean() for s in seeds]
        xs = np.arange(3) + (k - 0.5) * w
        a.bar(xs, vals, w, color=fill, hatch=hatch, edgecolor='black', label=label)
        for xi, v in zip(xs, vals):
            a.text(xi, v + 1.2, f'{v:.1f}', ha='center', fontsize=9)
    a.set_xticks(range(3))
    a.set_xticklabels([str(s) for s in seeds])
    a.set_xlabel('Training seed', fontsize=10)
    a.set_title('Training-seed robustness', fontsize=10.5)
    finish(a)
    a.legend(fontsize=8.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)

    names = list(DEV)
    for k, (vals, (fill, hatch), label) in enumerate(((DEV, ('#4d4d4d', ''), 'Development validation'),
                                                      (EXCLUDED, ('white', '///'), 'Excluded runs and participants'))):
        xs = np.arange(3) + (k - 0.5) * w
        b.bar(xs, [vals[n] for n in names], w, color=fill, hatch=hatch, edgecolor='black', label=label)
        for xi, n in zip(xs, names):
            b.text(xi, vals[n] + 1.2, f'{vals[n]:.1f}', ha='center', fontsize=9)
    b.set_xticks(range(3))
    b.set_xticklabels(names)
    b.set_title('Excluded-run evaluation', fontsize=10.5)
    finish(b, ylabel=False)
    b.legend(fontsize=8.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    bottom = OUT / '_fig08b.png'
    fig.savefig(bottom, dpi=200)
    plt.close(fig)

    top, bot = mpimg.imread(OUT / 'fig_M3_paired_model_differences.png'), mpimg.imread(bottom)
    h = [top.shape[0] / top.shape[1], bot.shape[0] / bot.shape[1]]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 8.4 * sum(h)), gridspec_kw={'height_ratios': h})
    for ax, img, letter in zip(axes, (top, bot), ('(a)', '(b)')):
        ax.imshow(img)
        ax.axis('off')
        ax.text(0, 1, letter, transform=ax.transAxes, fontsize=12, va='top')
    plt.subplots_adjust(0, 0, 1, 1, 0, 0.03)
    fig.savefig(OUT / 'fig08_uncertainty_excluded_runs.png', dpi=200)
    plt.close(fig)
    bottom.unlink()


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    fig05()
    fig08()
    print('saved fig05_representations and fig08_uncertainty_excluded_runs')
