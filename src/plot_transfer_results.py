"""Figure 1: execution-trained left/right decoding and zero-shot imagery transfer.

(A) Execution-validation (R07) balanced accuracy of the temporal CNN, LSTM and
CSP + LDA, all trained on R03 (S001-S020).
(B) The selected LSTM checkpoint on held-out execution (R11) and on imagery
runs (R04/R08/R12), with no imagery-specific fine-tuning.

Reads results/model_comparison_20/left_right_confidence_intervals.csv
(written by src/confidence_intervals.py); no models are retrained.
Error bars are participant-bootstrap 95% confidence intervals.

Run:  python -m src.plot_transfer_results
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / 'results' / 'model_comparison_20' / 'left_right_confidence_intervals.csv'
OUT = ROOT / 'figures' / 'final_presentation'

PANEL_A = [('Temporal CNN, validation R07', 'Temporal CNN', ('white', '///')),
           ('LSTM, validation R07', 'LSTM', ('#4d4d4d', '')),
           ('CSP + LDA, validation R07', 'CSP + LDA', ('#bdbdbd', ''))]
PANEL_B = [('LSTM, held-out execution R11', 'Execution\n(R11)', ('#4d4d4d', '')),
           ('LSTM, held-out imagery R04/R08/R12', 'Imagery\n(R04, R08, R12)', ('white', '...'))]


def panel(ax, rows, table, letter, title):
    for i, (key, _, (fill, hatch)) in enumerate(rows):
        r = table.loc[key]
        m, lo, hi = r['balanced_accuracy_pct'], r['ci95_low_pct'], r['ci95_high_pct']
        ax.bar(i, m, color=fill, hatch=hatch, edgecolor='black', width=0.6)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt='none', color='black', capsize=4)
        ax.text(i, hi + 1.5, f'{m:.1f}%', ha='center', fontsize=11)
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([label for _, label, _ in rows], fontsize=10.5)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=11.5)
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=14, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)


def main():
    table = pd.read_csv(CI).set_index('result')
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={'width_ratios': [3, 2]})
    panel(a, PANEL_A, table, 'A', 'Execution validation (R07)')
    panel(b, PANEL_B, table, 'B', 'Selected LSTM, held-out runs')
    a.set_ylabel('Balanced accuracy (%)', fontsize=11.5)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig04_transfer_results.{ext}', dpi=200)
    print('saved', OUT / 'fig04_transfer_results.png')


if __name__ == '__main__':
    main()
