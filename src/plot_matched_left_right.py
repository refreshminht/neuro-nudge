"""Figure M6: matched left vs right comparison on held-out participants.

Every decoder uses the same 12 training participants, runs and channels.
Reads results/final_presentation/left_right_matched/summary.csv
(written by src/matched_left_right.py); no models are retrained.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / 'results' / 'final_presentation' / 'left_right_matched' / 'summary.csv'
OUT = ROOT / 'figures' / 'final_presentation'

DECODERS = ['CSP + LDA', 'Temporal CNN', 'LSTM']
# grayscale fills and hatches, matching the other report figures
STYLES = [('#4d4d4d', ''), ('white', '///'), ('white', '...')]
PANELS = [('64 channels', 'All 64 channels'), ('15 central channels', '15 central channels')]


def main():
    s = pd.read_csv(SUMMARY)
    s = s[s['kind'] == 'accuracy'].set_index(['channels', 'quantity'])
    # participant means from the unrounded per-participant scores (summary.csv stores
    # two decimals, so e.g. 55.1505 would be stored as 55.15 and drawn as 55.1)
    by_subject = pd.read_csv(SUMMARY.parent / 'balanced_accuracy_by_subject.csv')
    means = by_subject.groupby(['channels', 'decoder'])['balanced_accuracy_pct'].mean()
    s['mean_pct'] = [means.loc[idx] for idx in s.index]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        r = s.loc[key].loc[DECODERS]
        x = range(len(DECODERS))
        for xi, m, (fill, hatch) in zip(x, r['mean_pct'], STYLES):
            ax.bar(xi, m, color=fill, hatch=hatch, edgecolor='black', width=0.6)
        ax.errorbar(x, r['mean_pct'], yerr=[r['mean_pct'] - r['ci95_low_pct'], r['ci95_high_pct'] - r['mean_pct']],
                    fmt='none', color='black', capsize=4)
        for xi, (m, hi) in enumerate(zip(r['mean_pct'], r['ci95_high_pct'])):
            ax.text(xi, hi + 1.5, f'{m:.1f}%', ha='center', fontsize=12)
        ax.axhline(50, color='black', linestyle='--', linewidth=1)
        ax.set_xticks(list(x))
        ax.set_xticklabels(DECODERS, fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=13)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Balanced accuracy (%)', fontsize=12)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig_M6_left_right_matched.{ext}', dpi=200)
    print('saved', OUT / 'fig_M6_left_right_matched.png')


if __name__ == '__main__':
    main()
