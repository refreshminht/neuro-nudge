"""Report Figure 3: left/right decoding, in the grayscale/hatch style of the other report figures.

(a) Within-participant (same participant, new run) and participant-held-out
    balanced accuracy for CSP + LDA (64 and 15 channels), TemporalCNN and LSTM.
(b) Matched held-out comparison with all 64 channels and with the 15 central
    channels.

Participant means are computed from the unrounded per-participant scores, so
values that sit on a rounding boundary (e.g. 55.1505) are shown correctly (55.2).

Run:  python -m src.plot_fig03_left_right
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from src.plot_left_right_protocols import cross_summary, within_summary

ROOT = Path(__file__).resolve().parents[1]
MATCHED = ROOT / 'results' / 'final_presentation' / 'left_right_matched'
OUT = ROOT / 'figures' / 'final_presentation'

# grayscale fills and hatches (fill, hatch), matching the other report figures
COLORS = {'CSP + LDA, 64 channels': ('#bdbdbd', ''), 'CSP + LDA, 15 central channels': ('#4d4d4d', ''),
          'Temporal CNN': ('white', '///'), 'LSTM': ('white', '...')}
LABELS = {'CSP + LDA, 64 channels': 'CSP + LDA\n64 channels', 'CSP + LDA, 15 central channels': 'CSP + LDA\n15 central',
          'Temporal CNN': 'Temporal CNN', 'LSTM': 'LSTM'}


def bars(ax, names, means, lows, highs, colors, labels, title):
    x = range(len(names))
    for xi, m, (fill, hatch) in zip(x, means, colors):
        ax.bar(xi, m, color=fill, hatch=hatch, edgecolor='black', width=0.62)
    ax.errorbar(x, means, yerr=[[m - l for m, l in zip(means, lows)], [h - m for m, h in zip(means, highs)]],
                fmt='none', color='black', capsize=3, lw=1)
    for xi, m, h in zip(x, means, highs):
        ax.text(xi, h + 1.5, f'{m:.1f}%', ha='center', fontsize=8)
    ax.axhline(50, color='black', ls='--', lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)


def main():
    w, c = within_summary(), cross_summary()
    order = list(COLORS)

    s = pd.read_csv(MATCHED / 'summary.csv')
    s = s[s['kind'] == 'accuracy'].set_index(['channels', 'quantity'])
    subj = pd.read_csv(MATCHED / 'balanced_accuracy_by_subject.csv')
    means = subj.groupby(['channels', 'decoder'])['balanced_accuracy_pct'].mean()
    dec = ['CSP + LDA', 'Temporal CNN', 'LSTM']
    dec_color = {'CSP + LDA': ('#4d4d4d', ''), 'Temporal CNN': ('white', '///'), 'LSTM': ('white', '...')}

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw={'width_ratios': [4, 4, 3, 3]})
    for ax, table, title in ((axes[0], w, 'Same participant, new run'), (axes[1], c, 'New participant (held out)')):
        t = table.loc[order]
        bars(ax, order, t['mean'].tolist(), t['low'].tolist(), t['high'].tolist(),
             [COLORS[k] for k in order], [LABELS[k] for k in order], title)
    for ax, key, title in ((axes[2], '64 channels', 'All 64 channels'),
                           (axes[3], '15 central channels', '15 central channels')):
        bars(ax, dec, [means.loc[(key, d)] for d in dec],
             [s.loc[(key, d), 'ci95_low_pct'] for d in dec], [s.loc[(key, d), 'ci95_high_pct'] for d in dec],
             [dec_color[d] for d in dec], dec, title)
    axes[0].set_ylabel('Balanced accuracy (%)', fontsize=9)
    axes[2].set_ylabel('Balanced accuracy (%)', fontsize=9)
    for ax in (axes[1], axes[3]):
        ax.set_yticklabels([])
    fig.text(0.01, 0.97, '(a)', fontsize=11)
    fig.text(0.555, 0.97, '(b)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig03_left_right_results.{ext}', dpi=200)
    print('saved', OUT / 'fig03_left_right_results.png')


if __name__ == '__main__':
    main()
