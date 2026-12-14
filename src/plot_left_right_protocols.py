"""Figure M5: left vs. right fist decoding under two evaluation protocols.

Left panel:  within participant (leave-one-run-out over R03, R07, R11).
Right panel: held-out participants (5-fold over S001-S020, runs R03 and R07).
Reads the saved summary tables; no models are retrained.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WITHIN = ROOT / 'results' / 'within_subject_left_right_20'
CROSS = ROOT / 'results' / 'cross_subject_left_right_20'
OUT = ROOT / 'figures' / 'final_presentation'

MODELS = ['CSP + LDA, 64 channels', 'CSP + LDA, 15 central channels', 'Temporal CNN', 'LSTM']
LABELS = ['CSP + LDA\n64 channels', 'CSP + LDA\n15 central', 'Temporal CNN', 'LSTM']
# grayscale fills and hatches, matching the other report figures
STYLES = [('#bdbdbd', ''), ('#4d4d4d', ''), ('white', '///'), ('white', '...')]


def within_summary():
    csp = pd.read_csv(WITHIN / 'csp_configurations_summary.csv')
    csp = csp[csp['cross_validation'] == 'leave-one-run-out'].set_index('model')
    main = pd.read_csv(WITHIN / 'summary.csv')
    main = main[main['protocol'].str.startswith('three runs')].set_index('quantity')
    rows = {
        MODELS[0]: csp.loc['CSP + LDA, 64 channels'],
        MODELS[1]: csp.loc['CSP + LDA, 15 central channels'],
        MODELS[2]: main.loc['Temporal CNN'],
        MODELS[3]: main.loc['LSTM'],
    }
    return pd.DataFrame({m: [r['mean_pct'], r['ci95_low_pct'], r['ci95_high_pct']] for m, r in rows.items()},
                        index=['mean', 'low', 'high']).T


def cross_summary():
    s = pd.read_csv(CROSS / 'summary.csv').set_index('quantity').loc[MODELS]
    # participant means from the unrounded per-participant scores (summary.csv stores
    # two decimals, so e.g. 55.1505 would be stored as 55.15 and drawn as 55.1)
    by_subject = pd.read_csv(CROSS / 'balanced_accuracy_by_subject.csv')
    means = by_subject.groupby('model')['balanced_accuracy_pct'].mean().loc[MODELS]
    return pd.DataFrame({'mean': means, 'low': s['ci95_low_pct'], 'high': s['ci95_high_pct']})


def panel(ax, s, title):
    x = range(len(MODELS))
    for xi, m, (fill, hatch) in zip(x, s['mean'], STYLES):
        ax.bar(xi, m, color=fill, hatch=hatch, edgecolor='black', width=0.6)
    ax.errorbar(x, s['mean'], yerr=[s['mean'] - s['low'], s['high'] - s['mean']],
                fmt='none', color='black', capsize=4)
    for xi, (m, hi) in enumerate(zip(s['mean'], s['high'])):
        ax.text(xi, hi + 1.5, f'{m:.1f}%', ha='center', fontsize=10)
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(LABELS, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=13)
    ax.spines[['top', 'right']].set_visible(False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w, c = within_summary(), cross_summary()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    panel(axes[0], w, 'Same participant, new run')
    panel(axes[1], c, 'New participant (held out)')
    axes[0].set_ylabel('Balanced accuracy (%)', fontsize=12)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig_M5_left_right_protocols.{ext}', dpi=200)
    print(pd.concat({'within': w, 'held-out': c}).round(1).to_string())


if __name__ == '__main__':
    main()
