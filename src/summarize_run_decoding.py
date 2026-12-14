"""Summarise the run-decoding control: tables, confidence intervals and figure.

Reads results/run_decoding_control_50/all_predictions.csv from
src/run_decoding_control.py.

Balanced accuracy is computed per validation participant and seed, then
averaged. 95% confidence intervals come from resampling the seven validation
participants (10,000 bootstrap samples), because trials from one participant
are not independent.

Run:  python -m src.summarize_run_decoding
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODE_NAMES = {'ordinary': 'Ordinary CNN', 'power_normalized': 'RMS-normalized CNN'}
# grayscale, matching the other report figures: black = all six runs, dark gray = same-condition
# control, light gray with white markers = different condition
COLORS = {'same': '#4d4d4d', 'different': '#9e9e9e', 'all': 'black'}
MARKERS = {'same': dict(marker='o', mfc='#4d4d4d'), 'different': dict(marker='o', mfc='white'),
           'all': dict(marker='s', mfc='black')}


def balanced_accuracy(g):
    return np.mean([(g.loc[g['true_label'] == c, 'predicted_label'] == c).mean() for c in (0, 1)])


def bootstrap_ci(per_subject, rng, n=10000):
    """per_subject: array (participants,) or (participants, k). Returns 2.5/97.5 percentiles of the mean."""
    per_subject = np.asarray(per_subject)
    idx = rng.integers(0, len(per_subject), size=(n, len(per_subject)))
    means = per_subject[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=Path, default=Path('results/run_decoding_control_50'))
    args = p.parse_args()
    rng = np.random.default_rng(0)
    preds = pd.read_csv(args.results_dir / 'all_predictions.csv')
    preds['group'] = np.where(preds['task'] == 'all runs', 'all',
                              np.where(preds['kind'].str.startswith('same'), 'same', 'different'))

    # Balanced accuracy per task, mode, seed and participant
    ps = (preds.groupby(['task', 'kind', 'group', 'mode', 'seed', 'subject'])
          .apply(balanced_accuracy, include_groups=False).rename('ba').reset_index())
    # Pooled balanced accuracy per task, mode and seed (all validation trials together)
    pooled = (preds.groupby(['task', 'kind', 'group', 'mode', 'seed'])
              .apply(balanced_accuracy, include_groups=False).rename('ba').reset_index())

    # ---- Table 1: one row per task and mode -------------------------------
    rows = []
    for (task, kind, group, mode), g in ps.groupby(['task', 'kind', 'group', 'mode'], sort=False):
        subj = g.groupby('subject')['ba'].mean()            # average seeds within participant
        lo, hi = bootstrap_ci(subj.to_numpy(), rng)
        seeds = pooled[(pooled['task'] == task) & (pooled['mode'] == mode)]['ba']
        n_val = int(((preds['task'] == task) & (preds['mode'] == mode) & (preds['seed'] == preds['seed'].iloc[0])).sum())
        rows.append({'task': task, 'kind': kind, 'mode': mode, 'n_validation_trials': n_val,
                     'pooled_balanced_accuracy_pct': 100 * seeds.mean(),
                     'seed_min_pct': 100 * seeds.min(), 'seed_max_pct': 100 * seeds.max(),
                     'participant_mean_pct': 100 * subj.mean(),
                     'ci95_low_pct': 100 * lo, 'ci95_high_pct': 100 * hi,
                     'participants_above_50': int((subj > 0.5).sum())})
    table = pd.DataFrame(rows)
    table.to_csv(args.results_dir / 'run_pair_results.csv', index=False, float_format='%.2f')

    # ---- Table 2: same-condition vs different-condition pairs --------------
    summary, stats = [], {}
    for mode in MODE_NAMES:
        m = ps[ps['mode'] == mode]
        wide = m.groupby(['subject', 'group'])['ba'].mean().unstack()   # participants x group
        for group, label in [('same', 'Same condition, different run (6 pairs)'),
                             ('different', 'Different condition (9 pairs)'),
                             ('all', 'Condition, all six runs')]:
            lo, hi = bootstrap_ci(wide[group].to_numpy(), rng)
            summary.append({'mode': mode, 'comparison': label, 'mean_pct': 100 * wide[group].mean(),
                            'ci95_low_pct': 100 * lo, 'ci95_high_pct': 100 * hi})
        diff = (wide['different'] - wide['same']).to_numpy()
        lo, hi = bootstrap_ci(diff, rng)
        summary.append({'mode': mode, 'comparison': 'Different minus same (points)', 'mean_pct': 100 * diff.mean(),
                        'ci95_low_pct': 100 * lo, 'ci95_high_pct': 100 * hi})
        stats[mode] = {'participants_different_higher': int((diff > 0).sum()), 'n_participants': len(diff)}
        # Artem's two pairs specifically
        for task in ['R03 vs R07', 'R04 vs R08']:
            r = table[(table['task'] == task) & (table['mode'] == mode)].iloc[0]
            stats[mode][task] = [round(r['participant_mean_pct'], 2), round(r['ci95_low_pct'], 2),
                                 round(r['ci95_high_pct'], 2)]
    summary = pd.DataFrame(summary)
    summary.to_csv(args.results_dir / 'same_vs_different_summary.csv', index=False, float_format='%.2f')
    (args.results_dir / 'summary_stats.json').write_text(json.dumps(stats, indent=2))

    # ---- Figure -------------------------------------------------------------
    order = (['all runs'] + sorted(table.loc[table['kind'].str.startswith('same'), 'task'].unique(),
                                   key=lambda t: (table.loc[table['task'] == t, 'kind'].iloc[0], t))
             + sorted(table.loc[table['kind'] == 'different condition', 'task'].unique()))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6), sharey=True)
    for ax, (mode, title) in zip(axes, MODE_NAMES.items()):
        t = table[table['mode'] == mode].set_index('task').loc[order]
        y = np.arange(len(order))[::-1]
        groups = ['all' if k.startswith('condition') else 'same' if k.startswith('same') else 'different'
                  for k in t['kind']]
        for yi, (_, r), g in zip(y, t.iterrows(), groups):
            ax.plot([r['ci95_low_pct'], r['ci95_high_pct']], [yi, yi], color=COLORS[g], linewidth=2)
            ax.plot(r['participant_mean_pct'], yi, linestyle='none', color='black', markersize=7, **MARKERS[g])
        ax.axvline(50, color='black', linestyle='--', linewidth=1)
        ax.set_yticks(y, [f'{task}  ({"exec" if "execution" in k else "imag"})' if k.startswith('same') else task
                          for task, k in zip(order, t['kind'])])
        ax.set_xlim(30, 80)
        ax.set_xlabel('Validation balanced accuracy (%), mean and 95% CI')
        ax.set_title(title, fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    handles = [plt.Line2D([], [], color=COLORS[g], mec='black', label=l, **MARKERS[g]) for g, l in
               [('all', 'Execution vs. imagery, all six runs'),
                ('same', 'Same condition, different run (control)'),
                ('different', 'Different condition (one run each)')]]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(args.results_dir / 'run_decoding_control.png', dpi=200)
    fig.savefig(Path('figures/final_presentation/fig09_run_decoding.png'), dpi=200)
    plt.close(fig)

    pd.set_option('display.width', 220)
    print(table.round(1).to_string(index=False))
    print(summary.round(1).to_string(index=False))
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
