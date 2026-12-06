"""Paired confidence intervals for the main execution-vs-imagery classifiers (Task G).

Compares, on validation participants S036-S042:
  ordinary CNN, RMS-normalized CNN, absolute mu/beta spectral classifier.

For each participant, balanced accuracy = (execution recall + imagery recall) / 2.
Differences between classifiers are computed within participant, then the seven
participants are resampled with replacement 10,000 times; the 2.5th and 97.5th
percentiles of the resampled mean difference give the 95% confidence interval.
The primary analysis uses seed 42 for the CNNs (the reported 53.81% and 59.05%).
A second set averages the three CNN seeds within participant.

Inputs
  results/run_decoding_control_50/all_predictions.csv          CNN predictions (task 'all runs')
  results/final_presentation/statistics/absolute_spectral_predictions.csv

Run:  python -m src.paired_model_comparison
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_BOOT, BOOT_SEED = 10000, 0
MODELS = {'ordinary': 'Ordinary CNN', 'power_normalized': 'RMS-normalized CNN', 'spectral': 'Absolute mu/beta spectral'}
COMPARISONS = [('power_normalized', 'ordinary'), ('power_normalized', 'spectral'), ('ordinary', 'spectral')]


def recalls(g):
    ex = (g.loc[g['true_label'] == 0, 'predicted_label'] == 0).mean()
    im = (g.loc[g['true_label'] == 1, 'predicted_label'] == 1).mean()
    return pd.Series({'execution_recall_pct': 100 * ex, 'imagery_recall_pct': 100 * im,
                      'balanced_accuracy_pct': 50 * (ex + im), 'n_trials': len(g)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=Path, default=Path('results'))
    p.add_argument('--figures-dir', type=Path, default=Path('figures/final_presentation'))
    args = p.parse_args()
    out = args.results_dir / 'final_presentation' / 'statistics'
    out.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    cnn = pd.read_csv(args.results_dir / 'run_decoding_control_50' / 'all_predictions.csv')
    cnn = cnn[cnn['task'] == 'all runs'][['mode', 'seed', 'subject', 'run', 'true_label', 'predicted_label']]
    spec = pd.read_csv(out / 'absolute_spectral_predictions.csv')

    # Same trials, same order, same labels for every classifier
    ref = spec[['subject', 'run', 'true_label']].reset_index(drop=True)
    for (mode, seed), g in cnn.groupby(['mode', 'seed']):
        assert g[['subject', 'run', 'true_label']].reset_index(drop=True).equals(ref), (mode, seed)
    assert len(ref) == 630 and ref['subject'].nunique() == 7

    spec = spec.assign(mode='spectral', seed=0)
    preds = pd.concat([cnn, spec], ignore_index=True)

    # Participant-level metrics for every classifier and seed
    per = preds.groupby(['mode', 'seed', 'subject']).apply(recalls, include_groups=False).reset_index()
    pooled = preds.groupby(['mode', 'seed']).apply(recalls, include_groups=False).reset_index()

    def table(seed_set):
        """Participant x classifier balanced accuracy for 'seed 42' or 'three-seed mean'."""
        d = per if seed_set == 'three-seed mean' else per[(per['seed'] == 42) | (per['mode'] == 'spectral')]
        return d.groupby(['subject', 'mode'])['balanced_accuracy_pct'].mean().unstack()[list(MODELS)]

    ba_rows, diff_rows, ci_rows = [], [], []
    rng = np.random.default_rng(BOOT_SEED)
    for seed_set in ['seed 42', 'three-seed mean']:
        wide = table(seed_set)
        idx = rng.integers(0, len(wide), size=(N_BOOT, len(wide)))
        for mode, label in MODELS.items():
            v = wide[mode].to_numpy()
            lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
            pool = pooled[pooled['mode'] == mode]
            pool = pool if seed_set == 'three-seed mean' else pool[(pool['seed'] == 42) | (pool['mode'] == 'spectral')]
            ci_rows.append({'cnn_seeds': seed_set, 'quantity': label, 'type': 'balanced accuracy (%)',
                            'pooled': pool['balanced_accuracy_pct'].mean(), 'participant_mean': v.mean(),
                            'ci95_low': lo, 'ci95_high': hi, 'ci_includes_reference': bool(lo <= 50 <= hi),
                            'reference': 50})
            for subject, value in wide[mode].items():
                ba_rows.append({'cnn_seeds': seed_set, 'subject': subject, 'model': label, 'balanced_accuracy_pct': value})
        for a, b in COMPARISONS:
            d = (wide[a] - wide[b]).to_numpy()
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            name = f'{MODELS[a]} minus {MODELS[b]}'
            pa, pb = [x for x in ci_rows if x['cnn_seeds'] == seed_set and x['quantity'] in (MODELS[a], MODELS[b])][:2]
            pooled_diff = ({r['quantity']: r['pooled'] for r in ci_rows if r['cnn_seeds'] == seed_set}[MODELS[a]]
                           - {r['quantity']: r['pooled'] for r in ci_rows if r['cnn_seeds'] == seed_set}[MODELS[b]])
            ci_rows.append({'cnn_seeds': seed_set, 'quantity': name, 'type': 'paired difference (pp)',
                            'pooled': pooled_diff, 'participant_mean': d.mean(), 'ci95_low': lo, 'ci95_high': hi,
                            'ci_includes_reference': bool(lo <= 0 <= hi), 'reference': 0})
            for subject, value in zip(wide.index, d):
                diff_rows.append({'cnn_seeds': seed_set, 'subject': subject, 'comparison': name, 'difference_pp': value})
            diff_rows.append({'cnn_seeds': seed_set, 'subject': 'participants with positive difference',
                              'comparison': name, 'difference_pp': int((d > 0).sum())})

    per_out = per.merge(pd.Series(MODELS, name='model'), left_on='mode', right_index=True).drop(columns='mode')
    per_out.to_csv(out / 'participant_model_ba.csv', index=False, float_format='%.2f')
    pd.DataFrame(diff_rows).to_csv(out / 'paired_model_differences.csv', index=False, float_format='%.2f')
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(out / 'paired_bootstrap_ci.csv', index=False, float_format='%.2f')
    (out / 'bootstrap_configuration.json').write_text(json.dumps({
        'validation_participants': sorted(ref['subject'].unique()), 'n_validation_trials': int(len(ref)),
        'statistical_unit': 'participant', 'bootstrap_resamples': N_BOOT, 'bootstrap_seed': BOOT_SEED,
        'interval': '2.5th and 97.5th percentiles of the resampled mean',
        'paired': 'differences computed within participant; the same resampled participants are used for both classifiers',
        'participant_metric': 'balanced accuracy = (execution recall + imagery recall) / 2',
        'cnn_seeds': {'primary': [42], 'secondary': [42, 123, 2026]},
        'spectral_baseline': 'log10 mu/beta band power, 15 channels, logistic regression (src/spectral_baseline_predictions.py)',
        'reserved_unused': 'S043-S050'}, indent=2))

    # ---- Figure M3 --------------------------------------------------------
    d = ci[ci['type'] == 'paired difference (pp)']
    labels = [f'{MODELS[a]}\n− {MODELS[b]}' for a, b in COMPARISONS]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    styles = {'seed 42': dict(marker='o', mfc='black', offset=0.12, label='CNN seed 42'),
              'three-seed mean': dict(marker='s', mfc='white', offset=-0.12, label='CNN three-seed mean')}
    for seed_set, st in styles.items():
        r = d[d['cnn_seeds'] == seed_set].reset_index(drop=True)
        y = np.arange(len(r))[::-1] + st['offset']
        ax.hlines(y, r['ci95_low'], r['ci95_high'], color='black', linewidth=1.6)
        ax.plot(r['participant_mean'], y, st['marker'], mfc=st['mfc'], mec='black', markersize=8, label=st['label'])
        for yi, row in zip(y, r.itertuples()):
            ax.text(max(row.ci95_high, 0) + 0.5, yi, f'{row.participant_mean:+.1f} [{row.ci95_low:+.1f}, {row.ci95_high:+.1f}]',
                    va='center', fontsize=9)
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    ax.set_yticks(np.arange(len(labels))[::-1], labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    lo, hi = d['ci95_low'].min(), d['ci95_high'].max()
    ax.set_xlim(lo - 2, hi + 11)
    ax.set_xlabel('Difference in balanced accuracy (percentage points), participant mean and 95% CI')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(args.figures_dir / f'fig_M3_paired_model_differences.{ext}', dpi=300)
    plt.close(fig)

    pd.set_option('display.width', 220)
    print(ci.round(2).to_string(index=False))
    print(pd.DataFrame(ba_rows).pivot_table(index='subject', columns=['cnn_seeds', 'model'], values='balanced_accuracy_pct').round(1).to_string())


if __name__ == '__main__':
    main()
