"""Summarise the rest-only run control and compare it with task-period decoding (Tasks C and D).

Inputs
  results/final_presentation/rest_run_control/rest_run_predictions.csv   src/run_rest_run_control.py
  results/run_decoding_control_50/all_predictions.csv                    task-period run pairs

Balanced accuracy is computed per validation participant (S036-S042) and seed,
averaged across the three seeds within participant, and then averaged across
participants. 95% confidence intervals resample the seven participants with
replacement 10,000 times. Task-minus-rest and different-minus-same differences
are computed within participant before resampling (paired).

Outputs (results/final_presentation/rest_run_control/)
  rest_run_summary.csv, rest_run_participant_ba.csv,
  task_rest_paired_differences.csv, same_vs_different_run_type.csv
Figures (figures/final_presentation/)
  fig_M1_rest_run_decoding, fig_M2_task_rest_run_differences (png and pdf)

Run:  python -m src.summarize_rest_run_control
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_BOOT, BOOT_SEED = 10000, 0
MODE_NAMES = {'power_normalized': 'RMS-normalized CNN', 'ordinary': 'Ordinary CNN'}
SAME = ['R03 vs R07', 'R04 vs R08']
DIFFERENT = ['R03 vs R04', 'R03 vs R08', 'R04 vs R07', 'R07 vs R08']
SHOWN = [('R03 vs R07', 'R03 vs. R07\n(both execution runs)'), ('R04 vs R08', 'R04 vs. R08\n(both imagery runs)'),
         ('four runs', 'R03, R07 vs. R04, R08\n(execution vs. imagery runs)')]


def balanced_accuracy(g):
    return 100 * np.mean([(g.loc[g['true_label'] == c, 'predicted_label'] == c).mean() for c in (0, 1)])


def ci(values, idx):
    return np.percentile(np.asarray(values)[idx].mean(axis=1), [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=Path, default=Path('results'))
    p.add_argument('--figures-dir', type=Path, default=Path('figures/final_presentation'))
    args = p.parse_args()
    out = args.results_dir / 'final_presentation' / 'rest_run_control'
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    new = pd.read_csv(out / 'rest_run_predictions.csv')
    old = pd.read_csv(args.results_dir / 'run_decoding_control_50' / 'all_predictions.csv')
    old = old[old['task'].isin(SAME + DIFFERENT)].assign(period='task')
    cols = ['period', 'task', 'mode', 'seed', 'subject', 'true_label', 'predicted_label']
    preds = pd.concat([new[cols], old[cols]], ignore_index=True)

    # Balanced accuracy per participant (seeds averaged) and pooled per seed
    per_seed = (preds.groupby(['period', 'task', 'mode', 'seed', 'subject'])
                .apply(balanced_accuracy, include_groups=False).rename('ba').reset_index())
    per = per_seed.groupby(['period', 'task', 'mode', 'subject'])['ba'].mean().reset_index()
    pooled = (preds.groupby(['period', 'task', 'mode', 'seed']).apply(balanced_accuracy, include_groups=False)
              .rename('ba').reset_index())
    subjects = sorted(per['subject'].unique())
    assert len(subjects) == 7
    wide = per.pivot_table(index='subject', columns=['mode', 'period', 'task'], values='ba').loc[subjects]
    per.rename(columns={'ba': 'balanced_accuracy_pct'}).assign(model=per['mode'].map(MODE_NAMES)).drop(columns='mode') \
        .to_csv(out / 'rest_run_participant_ba.csv', index=False, float_format='%.2f')

    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(subjects), size=(N_BOOT, len(subjects)))

    # ---- Summary: every period/task/model ----------------------------------
    rows = []
    for (mode, period, task) in wide.columns:
        v = wide[(mode, period, task)].to_numpy()
        lo, hi = ci(v, idx)
        s = pooled[(pooled['mode'] == mode) & (pooled['period'] == period) & (pooled['task'] == task)]['ba']
        rows.append({'model': MODE_NAMES[mode], 'period': period, 'task': task, 'pooled_three_seed_mean_pct': s.mean(),
                     'seed_min_pct': s.min(), 'seed_max_pct': s.max(), 'participant_mean_pct': v.mean(),
                     'ci95_low_pct': lo, 'ci95_high_pct': hi, 'participants_above_50': int((v > 50).sum())})
    summary = pd.DataFrame(rows).sort_values(['model', 'task', 'period']).reset_index(drop=True)
    summary.to_csv(out / 'rest_run_summary.csv', index=False, float_format='%.2f')

    # ---- Task D: paired task-minus-rest differences -------------------------
    d_rows = []
    for mode in MODE_NAMES:
        for task, _ in SHOWN:
            d = (wide[(mode, 'task', task)] - wide[(mode, 'rest', task)]).to_numpy()
            lo, hi = ci(d, idx)
            d_rows.append({'model': MODE_NAMES[mode], 'comparison': task,
                           'task_period_pct': wide[(mode, 'task', task)].mean(),
                           'rest_period_pct': wide[(mode, 'rest', task)].mean(), 'task_minus_rest_pp': d.mean(),
                           'ci95_low_pp': lo, 'ci95_high_pp': hi, 'ci_includes_zero': bool(lo <= 0 <= hi),
                           'participants_task_higher': int((d > 0).sum())})
    diffs = pd.DataFrame(d_rows)
    diffs.to_csv(out / 'task_rest_paired_differences.csv', index=False, float_format='%.2f')

    # ---- Task D: same vs different run type, task and rest periods -----------
    s_rows = []
    for mode in MODE_NAMES:
        for period in ('task', 'rest'):
            same = wide[mode][period][SAME].mean(axis=1).to_numpy()
            diff = wide[mode][period][DIFFERENT].mean(axis=1).to_numpy()
            for label, v in [('same run type (2 pairs)', same), ('different run type (4 pairs)', diff),
                             ('different minus same (pp)', diff - same)]:
                lo, hi = ci(v, idx)
                s_rows.append({'model': MODE_NAMES[mode], 'period': period, 'quantity': label, 'mean': v.mean(),
                               'ci95_low': lo, 'ci95_high': hi})
    same_diff = pd.DataFrame(s_rows)
    same_diff.to_csv(out / 'same_vs_different_run_type.csv', index=False, float_format='%.2f')

    # ---- Figure M1: task-period vs rest-period decoding (RMS-normalized CNN) --
    mode = 'power_normalized'
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x, width = np.arange(len(SHOWN)), 0.36
    for k, (period, fill, hatch, label) in enumerate([('task', '#4d4d4d', '', 'Task epochs'),
                                                      ('rest', 'white', '///', 'Rest epochs')]):
        means = np.array([wide[(mode, period, t)].mean() for t, _ in SHOWN])
        cis = np.array([ci(wide[(mode, period, t)].to_numpy(), idx) for t, _ in SHOWN])
        pos = x + (k - 0.5) * width
        ax.bar(pos, means, width, color=fill, edgecolor='black', hatch=hatch, label=label)
        ax.errorbar(pos, means, yerr=[means - cis[:, 0], cis[:, 1] - means], fmt='none', color='black', capsize=4)
        for xi, m, h in zip(pos, means, cis[:, 1]):
            ax.text(xi, h + 1.5, f'{m:.1f}%', ha='center', fontsize=10)
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(x, [label for _, label in SHOWN])
    ax.set_ylim(0, 100)
    ax.set_ylabel('Validation balanced accuracy (%)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper left', ncol=2)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(args.figures_dir / f'fig_M1_rest_run_decoding.{ext}', dpi=300)
    plt.close(fig)

    # ---- Figure M2: paired task-minus-rest differences ------------------------
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    styles = {'power_normalized': dict(marker='o', mfc='black', offset=0.12),
              'ordinary': dict(marker='s', mfc='white', offset=-0.12)}
    for mode, st in styles.items():
        r = diffs[diffs['model'] == MODE_NAMES[mode]].reset_index(drop=True)
        y = np.arange(len(r))[::-1] + st['offset']
        ax.hlines(y, r['ci95_low_pp'], r['ci95_high_pp'], color='black', linewidth=1.6)
        ax.plot(r['task_minus_rest_pp'], y, st['marker'], mfc=st['mfc'], mec='black', markersize=8, label=MODE_NAMES[mode])
        for yi, row in zip(y, r.itertuples()):
            ax.text(max(row.ci95_high_pp, 0) + 0.6, yi, f'{row.task_minus_rest_pp:+.1f} [{row.ci95_low_pp:+.1f}, {row.ci95_high_pp:+.1f}]',
                    va='center', fontsize=9)
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    ax.set_yticks(np.arange(len(SHOWN))[::-1], [label for _, label in SHOWN])
    ax.set_ylim(-0.6, len(SHOWN) - 0.4)
    ax.set_xlim(diffs['ci95_low_pp'].min() - 2, diffs['ci95_high_pp'].max() + 12)
    ax.set_xlabel('Task-period minus rest-period balanced accuracy (percentage points), mean and 95% CI')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(args.figures_dir / f'fig_M2_task_rest_run_differences.{ext}', dpi=300)
    plt.close(fig)

    pd.set_option('display.width', 220)
    print(summary.round(1).to_string(index=False))
    print(diffs.round(1).to_string(index=False))
    print(same_diff.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
