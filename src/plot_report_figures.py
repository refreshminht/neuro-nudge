"""Report figures drawn at the size they appear in the paper.

NeurIPS text is 10 pt and the text block is 5.5 in wide, so each figure is
drawn at its printed width with 7.5-8.5 pt text (at least 3/4 of the body
text size, as the course writing guide asks). Include each one in LaTeX at
the width given in WIDTH below.

Figures: fig03_left_right_results, fig04_transfer_results,
fig05_representation_results, fig08_1_robustness_controls,
fig09_run_decoding, fig10_rest_decoding  ->  figures/report/

Run:  python -m src.plot_report_figures
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.plot_left_right_protocols import cross_summary, within_summary

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = ROOT / 'figures' / 'report'
TEXTWIDTH = 5.5  # inches, NeurIPS text block

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'hatch.linewidth': 0.6, 'axes.linewidth': 0.7})
VAL = 7.5  # value labels on bars

DARK, LIGHT = ('#4d4d4d', ''), ('#bdbdbd', '')
DIAG, DOTS, BACK = ('white', '////'), ('white', '....'), ('white', '\\\\\\\\')


def bar(ax, x, m, lo, hi, style, w=0.6, label=None, txt=True, fmt='{:.1f}', rot=False):
    fill, hatch = style
    ax.bar(x, m, w, color=fill, hatch=hatch, edgecolor='black', linewidth=0.6, label=label)
    if lo is not None:
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='none', color='black', capsize=2, lw=0.7)
    if txt:
        ax.text(x, (hi if hi is not None else m) + 1.5, fmt.format(m), ha='center', va='bottom', fontsize=VAL,
                rotation=90 if rot else 0)


def frame(ax, ylim=(0, 80), chance=True):
    if chance:
        ax.axhline(50, color='black', ls='--', lw=0.7)
    ax.set_ylim(*ylim)
    ax.spines[['top', 'right']].set_visible(False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300)
    plt.close(fig)
    print('saved', name)


# ---- Figure 3: left/right decoding ------------------------------------------
def fig03():
    w, c = within_summary(), cross_summary()
    models = ['CSP + LDA, 64 channels', 'CSP + LDA, 15 central channels', 'Temporal CNN', 'LSTM']
    mstyle = [LIGHT, DARK, DIAG, DOTS]
    mlabel = ['CSP + LDA (64 ch.)', 'CSP + LDA (15 ch.)', 'TemporalCNN', 'LSTM']
    mdir = RES / 'final_presentation' / 'left_right_matched'
    s = pd.read_csv(mdir / 'summary.csv')
    s = s[s['kind'] == 'accuracy'].set_index(['channels', 'quantity'])
    means = pd.read_csv(mdir / 'balanced_accuracy_by_subject.csv').groupby(['channels', 'decoder'])['balanced_accuracy_pct'].mean()
    dec = ['CSP + LDA', 'Temporal CNN', 'LSTM']
    dstyle = [DARK, DIAG, DOTS]

    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.35), sharey=True,
                             gridspec_kw={'width_ratios': [4, 4, 3, 3]})
    for ax, t, title in ((axes[0], w, 'Same participant,\nnew run'), (axes[1], c, 'New participant\n(held out)')):
        for i, (m, st) in enumerate(zip(models, mstyle)):
            r = t.loc[m]
            bar(ax, i, r['mean'], r['low'], r['high'], st, w=0.7)
        ax.set_title(title)
    for ax, key, title in ((axes[2], '64 channels', 'Matched:\n64 channels'),
                           (axes[3], '15 central channels', 'Matched:\n15 channels')):
        for i, (d, st) in enumerate(zip(dec, dstyle)):
            bar(ax, i, means.loc[(key, d)], s.loc[(key, d), 'ci95_low_pct'], s.loc[(key, d), 'ci95_high_pct'], st, w=0.7)
        ax.set_title(title)
    for ax in axes:
        frame(ax)
        ax.set_xticks([])
    axes[0].set_ylabel('Balanced accuracy (%)')
    fig.text(0.005, 0.97, '(A)', fontsize=9, va='top')
    fig.text(0.56, 0.97, '(B)', fontsize=9, va='top')
    fig.legend([Patch(facecolor=f, hatch=h, edgecolor='black', lw=0.6) for f, h in mstyle], mlabel,
               loc='lower center', ncol=4, frameon=False, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
    save(fig, 'fig03_left_right_results')


# ---- Figure 4: zero-shot transfer -------------------------------------------
def fig04():
    t = pd.read_csv(RES / 'model_comparison_20' / 'left_right_confidence_intervals.csv').set_index('result')
    a = [('Temporal CNN, validation R07', 'TemporalCNN', DIAG), ('LSTM, validation R07', 'LSTM', DARK),
         ('CSP + LDA, validation R07', 'CSP + LDA', LIGHT)]
    b = [('LSTM, held-out execution R11', 'Execution\n(R11)', DARK),
         ('LSTM, held-out imagery R04/R08/R12', 'Imagery\n(R04, R08, R12)', DOTS)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.4, 2.2), sharey=True, gridspec_kw={'width_ratios': [3, 2]})
    for ax, rows, title in ((ax1, a, '(A) Execution validation\n(R07)'), (ax2, b, '(B) Selected LSTM,\nheld-out runs')):
        for i, (k, _, st) in enumerate(rows):
            r = t.loc[k]
            bar(ax, i, r['balanced_accuracy_pct'], r['ci95_low_pct'], r['ci95_high_pct'], st)
        ax.set_xticks(range(len(rows)), [l for _, l, _ in rows])
        ax.set_title(title)
        frame(ax)
    ax1.set_ylabel('Balanced accuracy (%)')
    fig.tight_layout()
    save(fig, 'fig04_transfer_results')


# ---- Figure 5: EEG representations ------------------------------------------
def fig05():
    reps = [('Ordinary\nCNN', 53.81, DIAG), ('RMS-norm.\nCNN', 59.05, DARK), ('Absolute\nmu/beta', 55.87, LIGHT),
            ('Mu/beta\nratio', 52.06, DOTS), ('Relative\nspectral shape', 48.25, BACK)]
    fig, ax = plt.subplots(figsize=(4.4, 2.1))
    for i, (_, v, st) in enumerate(reps):
        bar(ax, i, v, None, None, st, w=0.62, fmt='{:.2f}')
    ax.set_xticks(range(len(reps)), [r[0] for r in reps])
    ax.set_ylabel('Validation balanced\naccuracy (%)')
    frame(ax)
    fig.tight_layout()
    save(fig, 'fig05_representation_results')


# ---- Figure 8: paired differences, seeds, excluded runs ---------------------
def fig08():
    p = pd.read_csv(RES / 'final_presentation' / 'statistics' / 'paired_bootstrap_ci.csv')
    p = p[p['type'] == 'paired difference (pp)']
    comps = [('RMS-normalized CNN minus Ordinary CNN', 'RMS CNN $-$ ordinary CNN'),
             ('RMS-normalized CNN minus Absolute mu/beta spectral', 'RMS CNN $-$ abs. mu/beta'),
             ('Ordinary CNN minus Absolute mu/beta spectral', 'Ordinary CNN $-$ abs. mu/beta')]
    d = pd.read_csv(RES / 'final_presentation' / 'statistics' / 'participant_model_ba.csv')

    fig = plt.figure(figsize=(TEXTWIDTH, 4.1))
    top = fig.add_gridspec(1, 1, left=0.34, right=0.97, top=0.9, bottom=0.65)
    low = fig.add_gridspec(1, 2, left=0.11, right=0.98, top=0.49, bottom=0.2, wspace=0.12)
    ax = fig.add_subplot(top[0, 0])
    for j, (seeds, mk, mfc, off) in enumerate((('seed 42', 'o', 'black', 0.15), ('three-seed mean', 's', 'white', -0.15))):
        for i, (q, _) in enumerate(comps):
            r = p[(p['cnn_seeds'] == seeds) & (p['quantity'] == q)].iloc[0]
            y = len(comps) - 1 - i + off
            ax.plot([r['ci95_low'], r['ci95_high']], [y, y], color='black', lw=1)
            ax.plot(r['participant_mean'], y, mk, mfc=mfc, mec='black', ms=5,
                    label=('CNN seed 42' if seeds == 'seed 42' else 'CNN three-seed mean') if i == 0 else None)
            ax.text(r['ci95_high'] + 0.4, y, f"{r['participant_mean']:+.1f} [{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}]",
                    va='center', fontsize=VAL)
    ax.axvline(0, color='black', ls='--', lw=0.7)
    ax.set_yticks(range(len(comps))[::-1], [l for _, l in comps])
    ax.set_xlim(-9, 20)
    ax.set_xlabel('Paired difference in balanced accuracy (pp), mean and 95% CI')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(0.01, 0.97, '(A)', fontsize=9, va='top')

    b1 = fig.add_subplot(low[0, 0])
    seeds, w = [42, 123, 2026], 0.38
    for k, (m, st, lab) in enumerate((('Ordinary CNN', DIAG, 'Ordinary CNN'), ('RMS-normalized CNN', DARK, 'RMS-norm. CNN'))):
        for i, s in enumerate(seeds):
            v = d[(d.model == m) & (d.seed == s)].balanced_accuracy_pct.mean()
            bar(b1, i + (k - 0.5) * w, v, None, None, st, w=w, label=lab if i == 0 else None, rot=True)
    b1.set_xticks(range(3), [str(s) for s in seeds])
    b1.set_xlabel('Training seed')
    b1.set_ylabel('Balanced accuracy (%)')
    b1.set_title('Training-seed robustness')
    frame(b1)
    b1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, handlelength=1.4)
    fig.text(0.01, 0.55, '(B)', fontsize=9, va='top')

    b2 = fig.add_subplot(low[0, 1], sharey=b1)
    names = ['Ordinary\nCNN', 'RMS-norm.\nCNN', 'Absolute\nmu/beta']
    dev, exc = [54.52, 59.05, 50.95], [51.43, 50.48, 54.76]
    for k, (vals, st, lab) in enumerate(((dev, DARK, 'Development validation'), (exc, DIAG, 'Excluded runs + participants'))):
        for i, v in enumerate(vals):
            bar(b2, i + (k - 0.5) * w, v, None, None, st, w=w, label=lab if i == 0 else None, rot=True)
    b2.set_xticks(range(3), names)
    b2.set_title('Excluded-run evaluation')
    frame(b2)
    b2.tick_params(labelleft=False)
    b2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=1, frameon=False, handlelength=1.4)
    save(fig, 'fig08_1_robustness_controls')


# ---- Figure 9: run decoding -------------------------------------------------
def fig09():
    t = pd.read_csv(RES / 'run_decoding_control_50' / 'run_pair_results.csv')
    same = t[t['kind'].str.startswith('same')].sort_values(['kind', 'task'])['task'].unique().tolist()
    diff = sorted(t.loc[t['kind'] == 'different condition', 'task'].unique())
    order = ['all runs'] + same + diff
    style = {'all': dict(marker='s', mfc='black', color='black'),
             'same': dict(marker='o', mfc='#4d4d4d', color='#4d4d4d'),
             'different': dict(marker='o', mfc='white', color='#9e9e9e')}
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.5), sharey=True)
    for ax, (mode, title) in zip(axes, (('ordinary', 'Ordinary CNN'), ('power_normalized', 'RMS-normalized CNN'))):
        r = t[t['mode'] == mode].set_index('task').loc[order]
        y = np.arange(len(order))[::-1]
        for yi, (task, row) in zip(y, r.iterrows()):
            g = 'all' if task == 'all runs' else 'same' if row['kind'].startswith('same') else 'different'
            st = style[g]
            ax.plot([row['ci95_low_pct'], row['ci95_high_pct']], [yi, yi], color=st['color'], lw=1.2)
            ax.plot(row['participant_mean_pct'], yi, st['marker'], mfc=st['mfc'], mec='black', ms=4.5)
        ax.axvline(50, color='black', ls='--', lw=0.7)
        ax.set_xlim(35, 75)
        ax.set_title(title)
        ax.set_xlabel('Balanced accuracy (%)')
        ax.spines[['top', 'right']].set_visible(False)
    labels = []
    for task in order:
        k = t.loc[t['task'] == task, 'kind'].iloc[0]
        labels.append('All six runs' if task == 'all runs' else
                      f"{task} ({'exec' if 'execution' in k else 'imag'})" if k.startswith('same') else task)
    axes[0].set_yticks(np.arange(len(order))[::-1], labels)
    handles = [plt.Line2D([], [], color=style[g]['color'], marker=style[g]['marker'], mfc=style[g]['mfc'],
                          mec='black', ms=4.5, label=l)
               for g, l in (('all', 'Execution vs. imagery, all runs'), ('same', 'Same condition (control)'),
                            ('different', 'Different condition'))]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, 'fig09_run_decoding')


# ---- Figure 10: task vs rest ------------------------------------------------
def fig10():
    base = RES / 'final_presentation' / 'rest_run_control'
    s = pd.read_csv(base / 'rest_run_summary.csv')
    s = s[s['model'] == 'RMS-normalized CNN'].set_index(['period', 'task'])
    dfs = pd.read_csv(base / 'task_rest_paired_differences.csv')
    tasks = [('R03 vs R07', 'R03 vs.\nR07'), ('R04 vs R08', 'R04 vs.\nR08'),
             ('four runs', 'R03, R07 vs.\nR04, R08')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.6), gridspec_kw={'width_ratios': [1.2, 1]})
    w = 0.38
    for k, (period, st, lab) in enumerate((('task', DARK, 'Task epochs'), ('rest', DIAG, 'Rest epochs'))):
        for i, (tk, _) in enumerate(tasks):
            r = s.loc[(period, tk)]
            bar(a, i + (k - 0.5) * w, r['participant_mean_pct'], r['ci95_low_pct'], r['ci95_high_pct'], st, w=w,
                label=lab if i == 0 else None, rot=True)
    a.set_xticks(range(3), [l for _, l in tasks])
    a.set_ylabel('Balanced accuracy (%)')
    frame(a, ylim=(0, 90))
    a.set_yticks(range(0, 81, 20))
    a.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=1.4)
    a.set_title('(A)', loc='left', x=-0.2, pad=14)

    for model, mk, mfc, off in (('RMS-normalized CNN', 'o', 'black', 0.13), ('Ordinary CNN', 's', 'white', -0.13)):
        r = dfs[dfs['model'] == model].set_index('comparison')
        for i, (tk, _) in enumerate(tasks):
            y = len(tasks) - 1 - i + off
            row = r.loc[tk]
            b.plot([row['ci95_low_pp'], row['ci95_high_pp']], [y, y], color='black', lw=1)
            b.plot(row['task_minus_rest_pp'], y, mk, mfc=mfc, mec='black', ms=4.5,
                   label=('RMS-norm. CNN' if model.startswith('RMS') else 'Ordinary CNN') if i == 0 else None)
    b.axvline(0, color='black', ls='--', lw=0.7)
    b.set_yticks(range(3)[::-1], ['R03 vs. R07', 'R04 vs. R08', 'R03, R07 vs.\nR04, R08'])
    b.set_xlabel('Task $-$ rest (pp), mean, 95% CI')
    b.spines[['top', 'right']].set_visible(False)
    b.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0)
    b.set_xlim(-14, 16)
    b.set_title('(B)', loc='left', x=-0.45, pad=14)
    fig.tight_layout(w_pad=1.2)
    save(fig, 'fig10_rest_decoding')


if __name__ == '__main__':
    for f in (fig03, fig04, fig05, fig08, fig09, fig10):
        f()
