"""Within-participant left- vs right-fist decoding: CSP + LDA vs CNN (and LSTM).

Every model is trained and tested inside one participant, using that
participant's execution runs only, with leave-one-run-out cross-validation
(train on the other runs, test on the held-out run). This answers whether the
pipeline works when the model does not have to generalise across people.

Two protocols are reported:
  three runs  R03, R07, R11  (30 training trials per fold; R11 is otherwise reserved)
  two runs    R03, R07       (15 training trials per fold; R11 untouched)

Models
  CSP + LDA  same settings as src/run_csp_lda_validation.py (4 components, reg 0.1, shrinkage LDA)
  CNN        model/temporal_cnn.py
  LSTM       src/lstm_model.py
The networks use Adam (lr 0.001), batch size 16, seed 42 and a fixed 30 epochs
(no early stopping, so the test fold is never used for model selection).
Channels are z-scored with training-fold statistics only.

Run:  python -m src.within_subject_left_right --data-dir outputs_3s_20
"""
import argparse
import json
import random
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from mne.decoding import CSP
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from model.temporal_cnn import TemporalCNN
from src.lstm_model import EEGLSTM

SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE = 42, 30, 16, 0.001
PROTOCOLS = {'three runs (R03, R07, R11)': [3, 7, 11], 'two runs (R03, R07)': [3, 7]}
MODELS = ['CSP + LDA', 'Temporal CNN', 'LSTM']
COLORS = {'Temporal CNN': '#0072B2', 'LSTM': '#E69F00', 'CSP + LDA': '#009E73'}


def fit_predict_csp(Xtr, ytr, Xte):
    model = Pipeline([('csp', CSP(n_components=4, reg=0.1, log=True, norm_trace=False, cov_est='concat')),
                      ('lda', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))])
    return model.fit(Xtr, ytr).predict(Xte)


def fit_predict_network(kind, Xtr, ytr, Xte):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    mean = Xtr.mean(axis=(0, 2), keepdims=True)
    std = Xtr.std(axis=(0, 2), keepdims=True)
    a = torch.tensor((Xtr - mean) / std, dtype=torch.float32)
    b = torch.tensor((Xte - mean) / std, dtype=torch.float32)
    if kind == 'LSTM':                       # (N, 64, 480) -> (N, 480, 64)
        a, b, model = a.transpose(1, 2), b.transpose(1, 2), EEGLSTM()
    else:
        model = TemporalCNN()
    y = torch.tensor(ytr, dtype=torch.long)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        for i in range(0, len(y), BATCH_SIZE):
            batch = order[i:i + BATCH_SIZE]
            if len(batch) < 2:               # BatchNorm needs at least two trials
                continue
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(a[batch]), y[batch]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return model(b).argmax(1).numpy()


def balanced_accuracy(g):
    return np.mean([(g.loc[g['true_label'] == c, 'predicted_label'] == c).mean() for c in (0, 1)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('outputs_3s_20'))
    p.add_argument('--out-dir', type=Path, default=Path('results/within_subject_left_right_20'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level('ERROR')
    warnings.filterwarnings('ignore')
    torch.set_num_threads(4)
    subjects = [f'S{int(s):03d}' for s in json.loads((args.data_dir / 'config.json').read_text())['subjects']]

    rows = []
    for subject in subjects:
        with np.load(args.data_dir / f'{subject}_epochs.npz', allow_pickle=False) as z:
            X, y = z['X'].astype(np.float64) * 1e6, z['y'].astype(int)   # volts -> microvolts
        meta = pd.read_csv(args.data_dir / f'{subject}_metadata.csv')
        meta = meta[meta['retained'].astype(bool)].reset_index(drop=True)
        assert len(meta) == len(X) and np.array_equal(meta['label'].to_numpy(), y)
        run = meta['run'].to_numpy()
        for protocol, runs in PROTOCOLS.items():
            for test_run in runs:
                tr = np.flatnonzero(np.isin(run, [r for r in runs if r != test_run]))
                te = np.flatnonzero(run == test_run)
                assert (meta.loc[np.r_[tr, te], 'condition'] == 'execution').all()
                for model in MODELS:
                    pred = (fit_predict_csp(X[tr], y[tr], X[te]) if model == 'CSP + LDA'
                            else fit_predict_network(model, X[tr], y[tr], X[te]))
                    for t, q in zip(y[te], pred):
                        rows.append({'protocol': protocol, 'subject': subject, 'test_run': test_run,
                                     'model': model, 'true_label': int(t), 'predicted_label': int(q)})
        print(subject, 'done', flush=True)
    preds = pd.DataFrame(rows)
    preds.to_csv(args.out_dir / 'predictions.csv', index=False)

    # ---- Participant-level balanced accuracy and group summary --------------
    by_subject = (preds.groupby(['protocol', 'model', 'subject']).apply(balanced_accuracy, include_groups=False)
                  .mul(100).rename('balanced_accuracy_pct').reset_index())
    by_subject.to_csv(args.out_dir / 'balanced_accuracy_by_subject.csv', index=False, float_format='%.2f')

    rng, summary = np.random.default_rng(0), []
    for protocol in PROTOCOLS:
        wide = by_subject[by_subject['protocol'] == protocol].pivot(index='subject', columns='model',
                                                                    values='balanced_accuracy_pct')[MODELS]
        idx = rng.integers(0, len(wide), size=(10000, len(wide)))
        for model in MODELS:
            v = wide[model].to_numpy()
            lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
            summary.append({'protocol': protocol, 'quantity': model, 'mean_pct': v.mean(), 'sd_pct': v.std(ddof=1),
                            'ci95_low_pct': lo, 'ci95_high_pct': hi, 'participants_above_50': int((v > 50).sum()),
                            'participants_at_or_above_65': int((v >= 65).sum()),
                            'wilcoxon_p': wilcoxon(v - 50).pvalue})
        for a, b in [('CSP + LDA', 'Temporal CNN'), ('CSP + LDA', 'LSTM'), ('LSTM', 'Temporal CNN')]:
            d = (wide[a] - wide[b]).to_numpy()
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            summary.append({'protocol': protocol, 'quantity': f'{a} minus {b}', 'mean_pct': d.mean(),
                            'sd_pct': d.std(ddof=1), 'ci95_low_pct': lo, 'ci95_high_pct': hi,
                            'participants_above_50': int((d > 0).sum()), 'participants_at_or_above_65': np.nan,
                            'wilcoxon_p': wilcoxon(d).pvalue})
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out_dir / 'summary.csv', index=False, float_format='%.3f')

    # ---- Figure: three-run protocol ------------------------------------------
    protocol = list(PROTOCOLS)[0]
    wide = by_subject[by_subject['protocol'] == protocol].pivot(index='subject', columns='model',
                                                                values='balanced_accuracy_pct')[MODELS]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x, width = np.arange(len(wide)), 0.27
    for k, model in enumerate(MODELS):
        s = summary[(summary['protocol'] == protocol) & (summary['quantity'] == model)].iloc[0]
        ax.bar(x + (k - 1) * width, wide[model], width, color=COLORS[model],
               label=f'{model}: mean {s["mean_pct"]:.1f}% (95% CI {s["ci95_low_pct"]:.1f}–{s["ci95_high_pct"]:.1f})')
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(x, wide.index, rotation=60)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Participant')
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('Within-participant left vs. right fist (execution), leave-one-run-out over R03, R07, R11\n'
                 '45 test trials per participant; dashed line = chance', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=1)
    fig.tight_layout()
    fig.savefig(args.out_dir / 'within_subject_accuracy.png', dpi=200)
    plt.close(fig)

    pd.set_option('display.width', 220)
    print(summary.round(3).to_string(index=False))
    print(wide.round(1).to_string())


if __name__ == '__main__':
    main()
