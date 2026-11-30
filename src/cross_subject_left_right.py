"""Left vs right across held-out participants: CSP + LDA vs CNN (and LSTM).

Models are tested on people they have never seen. S001-S020, execution runs
R03 and R07 (R11 and all imagery runs are not used), 5-fold cross-validation
over participants: each fold tests on 4 participants (120 trials).

  CSP + LDA   fitted on the 16 training participants; 64 channels and the
              15 central channels (same settings as src/run_csp_lda_validation.py)
  CNN, LSTM   team settings: Adam (lr 0.001), batch 16, max 50 epochs, patience
              10, checkpoint with the lowest validation loss. Early stopping
              uses 4 of the 16 training participants; the test participants
              are never used for any choice.
Channels are z-scored with training-participant statistics only.

Run:  python -m src.cross_subject_left_right --data-dir outputs_3s_20
"""
import argparse
import copy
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

from model.temporal_cnn import TemporalCNN
from src.lstm_model import EEGLSTM
from src.within_subject_left_right import balanced_accuracy, fit_predict_csp

SEED, MAX_EPOCHS, PATIENCE, BATCH_SIZE, LEARNING_RATE = 42, 50, 10, 16, 0.001
CENTRAL = ['FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4']
RUNS = [3, 7]
MODELS = ['CSP + LDA, 64 channels', 'CSP + LDA, 15 central channels', 'Temporal CNN', 'LSTM']
COLORS = {'CSP + LDA, 64 channels': '#009E73', 'CSP + LDA, 15 central channels': '#66C2A5',
          'Temporal CNN': '#0072B2', 'LSTM': '#E69F00'}


def train_network(kind, Xtr, ytr, Xva, yva, Xte):
    """Train with early stopping on held-out training participants; return test predictions and epoch."""
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    mean, std = Xtr.mean(axis=(0, 2), keepdims=True), Xtr.std(axis=(0, 2), keepdims=True)
    prep = lambda X: torch.tensor((X - mean) / std, dtype=torch.float32)
    a, b, c = prep(Xtr), prep(Xva), prep(Xte)
    if kind == 'LSTM':
        a, b, c, model = a.transpose(1, 2), b.transpose(1, 2), c.transpose(1, 2), EEGLSTM()
    else:
        model = TemporalCNN()
    y, yv = torch.tensor(ytr), torch.tensor(yva)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    best_loss, best_state, best_epoch = float('inf'), None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        for i in range(0, len(y), BATCH_SIZE):
            batch = order[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(a[batch]), y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.cross_entropy(model(b), yv).item()
        if val_loss < best_loss:
            best_loss, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(c).argmax(1).numpy(), best_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('outputs_3s_20'))
    p.add_argument('--out-dir', type=Path, default=Path('results/cross_subject_left_right_20'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level('ERROR')
    warnings.filterwarnings('ignore')
    torch.set_num_threads(4)
    subjects = [f'S{int(s):03d}' for s in json.loads((args.data_dir / 'config.json').read_text())['subjects']]

    X, y, who = [], [], []
    for subject in subjects:
        with np.load(args.data_dir / f'{subject}_epochs.npz', allow_pickle=False) as z:
            Xs, ys, channels = z['X'], z['y'].astype(int), [str(c) for c in z['channels']]
        meta = pd.read_csv(args.data_dir / f'{subject}_metadata.csv')
        meta = meta[meta['retained'].astype(bool)].reset_index(drop=True)
        keep = np.flatnonzero(meta['run'].isin(RUNS).to_numpy())
        assert (meta.loc[keep, 'condition'] == 'execution').all()
        X.append(Xs[keep].astype(np.float64) * 1e6); y.append(ys[keep]); who += [subject] * len(keep)
    X, y, who = np.concatenate(X), np.concatenate(y), np.array(who)
    central = [channels.index(c) for c in CENTRAL]
    folds = [subjects[i:i + 4] for i in range(0, 20, 4)]     # S001-S004, S005-S008, ...

    rows = []
    for k, test_subjects in enumerate(folds):
        val_subjects = folds[(k + 1) % len(folds)]           # early-stopping participants for the networks
        te = np.isin(who, test_subjects)
        va = np.isin(who, val_subjects)
        tr_all = ~te                                         # 16 participants (CSP + LDA)
        tr_net = ~te & ~va                                   # 12 participants (networks)
        preds = {'CSP + LDA, 64 channels': fit_predict_csp(X[tr_all], y[tr_all], X[te]),
                 'CSP + LDA, 15 central channels': fit_predict_csp(X[tr_all][:, central], y[tr_all], X[te][:, central])}
        epochs = {}
        for kind in ['Temporal CNN', 'LSTM']:
            preds[kind], epochs[kind] = train_network(kind, X[tr_net], y[tr_net], X[va], y[va], X[te])
        for model, pred in preds.items():
            for s, t, q in zip(who[te], y[te], pred):
                rows.append({'fold': k + 1, 'model': model, 'subject': s, 'true_label': int(t),
                             'predicted_label': int(q), 'selected_epoch': epochs.get(model, np.nan)})
        print(f'fold {k + 1}: test {test_subjects[0]}-{test_subjects[-1]}, epochs {epochs}', flush=True)
    preds = pd.DataFrame(rows)
    preds.to_csv(args.out_dir / 'predictions.csv', index=False)

    by_subject = (preds.groupby(['model', 'subject']).apply(balanced_accuracy, include_groups=False)
                  .mul(100).rename('balanced_accuracy_pct').reset_index())
    by_subject.to_csv(args.out_dir / 'balanced_accuracy_by_subject.csv', index=False, float_format='%.2f')
    wide = by_subject.pivot(index='subject', columns='model', values='balanced_accuracy_pct')[MODELS]

    rng, summary = np.random.default_rng(0), []
    idx = rng.integers(0, len(wide), size=(10000, len(wide)))
    for model in MODELS:
        g = preds[preds['model'] == model]
        v = wide[model].to_numpy()
        lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
        summary.append({'quantity': model, 'pooled_balanced_accuracy_pct': 100 * balanced_accuracy(g),
                        'participant_mean_pct': v.mean(), 'sd_pct': v.std(ddof=1), 'ci95_low_pct': lo,
                        'ci95_high_pct': hi, 'participants_above_50': int((v > 50).sum()),
                        'predicted_left': int((g['predicted_label'] == 0).sum()),
                        'predicted_right': int((g['predicted_label'] == 1).sum())})
    for a, b in [('Temporal CNN', 'CSP + LDA, 64 channels'), ('Temporal CNN', 'CSP + LDA, 15 central channels'),
                 ('LSTM', 'CSP + LDA, 64 channels'), ('LSTM', 'Temporal CNN')]:
        d = (wide[a] - wide[b]).to_numpy()
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        summary.append({'quantity': f'{a} minus {b}', 'participant_mean_pct': d.mean(), 'sd_pct': d.std(ddof=1),
                        'ci95_low_pct': lo, 'ci95_high_pct': hi, 'participants_above_50': int((d > 0).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out_dir / 'summary.csv', index=False, float_format='%.2f')

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    s = summary.iloc[:len(MODELS)]
    xpos = np.arange(len(MODELS))
    ax.bar(xpos, s['participant_mean_pct'], color=[COLORS[m] for m in MODELS], width=0.6)
    ax.errorbar(xpos, s['participant_mean_pct'],
                yerr=[s['participant_mean_pct'] - s['ci95_low_pct'], s['ci95_high_pct'] - s['participant_mean_pct']],
                fmt='none', color='black', capsize=4)
    for i, r in enumerate(s.itertuples()):
        ax.text(i, r.ci95_high_pct + 1.5, f'{r.participant_mean_pct:.1f}%', ha='center')
    ax.axhline(50, color='black', linestyle='--', linewidth=1)
    ax.set_xticks(xpos, ['CSP + LDA\n64 channels', 'CSP + LDA\n15 central', 'Temporal CNN', 'LSTM'])
    ax.set_ylim(0, 100)
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('Left vs. right fist on held-out participants (execution R03, R07)\n'
                 '5-fold over 20 participants; bars = participant mean, error bars = 95% CI', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / 'cross_subject_accuracy.png', dpi=200)
    plt.close(fig)

    pd.set_option('display.width', 220)
    print(summary.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
