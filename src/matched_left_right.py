"""Matched left vs right comparison on held-out participants.

Every decoder is fitted on the same 12 training participants, the same runs
(R03, R07) and the same channels, and tested on the same 4 held-out
participants per fold (5 folds over S001-S020). Each decoder is run twice:
with all 64 channels and with the 15 central channels.

The 4 participants used for network early stopping are not given to any
decoder as training data, so CSP + LDA and the networks see identical
training sets. Settings otherwise follow src/cross_subject_left_right.py.

Run:  python -m src.matched_left_right --data-dir outputs_3s_20
"""
import argparse
import copy
import json
import random
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model.temporal_cnn import TemporalCNN
from src.cross_subject_left_right import BATCH_SIZE, CENTRAL, LEARNING_RATE, MAX_EPOCHS, PATIENCE, RUNS, SEED
from src.lstm_model import EEGLSTM
from src.within_subject_left_right import balanced_accuracy, fit_predict_csp

DECODERS = ['CSP + LDA', 'Temporal CNN', 'LSTM']
CHANNEL_SETS = ['64 channels', '15 central channels']


def train_network(kind, Xtr, ytr, Xva, yva, Xte):
    """Same procedure as src/cross_subject_left_right.py, for any number of channels."""
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    n_channels = Xtr.shape[1]
    mean, std = Xtr.mean(axis=(0, 2), keepdims=True), Xtr.std(axis=(0, 2), keepdims=True)
    prep = lambda X: torch.tensor((X - mean) / std, dtype=torch.float32)
    a, b, c = prep(Xtr), prep(Xva), prep(Xte)
    if kind == 'LSTM':
        a, b, c, model = a.transpose(1, 2), b.transpose(1, 2), c.transpose(1, 2), EEGLSTM(n_channels=n_channels)
    else:
        model = TemporalCNN(n_channels=n_channels)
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
    p.add_argument('--out-dir', type=Path, default=Path('results/final_presentation/left_right_matched'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mne.set_log_level('ERROR')
    warnings.filterwarnings('ignore')
    torch.set_num_threads(2)
    subjects = [f'S{int(s):03d}' for s in json.loads((args.data_dir / 'config.json').read_text())['subjects']]

    X, y, who = [], [], []
    for subject in subjects:
        with np.load(args.data_dir / f'{subject}_epochs.npz', allow_pickle=False) as z:
            Xs, ys, channels = z['X'], z['y'].astype(int), [str(c) for c in z['channels']]
        meta = pd.read_csv(args.data_dir / f'{subject}_metadata.csv')
        meta = meta[meta['retained'].astype(bool)].reset_index(drop=True)
        keep = np.flatnonzero(meta['run'].isin(RUNS).to_numpy())
        X.append(Xs[keep].astype(np.float64) * 1e6); y.append(ys[keep]); who += [subject] * len(keep)
    X, y, who = np.concatenate(X), np.concatenate(y), np.array(who)
    selections = {'64 channels': list(range(len(channels))),
                  '15 central channels': [channels.index(c) for c in CENTRAL]}
    folds = [subjects[i:i + 4] for i in range(0, 20, 4)]

    rows = []
    for k, test_subjects in enumerate(folds):
        te = np.isin(who, test_subjects)
        va = np.isin(who, folds[(k + 1) % len(folds)])       # early stopping only (networks)
        tr = ~te & ~va                                       # the same 12 participants for every decoder
        for channel_set, sel in selections.items():
            Xtr, Xva, Xte = X[tr][:, sel], X[va][:, sel], X[te][:, sel]
            preds, epochs = {'CSP + LDA': fit_predict_csp(Xtr, y[tr], Xte)}, {}
            for kind in ['Temporal CNN', 'LSTM']:
                preds[kind], epochs[kind] = train_network(kind, Xtr, y[tr], Xva, y[va], Xte)
            for decoder, pred in preds.items():
                for s, t, q in zip(who[te], y[te], pred):
                    rows.append({'fold': k + 1, 'decoder': decoder, 'channels': channel_set, 'subject': s,
                                 'true_label': int(t), 'predicted_label': int(q),
                                 'selected_epoch': epochs.get(decoder, np.nan)})
            print(f'fold {k + 1}, {channel_set}: epochs {epochs}', flush=True)
    preds = pd.DataFrame(rows)
    preds.to_csv(args.out_dir / 'predictions.csv', index=False)

    by_subject = (preds.groupby(['channels', 'decoder', 'subject']).apply(balanced_accuracy, include_groups=False)
                  .mul(100).rename('balanced_accuracy_pct').reset_index())
    by_subject.to_csv(args.out_dir / 'balanced_accuracy_by_subject.csv', index=False, float_format='%.2f')
    wide = by_subject.pivot(index='subject', columns=['channels', 'decoder'], values='balanced_accuracy_pct')

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(wide), size=(10000, len(wide)))
    summary = []
    def add(quantity, channel_set, v, kind):
        lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
        summary.append({'channels': channel_set, 'quantity': quantity, 'kind': kind, 'mean_pct': v.mean(),
                        'sd_pct': v.std(ddof=1), 'ci95_low_pct': lo, 'ci95_high_pct': hi,
                        'participants_above': int((v > (50 if kind == 'accuracy' else 0)).sum())})
    for channel_set in CHANNEL_SETS:
        for decoder in DECODERS:
            add(decoder, channel_set, wide[(channel_set, decoder)].to_numpy(), 'accuracy')
        for a, b in [('CSP + LDA', 'Temporal CNN'), ('CSP + LDA', 'LSTM'), ('LSTM', 'Temporal CNN')]:
            add(f'{a} minus {b}', channel_set,
                (wide[(channel_set, a)] - wide[(channel_set, b)]).to_numpy(), 'paired difference')
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out_dir / 'summary.csv', index=False, float_format='%.2f')
    (args.out_dir / 'configuration.json').write_text(json.dumps({
        'participants': subjects, 'runs': RUNS, 'folds': folds,
        'training_participants_per_fold': 12, 'early_stopping_participants_per_fold': 4,
        'test_participants_per_fold': 4, 'channel_sets': {'64 channels': 64, '15 central channels': CENTRAL},
        'seed': SEED, 'bootstrap_resamples': 10000}, indent=2))
    print(summary.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
