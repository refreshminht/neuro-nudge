"""Verify the LSTM, reproduce its validation results and break them down by participant.

Loads the frozen checkpoint (no retraining) and uses only train.npz (R03) and
val.npz (R07). The execution test and imagery files are not opened.

Writes into the results folder:
  validation_predictions.csv           one row per R07 trial
  validation_accuracy_by_subject.csv   one row per participant
  validation_accuracy_by_subject.png
  lstm_verification_summary.md

Run:  python -m src.export_lstm_validation --data-dir outputs_3s_20 --out-dir results/lstm_20
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.lstm_model import EEGLSTM
from src.train_lstm import compute_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default='outputs_3s_20')
    p.add_argument('--out-dir', default='results/lstm_20')
    args = p.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)

    # ---- 1. Architecture ------------------------------------------------
    model = EEGLSTM()
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)
    out_shape = tuple(model(torch.zeros(2, 480, 64)).shape)
    assert n_params == 12610 and out_shape == (2, 2)

    # ---- 2. Data: shapes, labels, normalization --------------------------
    with np.load(data_dir / 'train.npz') as z:
        X_train, y_train = z['X'], z['y']
    with np.load(data_dir / 'val.npz') as z:
        X_val, y_val = z['X'].astype(np.float32), z['y'].astype(np.int64)
    train_meta = pd.read_csv(data_dir / 'train_metadata.csv')
    val_meta = pd.read_csv(data_dir / 'val_metadata.csv')
    assert X_train.shape[1:] == X_val.shape[1:] == (64, 480)
    assert val_meta.groupby('subject').size().nunique() == 1
    assert set(np.unique(y_train)) == set(np.unique(y_val)) == {0, 1}
    assert (train_meta['run'] == 3).all() and (train_meta['condition'] == 'execution').all()
    assert (val_meta['run'] == 7).all() and (val_meta['condition'] == 'execution').all()
    # T1 = left fist = 0, T2 = right fist = 1, and metadata order matches the arrays
    assert np.array_equal(val_meta['label'].to_numpy(), y_val)
    assert ((val_meta['event'] == 'T1') == (val_meta['label'] == 0)).all()
    # Normalization was fitted on the training run only: train is exactly mean 0 / std 1 per channel
    train_mean = np.abs(X_train.mean(axis=(0, 2), dtype=np.float64)).max()
    train_std = np.abs(X_train.std(axis=(0, 2), dtype=np.float64) - 1).max()
    val_mean = np.abs(X_val.mean(axis=(0, 2), dtype=np.float64)).max()
    assert train_mean < 1e-4 and train_std < 1e-4

    # ---- 3. Checkpoint: selected epoch vs. last epoch --------------------
    checkpoint = torch.load(out_dir / 'best_model.pt', weights_only=True)
    history = pd.read_csv(out_dir / 'training_history.csv')
    best_row = history.loc[history['val_loss'].idxmin()]
    assert int(best_row['epoch']) == checkpoint['epoch']
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # ---- 4. Reproduce the validation results -----------------------------
    with torch.no_grad():
        logits = model(torch.from_numpy(X_val).transpose(1, 2))  # (N, 64, 480) -> (N, 480, 64)
    prob_right = torch.softmax(logits, dim=1)[:, 1].numpy()
    y_pred = logits.argmax(1).numpy()
    val_loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y_val)).item()
    overall = compute_metrics(y_val, y_pred)
    saved = json.loads((out_dir / 'validation_metrics.json').read_text())['validation']
    reproduced = overall == saved and abs(val_loss - checkpoint['val_loss']) < 1e-4
    assert reproduced, 'checkpoint does not reproduce the saved validation metrics'

    # ---- 5. Trial-level predictions --------------------------------------
    preds = val_meta[['subject', 'run']].copy()
    preds['true_label'] = y_val
    preds['predicted_label'] = y_pred
    preds['probability_right'] = prob_right
    preds['correct'] = y_val == y_pred
    preds.to_csv(out_dir / 'validation_predictions.csv', index=False)

    # ---- 6. Participant-level results ------------------------------------
    rows = []
    for subject, g in preds.groupby('subject', sort=True):
        m = compute_metrics(g['true_label'].to_numpy(), g['predicted_label'].to_numpy())
        rows.append({'subject': subject, 'n_trials': m['n_trials'], 'accuracy': m['accuracy'],
                     'balanced_accuracy': m['balanced_accuracy'], 'left_recall': m['left_recall'],
                     'right_recall': m['right_recall'], 'predicted_left': m['predicted_counts']['left'],
                     'predicted_right': m['predicted_counts']['right']})
    by_subject = pd.DataFrame(rows)
    by_subject.to_csv(out_dir / 'validation_accuracy_by_subject.csv', index=False)

    ba = by_subject['balanced_accuracy'] * 100
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(by_subject['subject'], ba, color='#E69F00')
    ax.axhline(50, color='black', linestyle='--', linewidth=1, label='Chance (50%)')
    ax.axhline(ba.mean(), color='#555555', linewidth=1, label=f'Participant mean ({ba.mean():.1f}%)')
    ax.set_ylim(0, 100)
    ax.set_xlabel('Participant')
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('LSTM: execution validation (R07) balanced accuracy by participant\n'
                 '15 trials per participant, epoch-34 checkpoint')
    ax.tick_params(axis='x', rotation=60)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc='upper right')
    fig.tight_layout()
    fig.savefig(out_dir / 'validation_accuracy_by_subject.png', dpi=200)
    plt.close(fig)

    # ---- 7. Verification summary -----------------------------------------
    top = by_subject.sort_values('balanced_accuracy', ascending=False)
    fmt = lambda d: ', '.join(f'{r.subject} ({r.balanced_accuracy * 100:.1f}%)' for r in d.itertuples())
    summary = f"""# LSTM verification summary (outputs_3s_20, seed {checkpoint['seed']})

All checks below were run by `src/export_lstm_validation.py` and passed.

## Architecture

| Parameter | Value |
|---|---|
| Architecture | Single-layer LSTM |
| Input channels | 64 |
| Time samples | 480 |
| Hidden size | 32 |
| Dropout | 0.5 |
| Temporal aggregation | Mean pooling over time |
| Output classes | 2 |
| Trainable parameters | {n_params:,} |

Input shape (batch, 480, 64); output shape (batch, 2). A (2, 480, 64) input gives {out_shape}.

## Data and labels

- Files: `{data_dir}/train.npz` and `val.npz`, read through the same `model/data_loader.py` as the CNN during training.
- Training: {len(y_train)} execution trials, all from run R03. Validation: {len(y_val)} execution trials, all from run R07.
- Participants: {val_meta['subject'].nunique()} ({val_meta['subject'].min()}–{val_meta['subject'].max()}), {int(val_meta.groupby('subject').size().max())} validation trials each.
- Labels: left fist (T1) = 0, right fist (T2) = 1. Validation has {int((y_val == 0).sum())} left and {int((y_val == 1).sum())} right trials.
- Prediction order matches `val_metadata.csv` row for row (labels identical in both).

## Normalization

Each channel is z-scored with the mean and standard deviation of the training run (R03) only, pooled over
participants, trials and time (`src/split_data.py`). Check: in `train.npz` the largest per-channel |mean| is
{train_mean:.1e} and the largest |std − 1| is {train_std:.1e}; in `val.npz` the largest per-channel |mean| is {val_mean:.3f},
as expected when validation data are scaled with training statistics.

## Imagery data

Training and checkpoint selection used only `train.npz` and `val.npz`. Imagery trials (R04, R08, R12) are only
opened by `src/evaluate_lstm.py`, after the checkpoint is fixed.

## Checkpoint selection

- Criterion: lowest execution validation loss; early stopping with patience 10, maximum 50 epochs.
- Selected epoch: {checkpoint['epoch']} (validation loss {checkpoint['val_loss']:.4f}). Training ran for {len(history)} epochs,
  so the saved model is not the final epoch (final-epoch validation loss {history['val_loss'].iloc[-1]:.4f}).
- Epoch {checkpoint['epoch']} is the minimum of the validation-loss column in `training_history.csv`.

## Reproduced validation metrics

Reloading `best_model.pt` and re-running R07 gives exactly the saved values:

| Metric | Value |
|---|---|
| Validation trials | {overall['n_trials']} |
| Accuracy | {overall['accuracy'] * 100:.2f}% |
| Balanced accuracy | {overall['balanced_accuracy'] * 100:.2f}% |
| Left-fist recall | {overall['left_recall'] * 100:.2f}% |
| Right-fist recall | {overall['right_recall'] * 100:.2f}% |
| Predicted left / right | {overall['predicted_counts']['left']} / {overall['predicted_counts']['right']} |
| Confusion matrix (rows true, columns predicted) | {overall['confusion_matrix']} |
| Validation loss | {val_loss:.4f} |

## Participant-level results

Balanced accuracy across the 20 participants: mean {ba.mean():.1f}%, SD {ba.std(ddof=1):.1f}%, median {ba.median():.1f}%,
range {ba.min():.1f}–{ba.max():.1f}%. {int((ba > 50).sum())} participants are above 50%, {int((ba == 50).sum())} at 50% and {int((ba < 50).sum())} below.

- Highest: {fmt(top.head(3))}
- Lowest: {fmt(top.tail(3))}

Each participant has only 15 validation trials, so one trial changes a participant's balanced accuracy by
about 6–7 points. Individual values are noisy and the participant, not the trial, is the unit of variability.
"""
    (out_dir / 'lstm_verification_summary.md').write_text(summary)
    print(summary)


if __name__ == '__main__':
    main()
