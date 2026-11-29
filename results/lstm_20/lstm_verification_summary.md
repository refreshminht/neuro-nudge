# LSTM verification summary (outputs_3s_20, seed 42)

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
| Trainable parameters | 12,610 |

Input shape (batch, 480, 64); output shape (batch, 2). A (2, 480, 64) input gives (2, 2).

## Data and labels

- Files: `outputs_3s_20/train.npz` and `val.npz`, read through the same `model/data_loader.py` as the CNN during training.
- Training: 300 execution trials, all from run R03. Validation: 300 execution trials, all from run R07.
- Participants: 20 (S001–S020), 15 validation trials each.
- Labels: left fist (T1) = 0, right fist (T2) = 1. Validation has 150 left and 150 right trials.
- Prediction order matches `val_metadata.csv` row for row (labels identical in both).

## Normalization

Each channel is z-scored with the mean and standard deviation of the training run (R03) only, pooled over
participants, trials and time (`src/split_data.py`). Check: in `train.npz` the largest per-channel |mean| is
1.2e-08 and the largest |std − 1| is 5.2e-08; in `val.npz` the largest per-channel |mean| is 0.002,
as expected when validation data are scaled with training statistics.

## Imagery data

Training and checkpoint selection used only `train.npz` and `val.npz`. Imagery trials (R04, R08, R12) are only
opened by `src/evaluate_lstm.py`, after the checkpoint is fixed.

## Checkpoint selection

- Criterion: lowest execution validation loss; early stopping with patience 10, maximum 50 epochs.
- Selected epoch: 34 (validation loss 0.6697). Training ran for 44 epochs,
  so the saved model is not the final epoch (final-epoch validation loss 0.6891).
- Epoch 34 is the minimum of the validation-loss column in `training_history.csv`.

## Reproduced validation metrics

Reloading `best_model.pt` and re-running R07 gives exactly the saved values:

| Metric | Value |
|---|---|
| Validation trials | 300 |
| Accuracy | 60.00% |
| Balanced accuracy | 60.00% |
| Left-fist recall | 53.33% |
| Right-fist recall | 66.67% |
| Predicted left / right | 130 / 170 |
| Confusion matrix (rows true, columns predicted) | [[80, 70], [50, 100]] |
| Validation loss | 0.6697 |

## Participant-level results

Balanced accuracy across the 20 participants: mean 59.2%, SD 13.0%, median 54.5%,
range 37.5–87.5%. 12 participants are above 50%, 7 at 50% and 1 below.

- Highest: S010 (87.5%), S005 (81.2%), S015 (79.5%)
- Lowest: S017 (50.0%), S020 (50.0%), S004 (37.5%)

Each participant has only 15 validation trials, so one trial changes a participant's balanced accuracy by
about 6–7 points. Individual values are noisy and the participant, not the trial, is the unit of variability.
