"""Absolute mu/beta spectral baseline for execution vs imagery: export validation predictions.

Features: log10 band power in mu (8-13 Hz) and beta (13-30 Hz) for each of the
15 sensorimotor channels (30 features), from a Welch spectrum (2-s segments,
50% overlap). Classifier: standardized features + logistic regression.
Train S001-S035, validate S036-S042 (S043-S050 are never loaded).

This re-implements the team's absolute mu/beta baseline so that trial-level
predictions are available for paired statistics. It reproduces the reported
pooled balanced accuracy of 55.87% exactly. If the original script's exported
predictions become available, use those instead.

Run:  python -m src.spectral_baseline_predictions
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = {'mu': (8.0, 13.0), 'beta': (13.0, 30.0)}


def band_log_power(X, fs=160):
    """X: (trials, channels, time) -> (trials, channels * bands) log10 band power."""
    freqs, psd = welch(X, fs=fs, nperseg=320, noverlap=160, axis=-1)
    feats = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs <= hi)
        feats.append(np.log10(np.trapezoid(psd[..., mask], x=freqs[mask], axis=-1)))
    return np.concatenate(feats, axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('outputs_condition_subject_50'))
    p.add_argument('--out-dir', type=Path, default=Path('results/final_presentation/statistics'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.data_dir / 'train.npz') as z:
        Xtr, ytr = z['X'].astype(np.float64) * 1e6, z['y']      # volts -> microvolts
    with np.load(args.data_dir / 'val.npz') as z:
        Xva, yva = z['X'].astype(np.float64) * 1e6, z['y']
    meta = pd.read_csv(args.data_dir / 'val_metadata.csv')
    assert len(meta) == len(yva) and meta['subject'].nunique() == 7

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    pred = model.fit(band_log_power(Xtr), ytr).predict(band_log_power(Xva))
    out = meta[['subject', 'run']].copy()
    out['true_label'] = yva                 # 0 = execution, 1 = imagery
    out['predicted_label'] = pred
    out.to_csv(args.out_dir / 'absolute_spectral_predictions.csv', index=False)
    ba = np.mean([(pred[yva == c] == c).mean() for c in (0, 1)])
    print(f'Absolute mu/beta baseline: pooled balanced accuracy {100 * ba:.2f}% on {len(yva)} validation trials')


if __name__ == '__main__':
    main()
