"""Within-participant CSP + LDA under four fixed configurations (left vs right, execution).

The first within-participant analysis gave CSP + LDA 55.6%, below the 65-80%
usually expected. This script checks whether that is due to the setup, using
configurations fixed in advance and reporting all of them (no selection):

  channels          all 64   |  the project's 15 central sensorimotor channels
  cross-validation  leave-one-run-out (30 training trials)
                    stratified 5-fold over all 45 trials (36 training trials)

CSP + LDA settings are unchanged (4 components, regularization 0.1, shrinkage
LDA). The temporal CNN (64 channels, fixed 30 epochs) is run under both
cross-validation schemes for comparison. Runs R03, R07 and R11, S001-S020.

Run:  python -m src.within_subject_csp_configs --data-dir outputs_3s_20
"""
import argparse
import json
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.model_selection import StratifiedKFold

from src.within_subject_left_right import balanced_accuracy, fit_predict_csp, fit_predict_network

CENTRAL = ['FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4']
RUNS = [3, 7, 11]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('outputs_3s_20'))
    p.add_argument('--out-dir', type=Path, default=Path('results/within_subject_left_right_20'))
    args = p.parse_args()
    mne.set_log_level('ERROR')
    warnings.filterwarnings('ignore')
    torch.set_num_threads(4)
    subjects = [f'S{int(s):03d}' for s in json.loads((args.data_dir / 'config.json').read_text())['subjects']]

    rows = []
    for subject in subjects:
        with np.load(args.data_dir / f'{subject}_epochs.npz', allow_pickle=False) as z:
            X, y, channels = z['X'].astype(np.float64) * 1e6, z['y'].astype(int), [str(c) for c in z['channels']]
        meta = pd.read_csv(args.data_dir / f'{subject}_metadata.csv')
        meta = meta[meta['retained'].astype(bool)].reset_index(drop=True)
        keep = np.flatnonzero(meta['run'].isin(RUNS).to_numpy())
        assert (meta.loc[keep, 'condition'] == 'execution').all()
        X, y, run = X[keep], y[keep], meta['run'].to_numpy()[keep]
        central = [channels.index(c) for c in CENTRAL]

        splits = {'leave-one-run-out': [(np.flatnonzero(run != r), np.flatnonzero(run == r)) for r in RUNS],
                  'stratified 5-fold': list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))}
        for cv, folds in splits.items():
            for tr, te in folds:
                preds = {'CSP + LDA, 64 channels': fit_predict_csp(X[tr], y[tr], X[te]),
                         'CSP + LDA, 15 central channels': fit_predict_csp(X[tr][:, central], y[tr], X[te][:, central]),
                         'Temporal CNN, 64 channels': fit_predict_network('Temporal CNN', X[tr], y[tr], X[te])}
                for model, pred in preds.items():
                    for t, q in zip(y[te], pred):
                        rows.append({'cross_validation': cv, 'model': model, 'subject': subject,
                                     'true_label': int(t), 'predicted_label': int(q)})
        print(subject, 'done', flush=True)
    preds = pd.DataFrame(rows)

    by_subject = (preds.groupby(['cross_validation', 'model', 'subject']).apply(balanced_accuracy, include_groups=False)
                  .mul(100).rename('balanced_accuracy_pct').reset_index())
    by_subject.to_csv(args.out_dir / 'csp_configurations_by_subject.csv', index=False, float_format='%.2f')

    rng, summary = np.random.default_rng(0), []
    idx = rng.integers(0, len(subjects), size=(10000, len(subjects)))
    for (cv, model), g in by_subject.groupby(['cross_validation', 'model'], sort=False):
        v = g.sort_values('subject')['balanced_accuracy_pct'].to_numpy()
        lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
        summary.append({'cross_validation': cv, 'model': model, 'mean_pct': v.mean(), 'sd_pct': v.std(ddof=1),
                        'ci95_low_pct': lo, 'ci95_high_pct': hi, 'participants_above_50': int((v > 50).sum()),
                        'participants_at_or_above_65': int((v >= 65).sum()), 'wilcoxon_p_vs_50': wilcoxon(v - 50).pvalue})
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out_dir / 'csp_configurations_summary.csv', index=False, float_format='%.3f')
    pd.set_option('display.width', 220)
    print(summary.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
