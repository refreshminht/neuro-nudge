"""95% confidence intervals for the left-vs-right results on S001-S020.

Uses existing prediction files only; nothing is retrained.
  Validation (execution R07): CNN, LSTM, CSP + LDA
  Held-out (seed-42 LSTM):    execution R11 and imagery R04/R08/R12

Trials from one participant are not independent, so intervals come from
resampling the 20 participants with replacement (10,000 samples), pooling the
resampled participants' trials and recomputing balanced accuracy. Model
differences are paired: the same resampled participants are used for both.

Run:  python -m src.confidence_intervals
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def balanced_accuracy(counts):
    """counts: (..., 4) = [left correct, left total, right correct, right total]."""
    return 0.5 * (counts[..., 0] / counts[..., 1] + counts[..., 2] / counts[..., 3])


def subject_counts(df, subjects):
    """Per participant: left correct, left total, right correct, right total."""
    out = np.zeros((len(subjects), 4))
    for i, s in enumerate(subjects):
        g = df[df['subject'] == s]
        for c in (0, 1):
            t = g[g['true_label'] == c]
            out[i, 2 * c] = (t['predicted_label'] == c).sum()
            out[i, 2 * c + 1] = len(t)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', type=Path, default=Path('results'))
    p.add_argument('--data-dir', type=Path, default=Path('outputs_3s_20'))
    args = p.parse_args()
    res, rng, n_boot = args.results_dir, np.random.default_rng(0), 10000

    sets = {
        'Temporal CNN, validation R07': pd.read_csv(res / 'cnn_20' / 'validation_predictions.csv'),
        'LSTM, validation R07': pd.read_csv(res / 'lstm_20' / 'validation_predictions.csv'),
        'CSP + LDA, validation R07': pd.read_csv(res / 'csp_lda_20' / 'validation_predictions.csv'),
    }
    # Held-out LSTM predictions have no participant column: add it from the split metadata (same row order).
    for name, pred_file, meta_file in [('LSTM, held-out execution R11', 'execution_predictions.csv', 'execution_test_metadata.csv'),
                                       ('LSTM, held-out imagery R04/R08/R12', 'imagery_predictions.csv', 'imagery_test_metadata.csv')]:
        pred = pd.read_csv(res / 'lstm_20' / pred_file)
        meta = pd.read_csv(args.data_dir / meta_file)
        assert len(pred) == len(meta) and (pred['true_label'].to_numpy() == meta['label'].to_numpy()).all()
        pred['subject'] = meta['subject'].to_numpy()
        sets[name] = pred

    subjects = sorted(sets['LSTM, validation R07']['subject'].unique())
    assert len(subjects) == 20
    counts = {name: subject_counts(df, subjects) for name, df in sets.items()}
    idx = rng.integers(0, len(subjects), size=(n_boot, len(subjects)))   # shared resamples -> paired differences
    boot = {name: balanced_accuracy(c[idx].sum(axis=1)) for name, c in counts.items()}
    point = {name: balanced_accuracy(c.sum(axis=0)) for name, c in counts.items()}

    rows = []
    for name in sets:
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append({'result': name, 'n_trials': int(counts[name][:, [1, 3]].sum()),
                     'balanced_accuracy_pct': 100 * point[name], 'ci95_low_pct': 100 * lo, 'ci95_high_pct': 100 * hi,
                     'ci_excludes_50': bool(lo > 0.5 or hi < 0.5)})
    for a, b in [('LSTM, validation R07', 'Temporal CNN, validation R07'),
                 ('LSTM, validation R07', 'CSP + LDA, validation R07'),
                 ('CSP + LDA, validation R07', 'Temporal CNN, validation R07'),
                 ('LSTM, held-out execution R11', 'LSTM, held-out imagery R04/R08/R12')]:
        d = boot[a] - boot[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({'result': f'Difference: {a} minus {b}', 'n_trials': np.nan,
                     'balanced_accuracy_pct': 100 * (point[a] - point[b]), 'ci95_low_pct': 100 * lo,
                     'ci95_high_pct': 100 * hi, 'ci_excludes_50': bool(lo > 0 or hi < 0)})
    out = pd.DataFrame(rows).rename(columns={'ci_excludes_50': 'ci_excludes_chance_or_zero'})
    out_dir = res / 'model_comparison_20'
    out.to_csv(out_dir / 'left_right_confidence_intervals.csv', index=False, float_format='%.2f')
    pd.set_option('display.width', 200)
    print(out.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
