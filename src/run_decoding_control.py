"""Run-decoding control for the execution-vs-imagery CNN.

Imagery runs always follow execution runs, so a model could separate the
conditions by learning "which recording run" instead of "which condition".
This script trains the SAME pipeline as model/train_condition_subject_holdout.py
(CompactCNN, ordinary and RMS-normalized inputs, 15 central channels, train
S001-S035, validate S036-S042) to tell apart every pair of runs:

  same condition, different run   R03-R07, R03-R11, R07-R11 (execution)
                                  R04-R08, R04-R12, R08-R12 (imagery)
  different condition             the nine execution-imagery pairs

If same-condition pairs are at chance, run identity is not decodable and the
condition result is not a run artifact. If they are as decodable as the
different-condition pairs, the condition result cannot be interpreted.
It also re-runs the full six-run condition task for the same seeds.

Reserved participants S043-S050 are never loaded.

Run:  python -m src.run_decoding_control --data-dir outputs_condition_subject_50
"""
import argparse
import contextlib
import io
import itertools
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from model.train_condition_cnn import run_one

RUNS = [3, 4, 7, 8, 11, 12]
CONDITION = {3: 'execution', 7: 'execution', 11: 'execution', 4: 'imagery', 8: 'imagery', 12: 'imagery'}
MODES = ['ordinary', 'power_normalized']


def train_and_predict(mode, Xtr, ytr, Xva, yva, seed, epochs, patience):
    """Call the shared training function and return its validation predictions."""
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        metrics, _ = run_one(mode, Xtr, ytr, Xva, yva, Path(tmp), seed, epochs, patience)
        preds = pd.read_csv(Path(tmp) / mode / 'validation_predictions.csv')['predicted_condition'].to_numpy()
    return metrics['best_epoch'], preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('outputs_condition_subject_50'))
    p.add_argument('--results-dir', type=Path, default=Path('results/run_decoding_control_50'))
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--patience', type=int, default=8)
    args = p.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.data_dir / 'train.npz') as z:
        Xtr, ytr = z['X'], z['y']
    with np.load(args.data_dir / 'val.npz') as z:
        Xva, yva = z['X'], z['y']
    mtr = pd.read_csv(args.data_dir / 'train_metadata.csv')
    mva = pd.read_csv(args.data_dir / 'val_metadata.csv')
    assert len(mtr) == len(Xtr) and len(mva) == len(Xva)
    assert not set(mtr['subject']) & set(mva['subject'])
    assert mtr['subject'].nunique() == 35 and mva['subject'].nunique() == 7

    # Tasks: the full condition task, then all 15 run pairs (label 0 = earlier run, 1 = later run).
    tasks = [('all runs', 'condition (all six runs)', None)]
    for a, b in itertools.combinations(RUNS, 2):
        kind = f'same condition ({CONDITION[a]})' if CONDITION[a] == CONDITION[b] else 'different condition'
        tasks.append((f'R{a:02d} vs R{b:02d}', kind, (a, b)))

    rows = []
    for name, kind, pair in tasks:
        if pair is None:
            tr, va = np.arange(len(ytr)), np.arange(len(yva))
            y_tr, y_va = ytr, yva
        else:
            tr = np.flatnonzero(mtr['run'].isin(pair).to_numpy())
            va = np.flatnonzero(mva['run'].isin(pair).to_numpy())
            y_tr = (mtr['run'].to_numpy()[tr] == pair[1]).astype(np.int64)
            y_va = (mva['run'].to_numpy()[va] == pair[1]).astype(np.int64)
        for mode in MODES:
            for seed in args.seeds:
                best_epoch, pred = train_and_predict(mode, Xtr[tr], y_tr, Xva[va], y_va, seed,
                                                     args.epochs, args.patience)
                out = mva.iloc[va][['subject', 'run']].copy()
                out.insert(0, 'task', name)
                out.insert(1, 'kind', kind)
                out.insert(2, 'mode', mode)
                out.insert(3, 'seed', seed)
                out['best_epoch'] = best_epoch
                out['true_label'] = y_va
                out['predicted_label'] = pred
                rows.append(out)
                ba = np.mean([(pred[y_va == c] == c).mean() for c in (0, 1)])
                print(f'{name:11s} {kind:28s} {mode:17s} seed {seed:4d}: n_train {len(tr)}, '
                      f'n_val {len(va)}, epoch {best_epoch:2d}, balanced accuracy {ba:.3f}', flush=True)
    pd.concat(rows, ignore_index=True).to_csv(args.results_dir / 'all_predictions.csv', index=False)
    print(f'Saved {args.results_dir / "all_predictions.csv"}')


if __name__ == '__main__':
    main()
