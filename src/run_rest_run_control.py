"""Rest-only recording-run control for the execution-vs-imagery CNN.

Trains the same pipeline as model/train_condition_subject_holdout.py
(CompactCNN, ordinary and RMS-normalized inputs, 15 sensorimotor channels,
train S001-S035, validate S036-S042) on REST epochs only, where no movement or
imagery takes place. If rest epochs from two runs can be told apart, the model
is using recording-run information, not the task.

Rest-period tasks (epochs from src/build_rest_run_dataset.py)
  R03 vs R07, R04 vs R08          same run type (the two required controls)
  R03 vs R04, R03 vs R08,
  R04 vs R07, R07 vs R08          rest from an execution run vs rest from an imagery run
  four runs                       rest in execution runs (R03, R07) vs rest in imagery runs (R04, R08)
Task-period reference, same four runs
  four runs                       execution (R03, R07) vs imagery (R04, R08)
Task-period run pairs are already in results/run_decoding_control_50/all_predictions.csv.

S043-S050 are never loaded.

Run:  python -m src.run_rest_run_control
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.run_decoding_control import MODES, train_and_predict

RUNS = [3, 4, 7, 8]
CONDITION = {3: 'execution', 7: 'execution', 4: 'imagery', 8: 'imagery'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rest-dir', type=Path, default=Path('outputs_rest_runs_50'))
    p.add_argument('--task-dir', type=Path, default=Path('outputs_condition_subject_50'))
    p.add_argument('--results-dir', type=Path, default=Path('results/final_presentation/rest_run_control'))
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--patience', type=int, default=8)
    args = p.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Rest epochs
    with np.load(args.rest_dir / 'rest_epochs.npz', allow_pickle=False) as z:
        rest = {'X': z['X'], 'subject': z['subject'], 'run': z['run'], 'split': z['split']}
    # Task epochs, restricted to the same four runs
    task = {}
    for split, name in (('train', 'train'), ('val', 'val')):
        with np.load(args.task_dir / f'{name}.npz') as z:
            X = z['X']
        meta = pd.read_csv(args.task_dir / f'{name}_metadata.csv')
        keep = meta['run'].isin(RUNS).to_numpy()
        task[split] = {'X': X[keep], 'subject': meta['subject'].to_numpy()[keep], 'run': meta['run'].to_numpy()[keep]}

    def rest_split(split):
        m = rest['split'] == split
        return {'X': rest['X'][m], 'subject': rest['subject'][m], 'run': rest['run'][m]}
    data = {'rest': {'train': rest_split('train'), 'val': rest_split('val')}, 'task': task}
    for period in data:
        assert not set(data[period]['train']['subject']) & set(data[period]['val']['subject'])
        assert len(set(data[period]['train']['subject'])) == 35 and len(set(data[period]['val']['subject'])) == 7

    # (period, task name, kind, runs labelled 0, runs labelled 1)
    tasks = []
    for a, b in itertools.combinations(RUNS, 2):
        kind = f'same run type ({CONDITION[a]})' if CONDITION[a] == CONDITION[b] else 'different run type'
        tasks.append(('rest', f'R{a:02d} vs R{b:02d}', kind, [a], [b]))
    tasks.append(('rest', 'four runs', 'execution runs vs imagery runs', [3, 7], [4, 8]))
    tasks.append(('task', 'four runs', 'execution runs vs imagery runs', [3, 7], [4, 8]))

    rows = []
    for period, name, kind, runs0, runs1 in tasks:
        tr, va = data[period]['train'], data[period]['val']
        itr = np.flatnonzero(np.isin(tr['run'], runs0 + runs1))
        iva = np.flatnonzero(np.isin(va['run'], runs0 + runs1))
        ytr = np.isin(tr['run'][itr], runs1).astype(np.int64)
        yva = np.isin(va['run'][iva], runs1).astype(np.int64)
        assert ytr.mean() == 0.5 and yva.mean() == 0.5       # classes are balanced
        for mode in MODES:
            for seed in args.seeds:
                best_epoch, pred = train_and_predict(mode, tr['X'][itr], ytr, va['X'][iva], yva, seed,
                                                     args.epochs, args.patience)
                rows.append(pd.DataFrame({'period': period, 'task': name, 'kind': kind, 'mode': mode, 'seed': seed,
                                          'subject': va['subject'][iva], 'run': va['run'][iva],
                                          'best_epoch': best_epoch, 'true_label': yva, 'predicted_label': pred}))
                ba = np.mean([(pred[yva == c] == c).mean() for c in (0, 1)])
                print(f'{period:4s} {name:11s} {kind:32s} {mode:17s} seed {seed:4d}: n_train {len(itr)}, '
                      f'n_val {len(iva)}, epoch {best_epoch:2d}, balanced accuracy {ba:.3f}', flush=True)
    pd.concat(rows, ignore_index=True).to_csv(args.results_dir / 'rest_run_predictions.csv', index=False)
    print(f'Saved {args.results_dir / "rest_run_predictions.csv"}')


if __name__ == '__main__':
    main()
