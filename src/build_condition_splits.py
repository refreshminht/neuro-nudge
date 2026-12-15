"""Build exploratory motor execution vs imagery condition datasets.

Train on entire runs R03 (execution) and R04 (imagery); validate on
entire runs R07 (execution) and R08 (imagery). R11/R12 remain untouched.
Input: outputs_3s_20/S###_epochs.npz and S###_metadata.csv.

This is a RUN-HELD-OUT check, not proof of neural condition decoding:
condition is confounded with run identity, even across matched sessions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CENTRAL = ["FC3", "FC1", "FCz", "FC2", "FC4",
           "C3", "C1", "Cz", "C2", "C4",
           "CP3", "CP1", "CPz", "CP2", "CP4"]
RUN_LABELS = {3: 0, 4: 1, 7: 0, 8: 1}  # 0 execution, 1 imagery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-dir', type=Path, default=Path('outputs_3s_20'))
    ap.add_argument('--output-dir', type=Path, default=Path('outputs_condition_20'))
    ap.add_argument('--subjects', type=int, nargs='+', default=list(range(1, 21)))
    args = ap.parse_args()
    out = args.output_dir
    if out.exists() and any(out.glob('*.npz')):
        raise FileExistsError(f'{out} already contains NPZ files. Choose a fresh output-dir to avoid overwriting.')
    out.mkdir(parents=True, exist_ok=True)
    xs = {'train': [], 'val': []}
    ys = {'train': [], 'val': []}
    rows = {'train': [], 'val': []}
    channel_names = None
    for s in args.subjects:
        fn = args.source_dir / f'S{s:03d}_epochs.npz'
        mfn = args.source_dir / f'S{s:03d}_metadata.csv'
        with np.load(fn, allow_pickle=False) as z:
            X, y = z['X'], z['y']
            ch = [str(c) for c in z['channels'].tolist()]
            start, end = float(z['start']), float(z['end'])
            sfreq = float(z['sfreq'])
        if X.shape[1:] != (64, 480) or not np.isclose([start, end, sfreq], [0.5, 3.5, 160]).all():
            raise ValueError(f'Unexpected shape/timing: {fn} {X.shape}')
        if channel_names is None:
            channel_names = ch
        if ch != channel_names:
            raise ValueError(f'Channel order differs: S{s:03d}')
        m = pd.read_csv(mfn)
        m = m[m['retained'].astype(bool)].reset_index(drop=True)
        if len(m) != len(X) or not np.array_equal(y, m['label'].to_numpy()):
            raise ValueError(f'Metadata/array mismatch: S{s:03d}')
        for run, cond in RUN_LABELS.items():
            loc = np.flatnonzero(m['run'].to_numpy() == run)
            if len(loc) == 0:
                raise ValueError(f'No R{run:02d} epochs in S{s:03d}')
            partition = 'train' if run in (3, 4) else 'val'
            xs[partition].append(X[loc])
            ys[partition].append(np.full(len(loc), cond, dtype=np.int64))
            for i in loc:
                rows[partition].append({'subject': f'S{s:03d}', 'run': run,
                                        'condition': 'execution' if cond == 0 else 'imagery',
                                        'hand': 'left' if int(y[i]) == 0 else 'right',
                                        'condition_label': cond, 'hand_label': int(y[i]),
                                        'annotation_index': int(m.iloc[i]['annotation_index']),
                                        'qc_flag': bool(m.iloc[i]['qc_flag'])})
    inds = [channel_names.index(c) for c in CENTRAL]
    # Retain physical signals in volts. Scaling/transforms are computed in training script.
    for p in ('train', 'val'):
        Xp = np.concatenate(xs[p], axis=0)[:, inds, :].astype(np.float32)
        yp = np.concatenate(ys[p], axis=0)
        df = pd.DataFrame(rows[p])
        if not np.isfinite(Xp).all() or len(df) != len(yp):
            raise ValueError(f'Invalid {p} data')
        np.savez_compressed(out / f'{p}.npz', X=Xp, y=yp,
                            channels=np.asarray(CENTRAL), sfreq=160, start=0.5, end=3.5)
        df.to_csv(out / f'{p}_metadata.csv', index=False)
        print(f'{p}: {Xp.shape}; execution/imagery: {np.bincount(yp, minlength=2).tolist()}; '
              f'runs={sorted(df.run.unique().tolist())}; QC flagged={int(df.qc_flag.sum())}')
    manifest = {'task': 'execution(0) vs imagery(1)', 'status': 'EXPLORATORY',
                'subjects': [f'S{s:03d}' for s in args.subjects],
                'train_runs': [3, 4], 'validation_runs': [7, 8],
                'reserved_runs_not_accessed': [11, 12], 'channels': CENTRAL,
                'window_s': [0.5, 3.5], 'bandpass_hz': [8, 30],
                'known_confound': 'Execution and imagery each occupy distinct run IDs. Held-out runs reduce recording-specific leakage but do not eliminate condition/run confounding.',
                'caution': 'QC flags are retained, not automatically rejected.'}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Saved condition data to: {out}')


if __name__ == '__main__':
    main()
