"""Stage 15: controlled run-pair split from the EXISTING development cohort.

S001-S028 TRAIN: ME R03/R07, MI R04/R08.
S029-S035 VALIDATE: ME R03/R07, MI R04/R08 (different people).
S036-S042 EVALUATE: ME R11, MI R12 (new run PAIR AND people).
S043-S050 RESERVED: no files accessed.

Important: ME and MI remain confounded with run type, so this is a
run-PAIR generalization control, not causal identification of imagery.

Run: python -m src.build_run_pair_control --source-dir outputs_condition_subject_50 --output-dir outputs_condition_runpair_50
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_SUBJECTS = {f'S{i:03d}' for i in range(1, 29)}
VAL_SUBJECTS = {f'S{i:03d}' for i in range(29, 36)}
EVAL_SUBJECTS = {f'S{i:03d}' for i in range(36, 43)}
RESERVED = {f'S{i:03d}' for i in range(43, 51)}
TRAIN_RUNS = {3, 4, 7, 8}
VALID_RUNS = {11, 12}
RUN_LABEL = {3: 0, 4: 1, 7: 0, 8: 1, 11: 0, 12: 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-dir', type=Path, default=Path('outputs_condition_subject_50'))
    ap.add_argument('--output-dir', type=Path, default=Path('outputs_condition_runpair_50'))
    args = ap.parse_args()
    src, out = args.source_dir.resolve(), args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    if src == out or src in out.parents:
        raise ValueError('Output must be outside source directory')

    source_manifest = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
    if set(source_manifest['train_subjects']) != (TRAIN_SUBJECTS | VAL_SUBJECTS) or set(source_manifest['validation_subjects']) != EVAL_SUBJECTS:
        raise ValueError('Unexpected subject split in source manifest')
    if set(source_manifest['RESERVED_test_subjects_not_read']) != RESERVED:
        raise ValueError('Reserved-subject manifest differs; stop')

    outputs = {}
    channel_reference = None
    for split, subjects, kept_runs, source_split in [('train', TRAIN_SUBJECTS, TRAIN_RUNS, 'train'), ('val', VAL_SUBJECTS, TRAIN_RUNS, 'train'), ('eval', EVAL_SUBJECTS, VALID_RUNS, 'val')]:
        with np.load(src / f'{source_split}.npz', allow_pickle=False) as z:
            X, y, channels = z['X'], z['y'].astype(int), z['channels'].astype(str)
            sfreq, start, end = float(z['sfreq']), float(z['start']), float(z['end'])
        meta = pd.read_csv(src / f'{source_split}_metadata.csv')
        if X.ndim != 3 or X.shape[1:] != (15, 480) or len(X) != len(y) or len(y) != len(meta):
            raise ValueError(f'{split}: EEG/metadata mismatch')
        if not np.isfinite(X).all():
            raise ValueError(f'{split}: invalid samples')
        if (sfreq, start, end) != (160., .5, 3.5):
            raise ValueError(f'{split}: incorrect acquisition parameters')
        if channel_reference is None:
            channel_reference = channels
        elif not np.array_equal(channel_reference, channels):
            raise ValueError('Channel mismatch across splits')
        if set(meta.subject) != (TRAIN_SUBJECTS | VAL_SUBJECTS if source_split == 'train' else EVAL_SUBJECTS):
            raise ValueError(f'{split}: wrong source subjects')
        if not np.array_equal(y, meta.condition_label.to_numpy(dtype=int)):
            raise ValueError(f'{split}: label ordering mismatch')
        if not all(int(r) in RUN_LABEL and RUN_LABEL[int(r)] == int(v) for r,v in zip(meta.run, y)):
            raise ValueError(f'{split}: run/condition mapping mismatch')
        if set(meta.run.astype(int)) != set(RUN_LABEL):
            raise ValueError(f'{split}: expected all 6 run IDs in source')
        if not {'subject', 'run', 'annotation_index', 'qc_flag', 'condition_label'}.issubset(meta.columns):
            raise ValueError('Missing provenance/QC fields')
        if meta[['subject', 'run', 'annotation_index']].duplicated().any():
            raise ValueError('Duplicate source epoch detected')
        keep = (meta.run.astype(int).isin(kept_runs) & meta.subject.isin(subjects)).to_numpy()
        Xm, ym, mm = X[keep].copy(), y[keep].copy(), meta.loc[keep].reset_index(drop=True).copy()
        if set(mm.subject) != subjects or set(mm.run.astype(int)) != kept_runs:
            raise ValueError(f'{split}: incomplete run-pair split')
        if set(np.unique(ym)) != {0, 1}:
            raise ValueError(f'{split}: lost a class')
        for s,g in mm.groupby('subject'):
            if set(g.run.astype(int)) != kept_runs:
                raise ValueError(f'{s}: missing runs')
            if set(g.condition_label.astype(int)) != {0,1}:
                raise ValueError(f'{s}: missing condition')
        outputs[split] = (Xm, ym, mm)
        print(f'{split}: X={Xm.shape}, classes={np.bincount(ym,minlength=2).tolist()}, '
              f'subjects={mm.subject.nunique()}, runs={sorted(kept_runs)}')
    for a,b in [('train','val'),('train','eval'),('val','eval')]:
        if set(outputs[a][2].subject) & set(outputs[b][2].subject):
            raise ValueError(f'Participant leakage between {a} and {b}')
    ids_train = set(zip(outputs['train'][2].subject, outputs['train'][2].run, outputs['train'][2].annotation_index))
    ids_val = set(zip(outputs['val'][2].subject, outputs['val'][2].run, outputs['val'][2].annotation_index))
    if ids_train & ids_val:
        raise ValueError('Trial overlap')
    if TRAIN_RUNS & VALID_RUNS:
        raise ValueError('Run ID overlap')

    out.mkdir(parents=True, exist_ok=False)
    for split, (X, y, meta) in outputs.items():
        np.savez_compressed(out / f'{split}.npz', X=X, y=y, channels=channel_reference,
                            sfreq=160., start=.5, end=3.5)
        meta.to_csv(out / f'{split}_metadata.csv', index=False)
    manifest = {
        'protocol': 'train/validation separated by participant; exploratory run-pair evaluation on additional people',
        'task': 'execution (0) versus imagery (1)',
        'train_subjects': sorted(TRAIN_SUBJECTS), 'validation_subjects': sorted(VAL_SUBJECTS), 'evaluation_subjects': sorted(EVAL_SUBJECTS),
        'reserved_subjects_not_read': sorted(RESERVED),
        'train_runs': sorted(TRAIN_RUNS), 'validation_runs': sorted(TRAIN_RUNS), 'evaluation_runs': sorted(VALID_RUNS),
        'channels': channel_reference.tolist(), 'sampling_frequency_hz': 160,
        'epoch_window_seconds': [0.5, 3.5], 'bandpass_hz': [8, 30],
        'limitation': 'Execution and imagery remain intrinsically associated with distinct run IDs. Generalization to a novel paired run is not causal separation of condition and run.',
        'reporting': 'Model selection uses only S029-S035 R03/R04/R07/R08. S036-S042 R11/R12 is used only for evaluation AFTER model selection. This is exploratory because S036-S042 have appeared in prior development, though these recordings were not used to select this run-pair checkpoint.',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Created', out)
    print('NO files from S043-S050 were accessed.')

if __name__ == '__main__':
    main()
