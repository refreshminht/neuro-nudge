"""NEURO 240: execution-vs-imagery development splits by participant.

Train: S001-S035, all six relevant runs R03/R04/R07/R08/R11/R12.
Validate: S036-S042, same runs but entirely different participants.
Reserve: S043-S050; NEVER loaded by this script.

This is cross-PARTICIPANT validation, not run-held-out validation.
Condition remains confounded with recording type/run (odd execution, even imagery);
any apparent decoding is NOT proof of neural condition differences.

Run from neuro-nudge root:
 python -m src.build_condition_subject_holdout --source-dir outputs_3s_50 --output-dir outputs_condition_subject_50
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

CENTRAL = ["FC3", "FC1", "FCz", "FC2", "FC4",
           "C3", "C1", "Cz", "C2", "C4",
           "CP3", "CP1", "CPz", "CP2", "CP4"]
RUN_CONDITION = {3: 0, 4: 1, 7: 0, 8: 1, 11: 0, 12: 1}
TRAIN_IDS = tuple(range(1, 36))
VAL_IDS = tuple(range(36, 43))
RESERVED_IDS = tuple(range(43, 51))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-dir', type=Path, default=Path('outputs_3s_50'))
    ap.add_argument('--output-dir', type=Path, default=Path('outputs_condition_subject_50'))
    args = ap.parse_args()
    src = args.source_dir.resolve()
    out = args.output_dir.resolve()
    if not src.is_dir():
        raise FileNotFoundError(f'Source folder missing: {src}')
    if src == out or src in out.parents:
        raise ValueError('Choose a separate output folder, not inside the source.')
    if out.exists():
        raise FileExistsError(f'Output exists: {out}. Use a new folder to prevent accidental overwrite.')

    data = {'train': {'X': [], 'y': [], 'metadata': []},
            'val': {'X': [], 'y': [], 'metadata': []}}
    expected_channels = None
    used_epoch_ids = set()
    for split, ids in [('train', TRAIN_IDS), ('val', VAL_IDS)]:
        for subject_number in ids:
            subject = f'S{subject_number:03d}'
            with np.load(src / f'{subject}_epochs.npz', allow_pickle=False) as z:
                X = z['X']
                hand_y = z['y']
                channels = [str(c) for c in z['channels'].tolist()]
                sfreq = float(z['sfreq'])
                start, end = float(z['start']), float(z['end'])
            meta = pd.read_csv(src / f'{subject}_metadata.csv')
            if 'retained' not in meta or 'annotation_index' not in meta:
                raise ValueError(f'{subject}: missing required metadata columns')
            # Match ordering of saved epochs: preprocessor keeps only retained rows.
            meta = meta.loc[meta['retained'].astype(bool)].reset_index(drop=True)
            if X.ndim != 3 or X.shape[1:] != (64, 480) or len(X) != len(meta):
                raise ValueError(f'{subject}: mismatch in array shape or retained metadata')
            if not np.array_equal(hand_y, meta['label'].to_numpy(dtype=int)):
                raise ValueError(f'{subject}: hand labels are not aligned to metadata')
            if not (meta['subject'].astype(str) == subject).all():
                raise ValueError(f'{subject}: incorrect subject identifiers')
            if not np.isclose([sfreq, start, end], [160, .5, 3.5]).all():
                raise ValueError(f'{subject}: unexpected sampling or epoch parameters')
            if not np.isfinite(X).all():
                raise ValueError(f'{subject}: nonfinite EEG samples')
            if expected_channels is None:
                expected_channels = channels
                selected_channel_indices = [channels.index(c) for c in CENTRAL]
            elif channels != expected_channels:
                raise ValueError(f'{subject}: inconsistent channel ordering')
            if set(meta['run'].astype(int).unique()) != set(RUN_CONDITION):
                raise ValueError(f'{subject}: expected each of the six movement runs')

            # Use all six runs from DEVELOPMENT participants; no reserved subject opened.
            keep = np.flatnonzero(meta['run'].isin(RUN_CONDITION).to_numpy())
            selected = meta.iloc[keep].copy().reset_index(drop=True)
            y_condition = selected['run'].astype(int).map(RUN_CONDITION).to_numpy(dtype=np.int64)
            selected['condition_label'] = y_condition
            selected['hand_label'] = hand_y[keep]
            selected['hand'] = np.where(hand_y[keep] == 0, 'left', 'right')
            for record in selected.itertuples(index=False):
                key = (subject, int(record.run), int(record.annotation_index))
                if key in used_epoch_ids:
                    raise ValueError(f'Duplicate epoch provenance: {key}')
                used_epoch_ids.add(key)
            data[split]['X'].append(X[keep][:, selected_channel_indices, :].astype(np.float32))
            data[split]['y'].append(y_condition)
            data[split]['metadata'].append(selected)

    outputs = {}
    for split, ids in [('train', TRAIN_IDS), ('val', VAL_IDS)]:
        X = np.concatenate(data[split]['X'], axis=0)
        y = np.concatenate(data[split]['y'], axis=0)
        meta = pd.concat(data[split]['metadata'], ignore_index=True)
        if X.shape != (len(y), 15, 480) or len(meta) != len(y):
            raise ValueError(f'{split}: shape inconsistency')
        if set(meta['subject'].unique()) != {f'S{i:03d}' for i in ids}:
            raise ValueError(f'{split}: missing or unexpected participants')
        if not np.isfinite(X).all() or not set(np.unique(y)) == {0, 1}:
            raise ValueError(f'{split}: invalid data/labels')
        outputs[split] = (X, y, meta)

    train_people = set(outputs['train'][2]['subject'])
    val_people = set(outputs['val'][2]['subject'])
    heldout_people = {f'S{i:03d}' for i in RESERVED_IDS}
    if train_people & val_people or (train_people | val_people) & heldout_people:
        raise ValueError('Participant leakage between partitions')

    # Only after all checks have passed do we create the output directory.
    out.mkdir(parents=True, exist_ok=False)
    for split, (X, y, meta) in outputs.items():
        np.savez_compressed(out / f'{split}.npz', X=X, y=y,
                            channels=np.array(CENTRAL), sfreq=160.0,
                            start=0.5, end=3.5)
        meta.to_csv(out / f'{split}_metadata.csv', index=False)
        count = np.bincount(y, minlength=2)
        print(f'{split}: {X.shape}, execution/imagery={count.tolist()}, '
              f'participants={meta.subject.nunique()}, QC flagged={int(meta.qc_flag.sum())}')

    manifest = {
        'task': 'execution (0) vs imagery (1)',
        'protocol': 'cross-participant development validation; all three runs per condition',
        'train_subjects': sorted(train_people), 'validation_subjects': sorted(val_people),
        'RESERVED_test_subjects_not_read': sorted(heldout_people),
        'execution_runs': [3, 7, 11], 'imagery_runs': [4, 8, 12],
        'channels': CENTRAL, 'bandpass_hz': [8, 30],
        'epoch_window_seconds': [0.5, 3.5], 'sampling_frequency_hz': 160,
        'input_units': 'volts; unstandardized',
        'normalization_policy': 'fit transformations on train only within model scripts',
        'limitation': 'condition is intrinsically confounded with run family; results cannot prove neural mechanism',
        'prior_work': 'S001-S020 were already explored; S036-S042 have not been used in prior experiments in this conversation',
        'test_policy': 'No reserved participant files were opened or evaluated by this script',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Created: {out}')
    print('S043–S050 RESERVED for the final held-out test; no files from these participants were read.')


if __name__ == '__main__':
    main()
