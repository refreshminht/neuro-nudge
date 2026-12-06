"""Build a rest-only dataset for the recording-run control.

For execution runs R03/R07 and imagery runs R04/R08, extracts one 3-second
epoch from each rest period (annotation T0), using the same preprocessing as
the task epochs (8-30 Hz band-pass on the continuous recording, 160 Hz,
15 sensorimotor channels).

Only the LATER part of each rest period is used: the epoch is the final 3 s
of the rest interval, so at least 1 s after the preceding movement or
imagery has ended is skipped. This avoids the post-movement beta rebound and
other transition effects.

Participants S001-S042 only (S001-S035 training, S036-S042 validation).
S043-S050 are reserved for final testing and are never read.

Run:  python -m src.build_rest_run_dataset --data-dir data/files --output-dir outputs_rest_runs_50
"""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.datasets import eegbci

CENTRAL_CHANNELS = ['FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4']
RUNS = {3: 'execution', 7: 'execution', 4: 'imagery', 8: 'imagery'}
TRAIN_IDS, VAL_IDS = range(1, 36), range(36, 43)
EPOCH_SECONDS, MIN_SKIP_SECONDS, SFREQ = 3.0, 1.0, 160


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('data/files'))
    p.add_argument('--output-dir', type=Path, default=Path('outputs_rest_runs_50'))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n_samples = int(EPOCH_SECONDS * SFREQ)

    epochs, rows = [], []
    for subject in list(TRAIN_IDS) + list(VAL_IDS):
        name = f'S{subject:03d}'
        for run, run_condition in RUNS.items():
            raw = mne.io.read_raw_edf(args.data_dir / name / f'{name}R{run:02d}.edf', preload=True, verbose=False)
            eegbci.standardize(raw)
            raw.pick(CENTRAL_CHANNELS)                      # also puts channels in this order
            assert raw.ch_names == CENTRAL_CHANNELS and abs(raw.info['sfreq'] - SFREQ) < 0.01
            raw.filter(8.0, 30.0, verbose=False)            # same filter as the task epochs
            data = raw.get_data().astype(np.float32)
            rest_index = 0
            for ann in raw.annotations:
                if ann['description'] != 'T0':
                    continue
                onset, duration = float(ann['onset']), float(ann['duration'])
                start_time = onset + duration - EPOCH_SECONDS     # final 3 s of the rest period
                start = round(start_time * SFREQ)
                keep = (start_time - onset >= MIN_SKIP_SECONDS - 1e-6) and start >= 0 and start + n_samples <= data.shape[1]
                x = data[:, start:start + n_samples] if keep else None
                if keep and not np.isfinite(x).all():
                    keep = False
                rows.append({'subject': name, 'split': 'train' if subject in TRAIN_IDS else 'val', 'run': run,
                             'run_condition': run_condition, 'rest_index': rest_index, 'rest_onset_s': onset,
                             'rest_duration_s': duration, 'epoch_start_s': start_time,
                             'skipped_after_onset_s': start_time - onset, 'retained': bool(keep)})
                if keep:
                    epochs.append(x)
                rest_index += 1
        print(name, 'done', flush=True)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.output_dir / 'rest_epoch_manifest.csv', index=False)
    kept = manifest[manifest['retained']].reset_index(drop=True)
    X = np.stack(epochs)
    assert len(X) == len(kept) and X.shape[1:] == (len(CENTRAL_CHANNELS), n_samples)
    np.savez_compressed(args.output_dir / 'rest_epochs.npz', X=X, subject=kept['subject'].to_numpy().astype(str),
                        run=kept['run'].to_numpy(), split=kept['split'].to_numpy().astype(str))
    config = {'participants': 'S001-S042', 'train': 'S001-S035', 'validation': 'S036-S042',
              'reserved_unused': 'S043-S050', 'runs': {str(k): v for k, v in RUNS.items()},
              'annotation': 'T0 (rest)', 'epoch': 'final 3 s of each rest period',
              'minimum_skip_after_rest_onset_s': MIN_SKIP_SECONDS, 'sfreq': SFREQ, 'filter_hz': [8, 30],
              'channels': CENTRAL_CHANNELS, 'units': 'volts', 'n_epochs': int(len(X))}
    (args.output_dir / 'rest_run_configuration.json').write_text(json.dumps(config, indent=2))

    counts = kept.groupby(['subject', 'run']).size().unstack()
    print('epochs', X.shape, '| rest periods found', len(manifest), '| retained', len(kept))
    print('rest duration (s): min %.2f median %.2f max %.2f' % (manifest['rest_duration_s'].min(),
          manifest['rest_duration_s'].median(), manifest['rest_duration_s'].max()))
    print('skipped after rest onset (s), retained: min %.2f median %.2f' % (kept['skipped_after_onset_s'].min(),
          kept['skipped_after_onset_s'].median()))
    print('epochs per participant and run: min', int(counts.min().min()), 'max', int(counts.max().max()))
    print(counts.describe().loc[['min', 'max']].to_string())


if __name__ == '__main__':
    main()
