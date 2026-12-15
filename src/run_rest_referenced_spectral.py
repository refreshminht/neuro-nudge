"""NEURO 240: Rest-referenced mu/beta logistic baseline (exploratory validation).

Run from neuro-nudge repository root:
    python -m src.run_rest_referenced_spectral

Requires the inspected manifest from src.inspect_rest_annotations, the original
PhysioNet EDFs, and outputs_condition_subject_50 train/val NPZ + metadata.

Uses late 1.5 s T0 windows; extracts a *run-level* rest reference from all
available windows. Rest data from a validation run are used as unsupervised
run-specific calibration: disclose that fact when reporting performance.

Does not touch S043-S050. Writes only into a new output directory and refuses
an already populated directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHANNELS = ["FC3", "FC1", "FCz", "FC2", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]
RUNS = {"R03", "R04", "R07", "R08", "R11", "R12"}
SFREQ = 160.0
WINDOW_SECONDS = 1.5
EPS = 1e-20


def fail(message):
    raise ValueError(message)


def normalize_run(value):
    txt = str(value).strip().upper()
    return f"R{int(txt.removeprefix('R')):02d}"


def normalize_subject(value):
    txt = str(value).strip().upper()
    return f"S{int(txt.removeprefix('S')):03d}"


def band_power(arr):
    """Welch PSD, matching estimator settings for rest and task (V^2)."""
    freqs, psd = welch(arr, fs=SFREQ, axis=-1, nperseg=160, noverlap=80,
                       nfft=256, detrend='constant', scaling='density')
    bands = {}
    for name, lo, hi in [('mu', 8, 13), ('beta', 13, 30)]:
        mask = (freqs >= lo) & (freqs <= hi)
        bands[name] = trapezoid(psd[..., mask], x=freqs[mask], axis=-1)
    return bands


def read_split(root, split, expected):
    with np.load(root / f'{split}.npz', allow_pickle=False) as z:
        X, y = z['X'], z['y'].astype(int)
    meta = pd.read_csv(root / f'{split}_metadata.csv')
    needed = {'subject', 'run', 'condition_label'}
    if not needed.issubset(meta.columns):
        fail(f'{split} metadata missing columns {needed-set(meta.columns)}')
    meta = meta.copy()
    meta['subject'] = meta['subject'].map(normalize_subject)
    meta['run'] = meta['run'].map(normalize_run)
    if X.ndim != 3 or X.shape[1:] != (15, 480):
        fail(f'Wrong {split} data shape: {X.shape}')
    if len(X) != len(y) or len(y) != len(meta):
        fail(f'{split}: array/metadata row mismatch')
    if not np.array_equal(y, meta['condition_label'].to_numpy(dtype=int)):
        fail(f'{split}: label/metadata mismatch')
    if set(meta.subject) != expected:
        fail(f'{split}: unexpected subjects: {sorted(set(meta.subject)^expected)}')
    if set(meta.run) != RUNS:
        fail(f'{split}: unexpected recording runs: {sorted(set(meta.run))}')
    if not np.isfinite(X).all():
        fail(f'{split}: EEG contains nonfinite samples')
    if not set(np.unique(y)) == {0, 1}:
        fail(f'{split}: both classes must be present')
    return X, y, meta


def extract_rest_reference(rows, edf_file):
    """Load/filter a full recording once, then average late-rest PSD powers."""
    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose='ERROR')
    try:
        if not np.isclose(raw.info['sfreq'], SFREQ):
            fail(f'Unexpected sample rate in {edf_file}: {raw.info["sfreq"]}')
        # EDF channel labels can carry a trailing dot; normalize name only for lookup.
        actual = {ch.upper().strip().rstrip('.'): ch for ch in raw.ch_names}
        missing = [ch for ch in CHANNELS if ch.upper() not in actual]
        if missing:
            fail(f'Missing channels {missing} in {edf_file.name}. Available: {raw.ch_names[:20]}')
        picks = [actual[ch.upper()] for ch in CHANNELS]
        raw.pick(picks)
        # Filtering continuous EEG avoids edge artifacts from filtering short rest epochs.
        raw.filter(8., 30., method='fir', phase='zero', verbose='ERROR')
        eeg = raw.get_data()  # [15, samples], volts
        window_n = int(round(WINDOW_SECONDS * SFREQ))
        windows = []
        for row in rows.itertuples(index=False):
            # Manifest times are relative to each EDF recording start.
            end_sample = int(np.floor(float(row.late_end_s) * SFREQ))
            start_sample = end_sample - window_n
            allowed_start = int(np.ceil(float(row.late_start_s) * SFREQ))
            if start_sample < allowed_start or end_sample > eeg.shape[1]:
                fail(f'Not enough late-rest samples in {edf_file.name}, annotation {row.annotation_index}')
            window = eeg[:, start_sample:end_sample]
            if window.shape != (15, window_n) or not np.isfinite(window).all():
                fail(f'Invalid rest window in {edf_file.name}')
            windows.append(window)
        if not windows:
            fail(f'No rest windows for {edf_file.name}')
        powers = band_power(np.stack(windows))  # [rest intervals, 15]
        reference = {band: values.mean(axis=0) for band, values in powers.items()}
        return reference, len(windows)
    finally:
        raw.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('outputs_condition_subject_50'))
    p.add_argument('--rest-manifest', type=Path,
                   default=Path('results/final_presentation/rest_referenced_spectral/rest_annotation_manifest.csv'))
    p.add_argument('--out-dir', type=Path,
                   default=Path('results/final_presentation/rest_referenced_spectral/classifier_1p5s'))
    args = p.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f'Output directory already contains files: {args.out_dir}')
    manifest = json.loads((args.data_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != 'cross-participant development validation; all three runs per condition':
        fail('Unexpected processed dataset protocol')
    expected_train = {f'S{i:03d}' for i in range(1,36)}
    expected_val = {f'S{i:03d}' for i in range(36,43)}
    expected_reserved = {f'S{i:03d}' for i in range(43,51)}
    for key, expected in [('train_subjects',expected_train), ('validation_subjects',expected_val),
                          ('RESERVED_test_subjects_not_read',expected_reserved)]:
        observed = {normalize_subject(v) for v in manifest[key]}
        if observed != expected:
            fail(f'Manifest has unexpected {key}: {sorted(observed^expected)}')
    Xtr, ytr, mtr = read_split(args.data_dir, 'train', expected_train)
    Xva, yva, mva = read_split(args.data_dir, 'val', expected_val)
    rest = pd.read_csv(args.rest_manifest)
    required = {'subject','run','late_start_s','late_end_s','late_duration_s','edf_file','annotation_index'}
    if not required.issubset(rest):
        fail(f'Rest manifest missing: {required-set(rest.columns)}')
    rest['subject'] = rest.subject.map(normalize_subject)
    rest['run'] = rest.run.map(normalize_run)
    rest = rest[rest.subject.isin(expected_train|expected_val) & rest.run.isin(RUNS)].copy()
    if (rest.late_duration_s < WINDOW_SECONDS).any():
        fail('At least one late rest interval is shorter than 1.5 seconds')
    expected_pairs = set(zip(pd.concat([mtr.subject,mva.subject]), pd.concat([mtr.run,mva.run])))
    actual_pairs = set(zip(rest.subject,rest.run))
    if not expected_pairs.issubset(actual_pairs):
        fail(f'Missing rest recordings: {sorted(expected_pairs-actual_pairs)[:10]}')
    if any(not Path(f).is_file() for f in rest.edf_file.unique()):
        missing = [f for f in rest.edf_file.unique() if not Path(f).is_file()]
        fail(f'EDF files not accessible. Example: {missing[0]}')

    print(f'Loaded train={Xtr.shape}, validation={Xva.shape}; processing {len(expected_pairs)} EDF recordings',flush=True)
    references = {}
    reference_rows = []
    for idx, ((subject,run), grp) in enumerate(rest.groupby(['subject','run'],sort=True), 1):
        if (subject,run) not in expected_pairs:
            continue
        files = grp.edf_file.unique()
        if len(files) != 1:
            fail(f'Multiple EDF paths for {subject} {run}')
        power, n = extract_rest_reference(grp, Path(files[0]))
        references[(subject,run)] = power
        reference_rows.append({'subject':subject, 'run':run, 'n_rest_windows':n,
                               'window_seconds':WINDOW_SECONDS, 'source_edf':files[0]})
        if idx % 20 == 0 or idx == len(expected_pairs):
            print(f'Processed {idx}/{len(expected_pairs)} recording references',flush=True)

    def make_features(X, meta):
        # Same Welch power-estimator configuration on 3-s task and 1.5-s rest.
        task = band_power(X)
        feats = []
        for band in ['mu','beta']:
            ref = np.stack([references[(s,r)][band] for s,r in zip(meta.subject,meta.run)])
            feats.append(10.*np.log10(np.maximum(task[band],EPS)/np.maximum(ref,EPS)))
        output = np.concatenate(feats,axis=1)  # 30 features
        if output.shape != (len(X),30) or not np.isfinite(output).all():
            fail('Feature output invalid')
        absolute_output = np.concatenate([
            10.*np.log10(np.maximum(task[band],EPS)) for band in ['mu','beta']
        ], axis=1)
        return output, absolute_output

    print('Calculating matched task/rest spectral powers...',flush=True)
    Ftr, Atr = make_features(Xtr,mtr)
    Fva, Ava = make_features(Xva,mva)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.,solver='lbfgs',max_iter=2000))
    clf.fit(Ftr,ytr)
    pred = clf.predict(Fva)
    absolute_clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.,solver='lbfgs',max_iter=2000))
    absolute_clf.fit(Atr, ytr)
    absolute_pred = absolute_clf.predict(Ava)
    absolute_ba = balanced_accuracy_score(yva, absolute_pred)
    pooled_ba = balanced_accuracy_score(yva,pred)
    cm = confusion_matrix(yva,pred,labels=[0,1])
    class_recalls = recall_score(yva,pred,labels=[0,1],average=None)
    result = mva[['subject','run','condition_label']].copy()
    result['predicted_condition'] = pred
    result['correct'] = (result.condition_label==result.predicted_condition).astype(int)
    per_participant = []
    for subject,g in result.groupby('subject',sort=True):
        per_participant.append({'subject':subject,'n_trials':len(g),
            'balanced_accuracy':balanced_accuracy_score(g.condition_label,g.predicted_condition)})
    participant_df = pd.DataFrame(per_participant)

    args.out_dir.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.out_dir/'rest_referenced_predictions.csv',index=False)
    absolute_results = mva[['subject','run','condition_label']].copy()
    absolute_results['predicted_condition'] = absolute_pred
    absolute_results.to_csv(args.out_dir/'matched_absolute_predictions.csv', index=False)
    participant_df.to_csv(args.out_dir/'rest_referenced_participant_ba.csv',index=False)
    pd.DataFrame(reference_rows).to_csv(args.out_dir/'rest_reference_manifest.csv',index=False)
    summary_rows = [
        {'model':'matched_absolute_mu_beta_logistic','validation_balanced_accuracy':absolute_ba,
         'execution_recall':float(recall_score(yva,absolute_pred,labels=[0,1],average=None)[0]),
         'imagery_recall':float(recall_score(yva,absolute_pred,labels=[0,1],average=None)[1]),
         'n_validation':len(yva),'n_features':Ava.shape[1]},
        {'model':'rest_referenced_mu_beta_logistic', 'validation_balanced_accuracy':pooled_ba,
         'execution_recall':float(class_recalls[0]),'imagery_recall':float(class_recalls[1]),
         'n_validation':len(yva),'n_features':Fva.shape[1]},
    ]
    pd.DataFrame(summary_rows).to_csv(args.out_dir/'rest_referenced_model_summary.csv',index=False)
    fig, ax = plt.subplots(figsize=(6.2,4.5))
    values = [100*absolute_ba, 100*pooled_ba]
    bars = ax.bar(['Absolute mu/beta', 'Rest-referenced mu/beta'],values,
                  color=['0.75','0.3'],edgecolor='black',width=0.6)
    ax.axhline(50,color='0.3',linestyle='--',linewidth=1)
    ax.set_ylim(0,max(70, max(values)+8))
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('Matched spectral estimator: execution vs imagery')
    for bar,val in zip(bars,values):
        ax.text(bar.get_x()+bar.get_width()/2,val+1,f'{val:.2f}%',ha='center')
    fig.tight_layout()
    fig.savefig(args.out_dir/'rest_referenced_comparison.png',dpi=300)
    fig.savefig(args.out_dir/'rest_referenced_comparison.pdf')
    plt.close(fig)
    config = {'research_status':'exploratory validation, not reserved final test',
        'train_subjects':sorted(expected_train),'validation_subjects':sorted(expected_val),
        'reserved_subjects_not_used':sorted(expected_reserved), 'channel_order':CHANNELS,
        'sampling_frequency_hz':SFREQ,'task_epoch_seconds':[0.5,3.5],
        'late_rest_window_seconds':WINDOW_SECONDS,
        'rest_selection':'last 1.5 s ending 0.2 s before annotated rest end, from inspected manifest',
        'rest_reference':'arithmetic mean band power over late rest windows within each subject/run',
        'spectral_estimation':'Welch scipy.signal.welch fs=160, nperseg=160, noverlap=80, nfft=256, detrend=constant; trapezoid integration',
        'bands_hz':{'mu':[8,13],'beta':[13,30]},
        'features':'10*log10(task_band_power/rest_band_power), 30 features',
        'classifier':'StandardScaler (training only) + LogisticRegression(C=1, solver=lbfgs,max_iter=2000)',
        'important_limitation':'Validation-run rest used for unsupervised run-specific test-time calibration. A matched absolute-power classifier is trained here using the identical Welch estimator; historical reported 55.87% may differ.',
        'confound':'task condition remains tied to recording run',
        'confusion_matrix_rows_true_columns_predicted':cm.tolist()}
    (args.out_dir/'rest_referenced_configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Matched absolute baseline BA: {100*absolute_ba:.2f}%')
    print(f'Rest-referenced baseline BA: {100*pooled_ba:.2f}%')
    print(f'Execution recall: {100*class_recalls[0]:.2f}%; imagery recall: {100*class_recalls[1]:.2f}%')
    print(f'Confusion matrix (execution=0, imagery=1):\n{cm}')
    print(f'Saved to: {args.out_dir}')
    print('CAUTION: matched absolute baseline here may differ from previously reported 55.87% because PSD settings differ.')

if __name__ == '__main__':
    main()
