"""NEURO 240 | Next step: audit the rest-referenced spectral result.

Run from the neuro-nudge repository root:
    python -m src.audit_rest_referenced_results

Optional rigorous annotation check (reads the original EDF annotation headers):
    python -m src.audit_rest_referenced_results --verify-edf

Reads existing results. Does NOT retrain or modify any original experiment.
Writes new audit files under results/final_presentation/rest_referenced_spectral/audit_1p5s/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

DEFAULT_ROOT = Path('results/final_presentation/rest_referenced_spectral')
RUNS = {'R03', 'R04', 'R07', 'R08', 'R11', 'R12'}
EXPECTED_VAL = {f'S{i:03d}' for i in range(36, 43)}
EXPECTED_TRAIN = {f'S{i:03d}' for i in range(1, 36)}
EXPECTED_RESERVED = {f'S{i:03d}' for i in range(43, 51)}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_subject(value):
    text = str(value).strip().upper().removeprefix('S')
    return f'S{int(text):03d}'


def normalize_run(value):
    text = str(value).strip().upper().removeprefix('R')
    return f'R{int(text):02d}'


def normalize_ids(df):
    df = df.copy()
    df['subject'] = df.subject.map(normalize_subject)
    df['run'] = df.run.map(normalize_run)
    return df


def read_csv(path, required):
    ensure(path.is_file(), f'Missing input file: {path}')
    df = pd.read_csv(path)
    ensure(set(required).issubset(df.columns), f'{path.name}: missing {set(required)-set(df.columns)}')
    return normalize_ids(df) if {'subject', 'run'}.issubset(df.columns) else df


def check_edf_annotations(rest, n_examples=0):
    """Cross-check each manifest rest segment against EDF T0 and T1/T2 times.

    Reads the EDF headers/annotations only, not full EEG signals. This validates
    temporal placement but not the numerical task/rest spectral estimates.
    """
    import mne

    checked = 0
    for edf_path, subset in rest.groupby('edf_file', sort=True):
        path = Path(edf_path)
        ensure(path.is_file(), f'EDF not found: {path}')
        raw = mne.io.read_raw_edf(path, preload=False, verbose='ERROR')
        try:
            ann = raw.annotations
            desc = [str(x).strip().upper() for x in ann.description]
            onsets = np.asarray(ann.onset, dtype=float)
            durations = np.asarray(ann.duration, dtype=float)
            # Some annotations have zero duration, so treat T1/T2 event onsets as boundaries.
            other_onsets = onsets[[x in {'T1', 'T2'} for x in desc]]
            for row in subset.itertuples(index=False):
                idx = int(row.annotation_index)
                ensure(0 <= idx < len(ann), f'Bad annotation index in {path.name}: {idx}')
                ensure(desc[idx] == 'T0', f'Expected T0 at index {idx} in {path.name}')
                ensure(abs(onsets[idx]-float(row.rest_onset_s)) < 0.02,
                       f'Rest onset differs from EDF T0 in {path.name} index {idx}')
                # EDF/T0 duration can differ from inferred annotation extent: compare time bounds
                # against next T1/T2 event, which is a stricter exclusion for task periods.
                start = float(row.late_end_s)-float(row.window_seconds) if hasattr(row, 'window_seconds') else float(row.late_end_s)-1.5
                end = float(row.late_end_s)
                ensure(start >= float(row.rest_onset_s) - 0.01,
                       f'Late-rest window starts before T0 in {path.name} index {idx}')
                overlap = np.any((other_onsets >= start-1e-5) & (other_onsets < end+1e-5))
                ensure(not overlap, f'Late-rest window overlaps task event onset in {path.name} index {idx}')
                later_tasks = other_onsets[other_onsets >= float(row.rest_onset_s)-1e-5]
                if len(later_tasks):
                    ensure(end <= float(later_tasks.min()) - 0.01,
                           f'Late-rest window extends beyond next task event in {path.name} index {idx}')
                checked += 1
        finally:
            raw.close()
        if n_examples and checked >= n_examples:
            break
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT,
                   help='Root with rest_annotation_manifest.csv and classifier_1p5s folder')
    p.add_argument('--result-dir', type=Path, default=None,
                   help='Override classifier results directory')
    p.add_argument('--out-dir', type=Path, default=None,
                   help='Where to save NEW audit outputs; must be empty')
    p.add_argument('--verify-edf', action='store_true',
                   help='Also verify manifest windows against the original EDF annotations')
    p.add_argument('--bootstrap-reps', type=int, default=10000)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    ensure(args.bootstrap_reps >= 1000, 'Use at least 1000 bootstrap resamples')
    result_dir = args.result_dir or args.root / 'classifier_1p5s'
    out_dir = args.out_dir or args.root / 'audit_1p5s'
    ensure(not out_dir.exists() or not any(out_dir.iterdir()),
           f'Output folder is not empty; choose another --out-dir: {out_dir}')

    rest = read_csv(args.root / 'rest_annotation_manifest.csv',
                    ['subject','run','annotation_index','rest_onset_s','rest_end_s',
                     'late_start_s','late_end_s','late_duration_s','edf_file'])
    references = read_csv(result_dir / 'rest_reference_manifest.csv',
                          ['subject','run','n_rest_windows','window_seconds','source_edf'])
    absolute = read_csv(result_dir / 'matched_absolute_predictions.csv',
                        ['subject','run','condition_label','predicted_condition'])
    normalized = read_csv(result_dir / 'rest_referenced_predictions.csv',
                          ['subject','run','condition_label','predicted_condition'])
    summary = read_csv(result_dir / 'rest_referenced_model_summary.csv',
                       ['model','validation_balanced_accuracy'])
    config = json.loads((result_dir / 'rest_referenced_configuration.json').read_text(encoding='utf-8'))

    ensure(set(config['train_subjects']) == EXPECTED_TRAIN, 'Unexpected training participants')
    ensure(set(config['validation_subjects']) == EXPECTED_VAL, 'Unexpected validation participants')
    ensure(set(config['reserved_subjects_not_used']) == EXPECTED_RESERVED, 'Unexpected reserved participants')
    ensure(set(rest.subject) == EXPECTED_TRAIN | EXPECTED_VAL,
           'Rest manifest participant set differs from expected development cohort')
    ensure(set(references.subject) == EXPECTED_TRAIN | EXPECTED_VAL,
           'Reference manifest participant set differs from expected development cohort')
    ensure(set(rest.run) == RUNS and set(references.run) == RUNS,
           'Expected all six execution/imagery runs in rest references')
    ensure(not references.duplicated(['subject','run']).any(), 'Duplicate recording reference')
    ensure(set(zip(rest.subject,rest.run)) == set(zip(references.subject,references.run)),
           'Rest annotation and reference recording sets do not match')

    win = float(config['late_rest_window_seconds'])
    ensure(np.allclose(references.window_seconds.astype(float), win),
           'Reference windows do not match configuration')
    ensure(np.all(rest.late_duration_s.astype(float) >= win-1e-6),
           'Some manifest late-rest intervals are shorter than selected window')
    start = rest.late_end_s.astype(float) - win
    end = rest.late_end_s.astype(float)
    ensure(np.all(start >= rest.late_start_s.astype(float)-1e-6),
           'Chosen rest windows exceed permitted late rest range')
    ensure(np.all(end <= rest.rest_end_s.astype(float)+1e-6),
           'Chosen rest windows extend past rest annotation end')
    ensure(np.all(start >= rest.rest_onset_s.astype(float)-1e-6),
           'Chosen windows start before rest onset')
    counts = rest.groupby(['subject','run']).size().rename('count').reset_index()
    reference_counts = references.merge(counts, on=['subject','run'], validate='one_to_one')
    ensure((reference_counts['n_rest_windows'].astype(int) == reference_counts['count']).all(),
           'Reference window counts differ from inspection manifest')

    ensure(len(absolute) == len(normalized) == 630, 'Expected 630 matched validation trials')
    ensure(set(absolute.subject) == set(normalized.subject) == EXPECTED_VAL,
           'Unexpected validation participants in prediction files')
    ensure(set(absolute.run) == set(normalized.run) == RUNS,
           'Unexpected validation run IDs in prediction files')
    for df, name in [(absolute,'absolute'),(normalized,'rest_referenced')]:
        ensure(df.condition_label.isin([0,1]).all() and df.predicted_condition.isin([0,1]).all(),
               f'{name}: nonbinary labels/predictions')
        ensure(len(df) == 630, f'{name}: unexpected validation count')
        ensure(set(zip(df.subject,df.run)).issubset(set(zip(references.subject,references.run))),
               f'{name}: missing per-run references')
        ensure((df.groupby('subject').size() == 90).all(),
               f'{name}: unexpected number of trials per subject')
    # Rows are aligned by original validation metadata order; do not sort or merge
    # on subject/run, since each subject/run contains multiple individual trials.
    same = (absolute[['subject','run','condition_label']].reset_index(drop=True).equals(
            normalized[['subject','run','condition_label']].reset_index(drop=True)))
    ensure(same, 'Prediction files are not aligned trial-for-trial')
    if 'correct' in normalized:
        ensure(np.array_equal(normalized.correct.astype(int).to_numpy(),
                              (normalized.condition_label == normalized.predicted_condition).astype(int).to_numpy()),
               'Saved rest-referenced correct column is inconsistent')

    comparison = []
    by_subject = []
    for name, df in [('matched_absolute_mu_beta_logistic',absolute),
                     ('rest_referenced_mu_beta_logistic',normalized)]:
        truth = df.condition_label.to_numpy(dtype=int)
        pred = df.predicted_condition.to_numpy(dtype=int)
        ba = float(balanced_accuracy_score(truth,pred))
        reported = summary.loc[summary.model == name, 'validation_balanced_accuracy']
        ensure(len(reported) == 1, f'Expected one summary row for {name}')
        ensure(abs(ba-float(reported.iloc[0])) < 1e-9,
               f'Predictions do not reproduce reported accuracy for {name}')
        rec = recall_score(truth,pred,labels=[0,1],average=None)
        cm = confusion_matrix(truth,pred,labels=[0,1])
        comparison.append({'model':name,'pooled_balanced_accuracy_pct':100*ba,
                           'execution_recall_pct':100*rec[0],
                           'imagery_recall_pct':100*rec[1],
                           'TN_execution':int(cm[0,0]),'FP_imagery':int(cm[0,1]),
                           'FN_execution':int(cm[1,0]),'TP_imagery':int(cm[1,1]),
                           'n_trials':len(df),'n_subjects':df.subject.nunique()})
        for subject, group in df.groupby('subject',sort=True):
            b = balanced_accuracy_score(group.condition_label,group.predicted_condition)
            by_subject.append({'subject':subject,'model':name,'balanced_accuracy_pct':100*float(b),
                               'n_trials':len(group)})

    subject_df = pd.DataFrame(by_subject)
    pivot = subject_df.pivot(index='subject',columns='model',values='balanced_accuracy_pct').sort_index()
    differences = (pivot['rest_referenced_mu_beta_logistic'] -
                   pivot['matched_absolute_mu_beta_logistic']).to_numpy(dtype=float)
    ensure(len(differences) == 7, 'Expected 7 paired participants')
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0,len(differences),size=(args.bootstrap_reps,len(differences)))
    boot = differences[idx].mean(axis=1)
    lower, upper = np.quantile(boot,[0.025,0.975])
    paired = {'n_participants':len(differences),
              'mean_paired_difference_pp':float(differences.mean()),
              'ci_low_95_pp':float(lower),'ci_high_95_pp':float(upper),
              'bootstrap_reps':args.bootstrap_reps,'random_seed':args.seed,
              'participants_improved':int((differences>0).sum()),
              'participants_worsened':int((differences<0).sum()),
              'ci_includes_zero':bool(lower<=0<=upper)}
    edf_checked = check_edf_annotations(rest.assign(window_seconds=win)) if args.verify_edf else 0
    checks = {'prediction_alignment':'PASS','participant_split':'PASS',
              'rest_window_bounds':'PASS','reference_counts':'PASS',
              'reproduced_reported_balanced_accuracy':'PASS',
              'edf_annotation_crosscheck':'PASS' if args.verify_edf else 'NOT RUN (use --verify-edf)',
              'edf_annotation_windows_checked':edf_checked,
              'method_limitations':[
                  'Execution and imagery still correspond to different runs; run effects are not removed by this audit.',
                  'Validation-run rest is available to the rest-normalized classifier as unsupervised test-time calibration.',
                  'Rest and task EEG use different epoch lengths (1.5 s and 3 s).',
                  'This audit does not numerically reproduce filtered EEG or Welch band powers from raw EDF signals.',
                  'Confidence intervals resample participants, not individual trials.'
              ]}
    out_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(comparison).to_csv(out_dir/'model_metrics_verified.csv',index=False)
    subject_df.to_csv(out_dir/'participant_balanced_accuracy_verified.csv',index=False)
    pd.DataFrame([paired]).to_csv(out_dir/'paired_bootstrap_verified.csv',index=False)
    with (out_dir/'audit_report.json').open('w',encoding='utf-8') as f:
        json.dump(checks,f,indent=2)
    print('\nNEURO 240 — REST-REFERENCED SPECTRAL AUDIT')
    for row in comparison:
        print(f"  {row['model']}: {row['pooled_balanced_accuracy_pct']:.2f}% BA")
    print(f"  Paired participant difference: {paired['mean_paired_difference_pp']:+.2f} pp")
    print(f"  95% participant-bootstrap CI: [{lower:.2f}, {upper:.2f}] pp")
    print(f"  Improved: {paired['participants_improved']}/7 participants")
    print(f"  EDF check: {'PASS' if args.verify_edf else 'not run (optional --verify-edf)'}")
    print(f'  New audit outputs saved in: {out_dir}')
    print('  No previous experiment outputs were changed.')


if __name__ == '__main__':
    main()
