"""Stage 13: preregistered-style, matched spectral baselines for ME vs MI.

Run from neuro-nudge repository root:
python -m src.run_matched_spectral_baselines --data-dir outputs_condition_subject_50 --cnn-dir results/condition_cnn_subject_50 --out-dir results/condition_spectral_subject_50

Uses only already-defined S001-S035 training and S036-S042 validation.
Does not read S043-S050 test subjects. No tuning on validation outcomes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
EPS = 1e-20  # PSD-integrated powers are in V^2; avoids log(0)
PRIMARY_BANDS = {'mu_8_13': (8.0, 13.0), 'beta_13_30': (13.0, 30.0)}
SHAPE_BANDS = {'8_12': (8., 12.), '12_16': (12., 16.), '16_22': (16., 22.), '22_30': (22., 30.)}
MODES = ('absolute_log_power', 'relative_mu_beta', 'relative_spectral_shape')


def fail(msg: str):
    raise ValueError(msg)


def read_dataset(folder: Path, name: str, expected_subjects: list[str]):
    path = folder / f'{name}.npz'
    with np.load(path, allow_pickle=False) as z:
        X, y, channels = z['X'], z['y'].astype(int), z['channels'].astype(str)
        sfreq = float(z['sfreq'])
    meta = pd.read_csv(folder / f'{name}_metadata.csv')
    if X.ndim != 3 or X.shape[1:] != (15, 480) or not np.isfinite(X).all():
        fail(f'{name}: invalid X shape or nonfinite values, got {X.shape}')
    if len(y) != len(meta) or not np.array_equal(y, meta['condition_label'].to_numpy(dtype=int)):
        fail(f'{name}: metadata/label mismatch')
    if not np.array_equal(np.unique(y), [0, 1]):
        fail(f'{name}: expected labels 0 (execution) and 1 (imagery)')
    if not math.isclose(sfreq, 160.0):
        fail(f'{name}: expected sampling rate 160 Hz, got {sfreq}')
    if meta.subject.drop_duplicates().tolist() != expected_subjects:
        fail(f'{name}: incorrect participant list/order; check manifest')
    expected_runs = {'execution': {3, 7, 11}, 'imagery': {4, 8, 12}}
    if not ((meta.condition_label == 0) == (meta.condition == 'execution')).all():
        fail(f'{name}: execution vs imagery text labels inconsistent')
    for cond, runs in expected_runs.items():
        if set(meta.loc[meta.condition == cond, 'run'].astype(int)) != runs:
            fail(f'{name}: wrong run list for {cond}')
    if not set(['qc_flag', 'subject', 'run', 'hand']).issubset(meta.columns):
        fail(f'{name}: missing QC or participant metadata')
    if len(np.unique(channels)) != 15:
        fail(f'{name}: repeated channel')
    return X, y, meta, channels, sfreq


def get_band_powers(X: np.ndarray, sfreq: float, batch_size: int = 128):
    """Welch PSD with fixed settings; integrate bins in predefined bands.

    All spectral quantities are computed on *raw-amplitude* bandpass-filtered
    epochs in volts. No CNN scaling, per-participant normalization, or label use.
    PSD is integrated with resolution df, hence output units V^2.
    """
    all_bands = {**PRIMARY_BANDS, **SHAPE_BANDS, 'total_8_30': (8., 30.)}
    out = {name: [] for name in all_bands}
    for i in range(0, len(X), batch_size):
        chunk = X[i:i + batch_size].astype(np.float64, copy=False)
        f, psd = welch(chunk, fs=sfreq, window='hann', nperseg=256,
                       noverlap=128, nfft=512, detrend='constant', axis=-1,
                       scaling='density', average='mean')
        df = float(f[1] - f[0])
        for name, (low, high) in all_bands.items():
            # Half-open nonoverlapping intervals; rightmost interval includes 30Hz.
            mask = (f >= low) & (f < high if high < 30 else f <= high)
            if not np.any(mask):
                fail(f'{name}: no FFT bins in requested band')
            out[name].append(np.sum(psd[..., mask], axis=-1) * df)
    return {name: np.concatenate(chunks, axis=0) for name, chunks in out.items()}


def build_features(powers: dict, mode: str):
    mu = powers['mu_8_13']
    beta = powers['beta_13_30']
    if mode == 'absolute_log_power':
        # 30 features: amplitude-sensitive log power in volts squared.
        return np.concatenate([np.log10(mu + EPS), np.log10(beta + EPS)], axis=1)
    if mode == 'relative_mu_beta':
        # 15 features: amplitude-invariant per-channel log(mu/beta).
        return np.log10((mu + EPS) / (beta + EPS))
    if mode == 'relative_spectral_shape':
        # 60 features: 4 narrow-band log fractions for each of 15 channels.
        # This intentionally retains more spectral-shape information than a
        # single mu/beta ratio while removing each channel's total-band power.
        total = powers['total_8_30']
        frac = [np.log10((powers[k] + EPS) / (total + EPS)) for k in SHAPE_BANDS]
        return np.concatenate(frac, axis=1)
    raise KeyError(mode)


def metrics(y: np.ndarray, pred: np.ndarray):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    denom = cm.sum(axis=1)
    recall = [float(cm[i, i] / denom[i]) if denom[i] else None for i in (0, 1)]
    return {
        'n_trials': int(len(y)),
        'accuracy': float(np.mean(y == pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)) if all(denom) else None,
        'execution_recall': recall[0], 'imagery_recall': recall[1],
        'predicted_execution': int((pred == 0).sum()),
        'predicted_imagery': int((pred == 1).sum()),
        'confusion_matrix': cm.tolist(),
    }


def subject_metrics(meta: pd.DataFrame, y: np.ndarray, pred: np.ndarray, model: str):
    df = meta[['subject', 'run', 'condition', 'condition_label', 'hand', 'qc_flag']].copy().reset_index(drop=True)
    df['predicted_condition'] = pred
    df['correct'] = y == pred
    rows = []
    for subject, x in df.groupby('subject', sort=True):
        m = metrics(x.condition_label.to_numpy(), x.predicted_condition.to_numpy())
        rows.append({'model': model, 'subject': subject, **{k: v for k, v in m.items() if k != 'confusion_matrix'}})
    return df, pd.DataFrame(rows)


def load_cnn_predictions(cnn_dir: Path, meta: pd.DataFrame, y: np.ndarray):
    result = {}
    for mode in ('ordinary', 'power_normalized'):
        f = cnn_dir / mode / 'validation_predictions_with_subject.csv'
        if not f.exists():
            print(f'CNN comparison skipped for {mode}: missing {f}')
            continue
        d = pd.read_csv(f)
        if len(d) != len(meta):
            fail(f'{mode}: CNN predictions have {len(d)} rows, expected {len(meta)}')
        for col in ('subject', 'run', 'hand', 'condition', 'condition_label'):
            if col not in d.columns or not np.array_equal(d[col].astype(str).to_numpy(), meta[col].astype(str).to_numpy()):
                fail(f'{mode}: {col} does not match validation metadata row by row; do not compare')
        pred = d.predicted_condition.to_numpy(dtype=int)
        if not np.isin(pred, [0, 1]).all():
            fail(f'{mode}: CNN prediction labels invalid')
        result[f'cnn_{mode}'] = pred
    return result


def draw_confusion(cm: list, title: str, path: Path):
    m = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(m, cmap='Blues', vmin=0, vmax=315)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{m[i,j]}\n({100*m[i,j]/m[i].sum():.1f}%)',
                    ha='center', va='center', fontsize=13,
                    color='white' if m[i,j] > 157 else 'black')
    ax.set_xticks([0, 1], ['Execution', 'Imagery'])
    ax.set_yticks([0, 1], ['Execution', 'Imagery'])
    ax.set_xlabel('Predicted condition')
    ax.set_ylabel('Actual condition')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label='Validation trials', shrink=.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_summary(summary: pd.DataFrame, path: Path):
    labels = {'cnn_ordinary':'CNN: ordinary', 'cnn_power_normalized':'CNN: RMS-normalized',
              'absolute_log_power':'Spectral: absolute log power',
              'relative_mu_beta':'Spectral: mu/beta ratio',
              'relative_spectral_shape':'Spectral: relative shape'}
    names = [labels.get(x, x) for x in summary.model]
    values = summary.validation_balanced_accuracy.to_numpy() * 100
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(range(len(names)), values)
    ax.axhline(50, color='grey', ls='--', lw=1.5, label='50% reference')
    ax.set_xticks(range(len(names)), names, rotation=15, ha='right')
    ax.set_ylim(0, max(75, np.max(values) + 8))
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_title('Execution vs imagery • S036–S042 unseen-participant validation')
    for bar, v in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, v + 1, f'{v:.2f}%', ha='center', fontsize=10)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=210)
    plt.close(fig)


def draw_subject_comparison(subject_df: pd.DataFrame, path: Path):
    pivot = subject_df.pivot(index='subject', columns='model', values='balanced_accuracy').sort_index()
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for mode in pivot.columns:
        ax.plot(range(len(pivot)), pivot[mode]*100, marker='o', label=mode)
    ax.axhline(50, color='grey', ls='--', alpha=.8)
    ax.set_xticks(range(len(pivot)), pivot.index)
    ax.set_xlabel('Unseen validation participant')
    ax.set_ylabel('Balanced accuracy (%)')
    ax.set_ylim(0, 100)
    ax.set_title('Participant-level performance (same validation trials)')
    ax.grid(alpha=.18)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=210)
    plt.close(fig)
    return pivot


def bootstrap_subjects(subject_df: pd.DataFrame, out_dir: Path, reps: int = 10000):
    pivot = subject_df.pivot(index='subject', columns='model', values='balanced_accuracy').sort_index()
    rng = np.random.default_rng(SEED)
    A = pivot.to_numpy(dtype=float)
    idx = rng.integers(0, len(A), size=(reps, len(A)))
    boots = A[idx].mean(axis=1)
    rows = []
    for j, name in enumerate(pivot.columns):
        rows.append({'comparison': name, 'n_subjects': len(pivot), 'mean_subject_BA': A[:,j].mean(),
                     'ci_low_95': np.percentile(boots[:,j],2.5), 'ci_high_95': np.percentile(boots[:,j],97.5),
                     'bootstrap_reps': reps})
    if 'cnn_power_normalized' in pivot.columns and 'cnn_ordinary' in pivot.columns:
        j1=pivot.columns.get_loc('cnn_power_normalized'); j0=pivot.columns.get_loc('cnn_ordinary')
        diff = boots[:,j1] - boots[:,j0]
        rows.append({'comparison': 'cnn_power_normalized minus cnn_ordinary', 'n_subjects':len(pivot),
                     'mean_subject_BA': A[:,j1].mean() - A[:,j0].mean(),
                     'ci_low_95': np.percentile(diff,2.5), 'ci_high_95':np.percentile(diff,97.5),
                     'bootstrap_reps': reps})
    pd.DataFrame(rows).to_csv(out_dir / 'participant_bootstrap_exploratory.csv', index=False)


def qc_report(meta: pd.DataFrame, y: np.ndarray, predictions: dict, out_dir: Path):
    rows=[]
    for mode, pred in predictions.items():
        for group, keep in [('unflagged', ~meta.qc_flag.astype(bool).to_numpy()),
                            ('flagged', meta.qc_flag.astype(bool).to_numpy())]:
            if np.sum(keep) == 0:
                continue
            m = metrics(y[keep], pred[keep]); rows.append({'model':mode,'qc_group':group,**{k:v for k,v in m.items() if k != 'confusion_matrix'}})
    pd.DataFrame(rows).to_csv(out_dir / 'qc_validation_descriptive.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('outputs_condition_subject_50'))
    parser.add_argument('--cnn-dir', type=Path, default=Path('results/condition_cnn_subject_50'))
    parser.add_argument('--out-dir', type=Path, default=Path('results/condition_spectral_subject_50'))
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        fail(f'{args.out_dir} is not empty. Use a new --out-dir to protect earlier results.')
    manifest = json.loads((args.data_dir/'manifest.json').read_text(encoding='utf-8'))
    train_ids=manifest['train_subjects']; val_ids=manifest['validation_subjects']
    if len(train_ids)!=35 or len(val_ids)!=7 or set(train_ids)&set(val_ids):
        fail('Expected 35 disjoint training participants and 7 validation participants')
    if set(train_ids+val_ids)&set(manifest['RESERVED_test_subjects_not_read']):
        fail('Reserved participants in development dataset!')
    if manifest['task'] != 'execution (0) vs imagery (1)':
        fail('Incorrect task; requires condition-classification dataset')
    Xtr,ytr,mtr,chtr,fs = read_dataset(args.data_dir,'train',train_ids)
    Xva,yva,mva,chva,_=read_dataset(args.data_dir,'val',val_ids)
    if not np.array_equal(chtr,chva):
        fail('Channel mismatch')
    print('Loaded:',Xtr.shape,Xva.shape,'channels:',list(chtr))
    print('Subjects:',len(train_ids),'train,',len(val_ids),'validation; NO test data loaded')
    print('Computing Welch PSD features from filtered, unstandardized epochs...')
    p_tr = get_band_powers(Xtr, fs)
    p_va = get_band_powers(Xva, fs)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    predictions = load_cnn_predictions(args.cnn_dir,mva,yva)
    all_models = {}
    for mode in MODES:
        xtr=build_features(p_tr,mode)
        xva=build_features(p_va,mode)
        if not np.isfinite(xtr).all() or not np.isfinite(xva).all():
            fail(f'{mode}: nonfinite feature')
        # All fitted operations are confined to training participants.
        pipeline=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,solver='lbfgs',
                                             max_iter=2000,random_state=SEED))
        pipeline.fit(xtr,ytr)
        pred=pipeline.predict(xva)
        predictions[mode]=pred
        m=metrics(yva,pred)
        tm=metrics(ytr,pipeline.predict(xtr))
        all_models[mode]={'model':mode,'n_features':xtr.shape[1], 'train':tm, 'validation':m,
                          'feature_definition':{'absolute_log_power':'log10(mu and beta band powers, V^2)',
                           'relative_mu_beta':'log10(mu power / beta power) per channel',
                           'relative_spectral_shape':'log10(band power / 8-30 Hz total) for 4 bands per channel'}[mode]}
        joblib.dump(pipeline,args.out_dir/f'{mode}_model.joblib')
        draw_confusion(m['confusion_matrix'],f'{mode}\nS036–S042 validation',args.out_dir/f'{mode}_confusion_matrix.png')
        print(f'{mode}: train BA {100*tm["balanced_accuracy"]:.2f}%, val BA {100*m["balanced_accuracy"]:.2f}%, features={xtr.shape[1]}')
    rows=[]; sub_rows=[]
    for mode,pred in predictions.items():
        m=metrics(yva,pred)
        rows.append({'model':mode, 'validation_accuracy':m['accuracy'],
                     'validation_balanced_accuracy':m['balanced_accuracy'],
                     'execution_recall':m['execution_recall'], 'imagery_recall':m['imagery_recall'],
                     'predicted_execution':m['predicted_execution'],
                     'predicted_imagery':m['predicted_imagery'], 'n_validation':len(yva),
                     'n_features': (all_models[mode]['n_features'] if mode in all_models else '')})
        pred_df,sub_df=subject_metrics(mva,yva,pred,mode)
        pred_df.to_csv(args.out_dir/f'{mode}_validation_predictions.csv',index=False)
        sub_rows.append(sub_df)
    summary=pd.DataFrame(rows)
    summary.to_csv(args.out_dir/'matched_model_comparison.csv',index=False)
    subjects=pd.concat(sub_rows,ignore_index=True)
    subjects.to_csv(args.out_dir/'participant_validation_comparison.csv',index=False)
    draw_summary(summary,args.out_dir/'matched_model_comparison.png')
    draw_subject_comparison(subjects,args.out_dir/'participant_validation_comparison.png')
    bootstrap_subjects(subjects,args.out_dir)
    qc_report(mva,yva,predictions,args.out_dir)
    (args.out_dir/'spectral_baseline_metrics.json').write_text(json.dumps(all_models,indent=2),encoding='utf-8')
    (args.out_dir/'method_manifest.json').write_text(json.dumps({
        'task':'execution vs imagery, NOT left/right decoding',
        'train_subjects':train_ids,'validation_subjects':val_ids,
        'reserved_test_subjects_NOT_used':manifest['RESERVED_test_subjects_not_read'],
        'channels':chtr.tolist(),'sampling_rate_hz':fs,'epoch_seconds':[0.5,3.5],
        'signals':'8-30 Hz bandpass filtered epochs in volts; NO CNN normalization',
        'features':list(MODES), 'welch':{'window':'hann','nperseg':256,'noverlap':128,'nfft':512,'detrend':'constant'},
        'classifier': 'StandardScaler + LogisticRegression(C=1, solver=lbfgs, max_iter=2000)',
        'normalization':'fitted only on train participants',
        'validation':'same S036-S042 participants as CNN, used for exploratory comparison; NO hyperparameter search',
        'run_confound':'execution uses runs 3/7/11; imagery uses 4/8/12; recording-run confounded with class',
        'uncertainty':'participant bootstrap is exploratory; only 7 validation subjects',
        'seed':SEED},indent=2),encoding='utf-8')
    print('\nFINAL VALIDATION MODEL COMPARISON')
    print(summary[['model','validation_balanced_accuracy','execution_recall','imagery_recall']].to_string(index=False))
    print('\nOutputs:',args.out_dir)
    print('No S043-S050 test participants loaded or evaluated.')


if __name__=='__main__':
    main()
