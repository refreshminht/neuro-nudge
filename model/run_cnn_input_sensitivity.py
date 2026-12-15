"""Stage 16: exploratory INPUT-SENSITIVITY audit on DEVELOPMENT VALIDATION only.

Loads S001-S028 training epochs only to reconstruct training-based normalization;
loads S029-S035 validation R03/R04/R07/R08. Does not load eval R11/R12
or reserved S043-S050. Reuses FIXED Stage15 checkpoints; NO retraining.

Input masking and bandstop filtering cause distribution shift. Changes in
performance are descriptive sensitivities, NOT proof of neural source,
feature attribution, artifact exclusion, or causal frequency importance.

Run from repository root:
python -m model.run_cnn_input_sensitivity --data-dir outputs_condition_runpair_50 --model-dir results/condition_runpair_50 --out-dir results/cnn_sensitivity_50
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss

from model.train_condition_cnn import CompactCNN, prepare_data


def read_split(folder, name, required_subjects, required_runs):
    with np.load(folder / (name + '.npz'), allow_pickle=False) as z:
        X = z['X'].astype(np.float32)
        y = z['y'].astype(int)
        channels = z['channels'].astype(str).tolist()
        sfreq = float(z['sfreq'])
    m = pd.read_csv(folder / (name + '_metadata.csv'))
    if X.ndim != 3 or X.shape[1:] != (15, 480) or len(X) != len(y) or len(m) != len(y):
        raise ValueError(name + ': incorrect dimensions or metadata alignment')
    if sfreq != 160 or not np.isfinite(X).all():
        raise ValueError(name + ': incorrect sampling frequency or nonfinite signals')
    if not np.array_equal(y, m['condition_label'].to_numpy(dtype=int)):
        raise ValueError(name + ': metadata label mismatch')
    if set(m.subject) != set(required_subjects) or set(m.run.astype(int)) != set(required_runs):
        raise ValueError(name + ': incorrect participants or recording runs')
    return X, y, channels, m


def probabilities(net, x):
    net.eval()
    probs = []
    with torch.no_grad():
        for chunk in torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).split(64):
            probs.append(torch.softmax(net(chunk), dim=1).numpy())
    return np.concatenate(probs, axis=0)


def metrics(y, p):
    pred = p.argmax(axis=1)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return dict(balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                accuracy=float((pred == y).mean()),
                log_loss=float(log_loss(y, p, labels=[0, 1])),
                mean_true_class_probability=float(np.mean(p[np.arange(len(y)), y])),
                execution_recall=float(cm[0, 0] / cm[0].sum()),
                imagery_recall=float(cm[1, 1] / cm[1].sum()),
                predicted_execution=int(np.sum(pred == 0)),
                predicted_imagery=int(np.sum(pred == 1)))


def ablations(x, channel_names, sfreq):
    # Operate on ALREADY normalized validation input, so zero is the neutral
    # level for both train-based z-scoring and per-epoch RMS normalization.
    n = len(channel_names)
    for group, members in [('FC row', [c for c in channel_names if c.startswith('FC')]),
                            ('C row', [c for c in channel_names if c.startswith('C') and not c.startswith('CP')]),
                            ('CP row', [c for c in channel_names if c.startswith('CP')]),
                            ('C3+C4', ['C3', 'C4']),
                            ('left lateral', ['FC3', 'FC1', 'C3', 'C1', 'CP3', 'CP1']),
                            ('right lateral', ['FC2', 'FC4', 'C2', 'C4', 'CP2', 'CP4'])]:
        inds = [channel_names.index(c) for c in members]
        if not inds:
            raise ValueError('Empty channel group ' + group)
        mask = np.ones(n, dtype=bool)
        mask[inds] = False
        out = x.copy()
        out[:, mask, :] = 0.0
        yield 'retain', group, out
    for name in channel_names:
        out = x.copy()
        out[:, channel_names.index(name), :] = 0.0
        yield 'drop_channel', name, out
    # Applying filters AFTER normalization ensures all variants use exactly
    # the originally learned training normalization. Still distribution shift!
    for label, lo, hi in [('remove mu 8-13 Hz', 8, 13),
                          ('remove beta 13-30 Hz', 13, 30)]:
        sos = butter(4, [lo, hi], btype='bandstop', fs=sfreq, output='sos')
        out = sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)
        yield 'bandstop', label, out


def plot_summary(df, out):
    main = df[df['analysis_type'].isin(['retain', 'bandstop'])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    kinds = ['retain', 'bandstop']
    titles = ['(A)', '(B)']
    for ax, kind, tag in zip(axes, kinds, titles):
        subset = main[main.analysis_type == kind]
        groups = list(dict.fromkeys(subset.perturbation))
        ypos = np.arange(len(groups))
        for offset, mode, marker, ls in [(-0.11, 'ordinary', 'o', '-'), (0.11, 'power_normalized', 's', '--')]:
            tmp = subset[subset.model == mode].set_index('perturbation').reindex(groups)
            ax.plot(tmp.delta_balanced_accuracy_pp.to_numpy(), ypos+offset,
                    marker=marker, linestyle=ls, color='0.25' if mode == 'power_normalized' else '0.65',
                    label='RMS-normalized CNN' if mode == 'power_normalized' else 'Ordinary CNN', markersize=4)
        ax.axvline(0, color='0.4', ls=':', lw=1)
        ax.set_yticks(ypos, groups, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Change in balanced accuracy (percentage points)')
        ax.text(0.0, 1.035, tag, transform=ax.transAxes, ha='left', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(loc='lower right', fontsize=8, frameon=False)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out / ('cnn_input_sensitivity.' + ext), dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('outputs_condition_runpair_50'))
    p.add_argument('--model-dir', type=Path, default=Path('results/condition_runpair_50'))
    p.add_argument('--out-dir', type=Path, default=Path('results/cnn_sensitivity_50'))
    a = p.parse_args()
    if a.out_dir.exists():
        raise FileExistsError('Refusing to overwrite existing results: ' + str(a.out_dir))
    manifest = json.loads((a.data_dir / 'manifest.json').read_text(encoding='utf-8'))
    train_subjects = [f'S{i:03d}' for i in range(1, 29)]
    val_subjects = [f'S{i:03d}' for i in range(29, 36)]
    if manifest['train_subjects'] != train_subjects or manifest['validation_subjects'] != val_subjects:
        raise ValueError('This script requires the fixed Stage15 partition')
    if manifest['evaluation_subjects'] != [f'S{i:03d}' for i in range(36, 43)]:
        raise ValueError('Unexpected evaluation group in manifest')
    if manifest['reserved_subjects_not_read'] != [f'S{i:03d}' for i in range(43, 51)]:
        raise ValueError('Unexpected reserved participants')
    Xtr, ytr, chtr, mtr = read_split(a.data_dir, 'train', train_subjects, [3, 4, 7, 8])
    Xva, yva, chva, mva = read_split(a.data_dir, 'val', val_subjects, [3, 4, 7, 8])
    if chtr != chva:
        raise ValueError('Channel order changed')
    if set(mtr.subject) & set(mva.subject):
        raise ValueError('Participant leakage')
    rows = []
    for mode in ('ordinary', 'power_normalized'):
        _, zval = prepare_data(Xtr, Xva, mode)
        ckpt_path = a.model_dir / mode / 'best_model.pt'
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        if ckpt.get('mode') != mode or int(ckpt.get('n_channels', -1)) != len(chva):
            raise ValueError('Checkpoint incompatible with requested mode')
        net = CompactCNN(len(chva))
        net.load_state_dict(ckpt['model_state_dict'])
        base_p = probabilities(net, zval)
        base = metrics(yva, base_p)
        saved = json.loads((a.model_dir / mode / 'validation_metrics.json').read_text())
        if abs(base['balanced_accuracy'] - saved['validation_balanced_accuracy']) > 1e-10:
            raise ValueError('Reconstructed validation BA differs from saved checkpoint')
        saved_predictions = pd.read_csv(a.model_dir / mode / 'validation_predictions.csv')
        if not np.array_equal(saved_predictions['predicted_condition'].to_numpy(dtype=int), base_p.argmax(1)):
            raise ValueError('Reconstructed predictions differ from saved results')
        print(f'{mode} baseline validation BA={base["balanced_accuracy"]:.4f}')
        for typ, perturb, z in ablations(zval, chva, 160.):
            altered = metrics(yva, probabilities(net, z))
            rows.append(dict(model=mode, analysis_type=typ, perturbation=perturb,
                             baseline_balanced_accuracy=base['balanced_accuracy'],
                             perturbed_balanced_accuracy=altered['balanced_accuracy'],
                             delta_balanced_accuracy_pp=100*(altered['balanced_accuracy']-base['balanced_accuracy']),
                             baseline_log_loss=base['log_loss'],
                             perturbed_log_loss=altered['log_loss'],
                             delta_log_loss=altered['log_loss']-base['log_loss'],
                             baseline_mean_true_class_probability=base['mean_true_class_probability'],
                             perturbed_mean_true_class_probability=altered['mean_true_class_probability'],
                             execution_recall=altered['execution_recall'], imagery_recall=altered['imagery_recall'],
                             predicted_execution=altered['predicted_execution'],
                             predicted_imagery=altered['predicted_imagery']))
    a.out_dir.mkdir(parents=True, exist_ok=False)
    df = pd.DataFrame(rows)
    df.to_csv(a.out_dir / 'development_validation_input_sensitivity.csv', index=False)
    plot_summary(df, a.out_dir)
    (a.out_dir / 'analysis_manifest.json').write_text(json.dumps(dict(
        study='Stage16 exploratory fixed-checkpoint input sensitivity',
        analysis_partition='S029-S035 R03/R04/R07/R08 development validation only',
        fitting_partition='S001-S028 train normalization only',
        evaluation_partition='S036-S042 R11/R12 NOT LOADED',
        reserved_partition='S043-S050 NOT LOADED',
        interpretation='Input occlusion/bandstop is out-of-distribution perturbation; results do not establish causality or neural specificity.',
        caveat='Validation was previously used for checkpoint selection; this is descriptive model auditing only.'
    ), indent=2), encoding='utf-8')
    print(df[df.analysis_type.isin(['retain', 'bandstop'])][['model','perturbation','delta_balanced_accuracy_pp','delta_log_loss']].to_string(index=False))
    print('Wrote', a.out_dir)
    print('NO Stage15 eval.npz and NO S043-S050 data were loaded.')


if __name__ == '__main__':
    main()
