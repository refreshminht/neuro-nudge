"""NEURO 240 | exploratory execution-versus-imagery EEG power analysis.

Uses only development runs: execution R03/R07, imagery R04/R08.
Reserves R11 (execution) and R12 (imagery) for final evaluation.
Loads unstandardized, bandpass-filtered subject epochs, not CNN-normalized splits.

Run from repository root:
 python -m src.analyze_execution_imagery --data-dir outputs_3s_20
"""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

RUN_CONDITION = {3: 'execution', 7: 'execution', 4: 'imagery', 8: 'imagery'}
BANDS = {'mu': (8.0, 13.0), 'beta': (13.0, 30.0)}
CHANNELS = ('C3', 'C4')
LABELS = {0: 'left', 1: 'right'}


def extract_participant(folder: Path, subject: int) -> pd.DataFrame:
    stem = f'S{subject:03d}'
    with np.load(folder / f'{stem}_epochs.npz', allow_pickle=False) as z:
        X = z['X']
        y = z['y']
        ch = z['channels'].tolist()
        sfreq = float(z['sfreq'])
        start, end = float(z['start']), float(z['end'])
    meta = pd.read_csv(folder / f'{stem}_metadata.csv')
    retained = meta['retained'].astype(str).str.lower().isin(['true', '1']).to_numpy()
    meta = meta.loc[retained].reset_index(drop=True)
    if len(meta) != len(X) or len(X) != len(y):
        raise ValueError(f'{stem}: metadata and epochs do not align')
    if not np.array_equal(meta['label'].to_numpy(dtype=int), y):
        raise ValueError(f'{stem}: labels and metadata do not align')
    if X.ndim != 3 or X.shape[1:] != (64, 480) or not np.isfinite(X).all():
        raise ValueError(f'{stem}: invalid shape or nonfinite samples')
    if not np.isclose(sfreq, 160) or not np.isclose([start, end], [0.5, 3.5]).all():
        raise ValueError(f'{stem}: unexpected sample rate or epoch window')
    if not all(c in ch for c in CHANNELS):
        raise ValueError(f'{stem}: missing C3/C4')

    # Only development runs. Never load run-11/run-12 samples into analysis.
    selected = np.flatnonzero(meta['run'].isin(RUN_CONDITION).to_numpy())
    eeg = X[selected][:, [ch.index(c) for c in CHANNELS], :].astype(np.float64) * 1e6
    if not len(eeg):
        raise ValueError(f'{stem}: no development epochs')
    freqs, psd = welch(eeg, fs=sfreq, nperseg=320, noverlap=160, axis=-1)
    out = []
    for j, row_index in enumerate(selected):
        m = meta.iloc[row_index]
        run, label = int(m['run']), int(m['label'])
        for ci, channel in enumerate(CHANNELS):
            for band, (lo, hi) in BANDS.items():
                # Integrate PSD over frequencies strictly inside the 8--30Hz prefilter range.
                mask = (freqs >= lo) & (freqs <= hi)
                power = float(np.trapezoid(psd[j, ci, mask], freqs[mask])) if hasattr(np, 'trapezoid') else float(np.trapz(psd[j, ci, mask], freqs[mask]))
                if power <= 0 or not np.isfinite(power):
                    raise ValueError(f'{stem}: invalid spectral power')
                out.append({'subject': stem, 'run': run, 'condition': RUN_CONDITION[run],
                            'hand': LABELS[label], 'channel': channel, 'band': band,
                            'power_uv2': power, 'power_db': 10 * np.log10(power)})
    return pd.DataFrame(out)


def make_plots(averages: pd.DataFrame, contrasts: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9), constrained_layout=True)
    for i, band in enumerate(BANDS):
        for j, channel in enumerate(CHANNELS):
            ax = axes[i, j]
            sub = averages[(averages.band == band) & (averages.channel == channel)]
            wide = sub.pivot(index=['subject', 'hand'], columns='condition', values='power_db').dropna()
            for hand, color in [('left', 'tab:blue'), ('right', 'tab:orange')]:
                dat = wide.loc[wide.index.get_level_values('hand') == hand]
                ax.scatter(dat['execution'], dat['imagery'], s=30, alpha=0.75,
                           color=color, label=f'{hand.title()} fist')
            extent = [min(wide.min().min(), wide.max().max()) - 1,
                      max(wide.min().min(), wide.max().max()) + 1]
            ax.plot(extent, extent, '--', linewidth=1, color='gray')
            ax.set_xlim(extent); ax.set_ylim(extent)
            ax.set_title(f'{channel}: {band} ({BANDS[band][0]:g}–{BANDS[band][1]:g} Hz)')
            ax.set_xlabel('Execution task-period power (dB re 1 µV²)')
            ax.set_ylabel('Imagery task-period power (dB re 1 µV²)')
            ax.grid(alpha=0.2)
            if i == 0 and j == 0:
                ax.legend()
    fig.suptitle('Execution vs imagery: participant × hand mean band power\nDevelopment runs only (R03/R07 vs R04/R08)', fontsize=14)
    fig.savefig(out / 'execution_imagery_power_scatter.png', dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
    for ax, band in zip(axes, BANDS):
        w = contrasts.loc[contrasts.band == band].pivot(index='subject', columns='condition', values='hand_lateralization_db').dropna()
        xs = np.array([0, 1])
        for _, r in w.iterrows():
            ax.plot(xs, [r['execution'], r['imagery']], color='gray', alpha=0.35, linewidth=1)
        ax.scatter(np.zeros(len(w)), w['execution'], alpha=0.65, label='Participant')
        ax.scatter(np.ones(len(w)), w['imagery'], alpha=0.65)
        ax.plot(xs, [w['execution'].mean(), w['imagery'].mean()], 'o-', color='black', linewidth=2.5,
                markersize=8, label='Mean')
        ax.axhline(0, color='gray', linestyle='--', linewidth=1)
        ax.set_xticks(xs, ['Execution', 'Imagery'])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(f'{band.title()} band, n={len(w)} participants')
        ax.set_ylabel('Hand-dependent (C4−C3) contrast (dB)')
        ax.grid(axis='y', alpha=0.2)
    axes[0].legend(loc='best')
    fig.suptitle('Hand-dependent hemispheric power contrast by condition\n[(C4−C3) left] − [(C4−C3) right]; task-period only', fontsize=12)
    fig.savefig(out / 'execution_imagery_lateralization.png', dpi=190)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path('outputs_3s_20'))
    p.add_argument('--output-dir', type=Path, default=Path('results/execution_imagery_20'))
    p.add_argument('--subjects', nargs='+', type=int, default=list(range(1, 21)))
    args = p.parse_args()
    all_trials = pd.concat([extract_participant(args.data_dir, s) for s in args.subjects], ignore_index=True)
    # Average within subject/hand/condition/channel/band before group comparison.
    averages = all_trials.groupby(['subject', 'condition', 'hand', 'channel', 'band'], as_index=False)['power_db'].mean()
    # Hand-dependent hemispheric contrast per subject and condition.
    w = averages.pivot(index=['subject', 'condition', 'hand', 'band'], columns='channel', values='power_db')
    w['C4_minus_C3_db'] = w['C4'] - w['C3']
    handed = w['C4_minus_C3_db'].unstack('hand').dropna()
    handed['hand_lateralization_db'] = handed['left'] - handed['right']
    contrasts = handed.reset_index()[['subject', 'condition', 'band', 'hand_lateralization_db']]

    # Paired condition difference for matched subjects, hand, channel and band.
    paired = averages.pivot(index=['subject', 'hand', 'channel', 'band'], columns='condition', values='power_db').dropna()
    paired['imagery_minus_execution_db'] = paired['imagery'] - paired['execution']
    paired = paired.reset_index()
    summary = paired.groupby(['band', 'channel', 'hand'])['imagery_minus_execution_db'].agg(['count', 'mean', 'std']).reset_index()
    lateral_summary = contrasts.groupby(['band', 'condition'])['hand_lateralization_db'].agg(['count', 'mean', 'std']).reset_index()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_trials.to_csv(args.output_dir / 'trial_band_power.csv', index=False)
    averages.to_csv(args.output_dir / 'subject_condition_band_power.csv', index=False)
    paired.to_csv(args.output_dir / 'paired_execution_imagery_power.csv', index=False)
    contrasts.to_csv(args.output_dir / 'subject_condition_lateralization.csv', index=False)
    summary.to_csv(args.output_dir / 'paired_power_summary.csv', index=False)
    lateral_summary.to_csv(args.output_dir / 'lateralization_summary.csv', index=False)
    make_plots(averages, contrasts, args.output_dir)
    (args.output_dir / 'analysis_manifest.json').write_text(json.dumps({
        'subjects': [f'S{s:03d}' for s in args.subjects],
        'development_execution_runs': [3, 7], 'development_imagery_runs': [4, 8],
        'reserved_runs_NOT_ACCESSED': [11, 12], 'window_s': [0.5, 3.5],
        'input': 'unstandardized 8–30Hz-filtered EEG epochs, in volts before conversion to µV',
        'unit': '10*log10(integrated power in µV²)',
        'caveats': 'Task-period spectral power, not baseline-normalized ERD; execution and imagery are recorded in separate runs; exploratory, no hypothesis test.'
    }, indent=2), encoding='utf-8')
    print(f'Trials analyzed: {len(all_trials) // (len(CHANNELS) * len(BANDS))}; subjects: {len(args.subjects)}')
    print('Development execution: R03, R07; imagery: R04, R08')
    print('Reserved R11 and R12 not analyzed')
    print('\nMean participant-paired imagery-minus-execution power (dB):')
    print(summary.round(3).to_string(index=False))
    print('\nMean hand-dependent hemispheric contrast (dB):')
    print(lateral_summary.round(3).to_string(index=False))
    print(f'\nSaved CSVs, figures and manifest to: {args.output_dir}')
    print('NOTE: do not call these task-period power contrasts ERD; no pre-task baseline used.')


if __name__ == '__main__':
    main()
