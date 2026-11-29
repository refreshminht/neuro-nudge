"""Execution vs. imagery mu/beta power across all 64 channels (S001-S020).

Exploratory analysis on the original filtered, *unstandardized* epochs
(S0xx_epochs.npz, 8-30 Hz, 0.5-3.5 s after cue).
  Execution: R03, R07      Imagery: R04, R08      R11 and R12 are never read into the analysis.

Power is task-period band power (Welch PSD integrated over the band, in dB).
It is NOT baseline-normalised, so differences here are not ERD/ERS.
All differences are imagery minus execution. Power is averaged within each
participant first; statistics treat the 20 participants as the sample.

Run:  python -m src.analyze_channel_frequency --data-dir outputs_3s_20
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import false_discovery_control, ttest_1samp

BANDS = {'mu': (8., 13.), 'beta': (13., 30.)}
RUNS = {3: 'execution', 7: 'execution', 4: 'imagery', 8: 'imagery'}

# Channel groups, fixed before looking at any result.
CENTRAL = ['FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4']
# Peripheral = the outer ring of the 64-channel cap, where eye and scalp/neck
# muscle activity is picked up most strongly. Split into three sub-groups.
PERIPHERAL_GROUPS = {
    'frontal_edge': ['Fp1', 'Fpz', 'Fp2', 'AF7', 'AF8', 'F7', 'F8'],
    'temporal_edge': ['FT7', 'FT8', 'T7', 'T8', 'T9', 'T10', 'TP7', 'TP8'],
    'posterior_edge': ['P7', 'P8', 'PO7', 'PO8', 'O1', 'Oz', 'O2', 'Iz'],
}
PERIPHERAL = sum(PERIPHERAL_GROUPS.values(), [])


def region_of(channel):
    if channel in CENTRAL:
        return 'central'
    for name, group in PERIPHERAL_GROUPS.items():
        if channel in group:
            return name
    return 'other'


def band_power_db(x, fs):
    """x: (trials, channels, time) in microvolts -> {band: (trials, channels) power in dB}."""
    freqs, psd = welch(x, fs=fs, nperseg=320, noverlap=160, axis=-1)
    out = {}
    for band, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs <= hi)
        out[band] = 10 * np.log10(np.trapezoid(psd[..., mask], x=freqs[mask], axis=-1))
    return out


def summarise(values):
    """Mean, SD and one-sample t-test against 0 across participants (last axis = participants)."""
    t = ttest_1samp(values, 0.0, axis=-1)
    return values.mean(-1), values.std(-1, ddof=1), t.statistic, t.pvalue


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('outputs_3s_20'))
    p.add_argument('--out-dir', type=Path, default=Path('results/channel_frequency_20'))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    subjects = [f'S{int(s):03d}' for s in json.loads((args.data_dir / 'config.json').read_text())['subjects']]

    # ---- Part A: band power per participant, run and channel --------------
    rows, channels = [], None
    for subject in subjects:
        with np.load(args.data_dir / f'{subject}_epochs.npz', allow_pickle=False) as z:
            x, ch, fs = z['X'], [str(c) for c in z['channels']], float(z['sfreq'])
        meta = pd.read_csv(args.data_dir / f'{subject}_metadata.csv')
        meta = meta[meta['retained'].astype(bool)].reset_index(drop=True)
        assert len(meta) == len(x) and fs == 160 and x.shape[1:] == (64, 480)
        channels = channels or ch
        assert ch == channels, f'{subject}: channel order differs'
        for run, condition in RUNS.items():
            idx = np.flatnonzero((meta['run'] == run).to_numpy())
            assert len(idx) > 0 and (meta.loc[idx, 'condition'] == condition).all()
            power = band_power_db(x[idx].astype(np.float64) * 1e6, fs)  # volts -> microvolts
            for band in BANDS:
                for c, value in zip(channels, power[band].mean(axis=0)):  # mean over trials
                    rows.append({'subject': subject, 'run': run, 'condition': condition, 'band': band,
                                 'channel': c, 'power_db': value, 'n_trials': len(idx)})
    runs = pd.DataFrame(rows)
    assert set(runs['run']) == {3, 4, 7, 8}  # R11/R12 stay reserved

    # Condition power per participant = mean of its two runs
    wide = runs.pivot_table(index=['subject', 'band', 'channel'], columns='run', values='power_db')
    wide.columns = [f'R{r:02d}_db' for r in wide.columns]
    wide['execution_db'] = wide[['R03_db', 'R07_db']].mean(axis=1)
    wide['imagery_db'] = wide[['R04_db', 'R08_db']].mean(axis=1)
    wide['imagery_minus_execution_db'] = wide['imagery_db'] - wide['execution_db']
    wide = wide.reset_index()
    wide.insert(3, 'region', wide['channel'].map(region_of))
    wide.to_csv(args.out_dir / 'subject_channel_bandpower.csv', index=False, float_format='%.4f')

    # ---- Channel-level differences across participants --------------------
    diff_rows, diff_maps = [], {}
    for band in BANDS:
        d = (wide[wide['band'] == band].pivot(index='channel', columns='subject',
                                               values='imagery_minus_execution_db').loc[channels])
        mean, sd, t, pval = summarise(d.to_numpy())
        q = false_discovery_control(pval, method='bh')
        diff_maps[band] = (mean, q)
        for i, c in enumerate(channels):
            diff_rows.append({'band': band, 'channel': c, 'region': region_of(c),
                              'mean_imagery_minus_execution_db': mean[i], 'sd_across_participants_db': sd[i],
                              'participants_imagery_higher': int((d.to_numpy()[i] > 0).sum()),
                              'n_participants': d.shape[1], 't': t[i], 'p': pval[i], 'q_fdr': q[i]})
    diffs = pd.DataFrame(diff_rows)
    diffs.to_csv(args.out_dir / 'execution_imagery_power_differences.csv', index=False, float_format='%.4f')

    # ---- Part B: scalp topographies ---------------------------------------
    info = mne.create_info(channels, 160., 'eeg')
    info.set_montage('standard_1005')
    limit = float(np.ceil(max(np.abs(m).max() for m, _ in diff_maps.values()) * 10) / 10)
    for band, (lo, hi) in BANDS.items():
        mean, q = diff_maps[band]
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        im, _ = mne.viz.plot_topomap(mean, info, axes=ax, show=False, cmap='RdBu_r', vlim=(-limit, limit),
                                     mask=q < 0.05, contours=6,
                                     mask_params=dict(marker='o', markerfacecolor='white',
                                                      markeredgecolor='black', markersize=5))
        cb = fig.colorbar(im, ax=ax, shrink=0.75)
        cb.set_label('Imagery − execution power (dB)\nred: higher in imagery, blue: higher in execution')
        n_sig = int((q < 0.05).sum())
        fig.suptitle(f'{band.capitalize()} band ({lo:.0f}–{hi:.0f} Hz) task-period power, imagery − execution\n'
                     f'Imagery R04, R08; execution R03, R07; mean of {len(subjects)} participants\n'
                     f'Channels with FDR q < 0.05 (white dots): {n_sig} of 64', fontsize=10)
        fig.tight_layout()
        fig.savefig(args.out_dir / f'execution_imagery_{band}_topomap.png', dpi=200)
        plt.close(fig)

    # ---- Part C: central vs. peripheral -----------------------------------
    groups = {'central': CENTRAL, 'peripheral': PERIPHERAL, **PERIPHERAL_GROUPS}
    reg_rows = []
    for (subject, band), g in wide.groupby(['subject', 'band']):
        g = g.set_index('channel')
        row = {'subject': subject, 'band': band}
        for name, chans in groups.items():
            row[f'{name}_db'] = g.loc[chans, 'imagery_minus_execution_db'].mean()
            # run-to-run change within a condition, same channels (recording-run effect)
            row[f'{name}_R07_minus_R03_db'] = (g.loc[chans, 'R07_db'] - g.loc[chans, 'R03_db']).mean()
            row[f'{name}_R08_minus_R04_db'] = (g.loc[chans, 'R08_db'] - g.loc[chans, 'R04_db']).mean()
            # the two adjacent run pairs separately
            row[f'{name}_R04_minus_R03_db'] = (g.loc[chans, 'R04_db'] - g.loc[chans, 'R03_db']).mean()
            row[f'{name}_R08_minus_R07_db'] = (g.loc[chans, 'R08_db'] - g.loc[chans, 'R07_db']).mean()
        row['central_minus_peripheral_db'] = row['central_db'] - row['peripheral_db']
        reg_rows.append(row)
    regional = pd.DataFrame(reg_rows)
    regional.to_csv(args.out_dir / 'regional_power_comparison.csv', index=False, float_format='%.4f')

    summary_rows = []
    for band in BANDS:
        r = regional[regional['band'] == band]
        for col in [c for c in regional.columns if c.endswith('_db')]:
            mean, sd, t, pval = summarise(r[col].to_numpy())
            summary_rows.append({'band': band, 'measure': col[:-3], 'mean_db': mean, 'sd_db': sd,
                                 'participants_positive': int((r[col] > 0).sum()), 'n_participants': len(r),
                                 't': t, 'p': pval})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / 'regional_power_summary.csv', index=False, float_format='%.4f')

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    for ax, (band, (lo, hi)) in zip(axes, BANDS.items()):
        r = regional[regional['band'] == band]
        for c, pch in zip(r['central_db'], r['peripheral_db']):
            ax.plot([0, 1], [c, pch], color='#999999', linewidth=0.8, marker='o', markersize=4, alpha=0.7)
        means = [r['central_db'].mean(), r['peripheral_db'].mean()]
        ax.plot([0, 1], means, color='black', linewidth=2.5, marker='o', markersize=8, label='Group mean')
        for xpos, m in zip([0, 1], means):
            ax.text(xpos + (-0.1 if xpos == 0 else 0.1), m + (0.12 if m >= 0 else -0.12), f'{m:+.2f} dB',
                    ha='right' if xpos == 0 else 'left', va='bottom' if m >= 0 else 'top',
                    fontsize=10, fontweight='bold')
        ax.axhline(0, color='black', linestyle='--', linewidth=1)
        ax.set_xticks([0, 1], [f'Central\n({len(CENTRAL)} channels)', f'Peripheral\n({len(PERIPHERAL)} channels)'])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(f'{band.capitalize()} ({lo:.0f}–{hi:.0f} Hz)', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Imagery − execution power (dB)')
    axes[0].legend(frameon=False, loc='best')
    fig.suptitle('Task-period power difference by channel group; one grey line per participant (n = 20)\n'
                 'Above 0: higher in imagery. Below 0: higher in execution.', fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out_dir / 'regional_power_comparison.png', dpi=200)
    plt.close(fig)

    # ---- Console summary ---------------------------------------------------
    pd.set_option('display.width', 200)
    for band in BANDS:
        d = diffs[diffs['band'] == band]
        print(f'\n=== {band} ===  channels with q<0.05: {(d["q_fdr"] < 0.05).sum()} / 64;  '
              f'imagery higher (mean) in {(d["mean_imagery_minus_execution_db"] > 0).sum()} / 64')
        print(d.reindex(d['mean_imagery_minus_execution_db'].abs().sort_values(ascending=False).index)
              .head(8)[['channel', 'region', 'mean_imagery_minus_execution_db', 'sd_across_participants_db',
                        'participants_imagery_higher', 'q_fdr']].round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
