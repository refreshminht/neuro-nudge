"""NEURO 240 demo: a short walkthrough of the neuro-nudge pipeline.

Step 1  Raw vs. filtered EEG for one participant (S001, run R03), with the
        left/right trial markers.
Step 2  CSP + LDA on the 15 sensorimotor channels: train on execution run R03,
        test on execution run R07, then test the same model on imagined
        movements (R04/R08/R12) with no extra training.
Step 3  The main finding: the rest-period control. The CNN separates
        execution runs from imagery runs about as well from rest as from task.

Each step waits for Enter, so you can talk over it while screen recording.

Run from the repository root:
    python -m src.demo
"""
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'outputs_3s_20'
EDF = ROOT / 'data' / 'files' / 'S001' / 'S001R03.edf'
REST = ROOT / 'results' / 'final_presentation' / 'rest_run_control' / 'rest_run_summary.csv'
CENTRAL = ['FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C3', 'C1', 'Cz', 'C2', 'C4',
           'CP3', 'CP1', 'CPz', 'CP2', 'CP4']
NAMES = {0: 'left ', 1: 'right'}
mne.set_log_level('ERROR')


def pause(msg='Press Enter to continue...'):
    input(f'\n{msg}')


def step1_raw_vs_filtered():
    print('=' * 70)
    print('STEP 1: Raw vs. filtered EEG (participant S001, execution run R03)')
    print('=' * 70)
    raw = mne.io.read_raw_edf(EDF, preload=True, verbose='ERROR')
    raw.rename_channels(lambda c: c.strip('.').replace('..', ''))
    sfreq = raw.info['sfreq']
    print(f'{len(raw.ch_names)} channels at {sfreq:.0f} Hz, {raw.times[-1]:.0f} s of recording')
    filt = raw.copy().filter(8, 30, verbose='ERROR')

    start, length = 10.0, 10.0
    a, b = int(start * sfreq), int((start + length) * sfreq)
    t = raw.times[a:b]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    for ax, data, title in ((axes[0], raw, 'Raw EEG'), (axes[1], filt, 'Filtered 8-30 Hz (mu and beta)')):
        traces = [data.get_data()[[c.upper() for c in data.ch_names].index(ch)][a:b] * 1e6 for ch in ('C3', 'C4')]
        traces = [x - x.mean() for x in traces]
        gap = 1.1 * max(np.ptp(x) for x in traces)
        for k, (ch, x) in enumerate(zip(('C3', 'C4'), traces)):
            ax.plot(t, x + k * gap, color='black', lw=0.7)
            ax.text(t[0] - 0.3, k * gap, ch, ha='right', va='center')
        ax.set_title(title, loc='left')
        ax.set_yticks([])
        for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
            if desc in ('T1', 'T2') and start <= onset <= start + length:
                ax.axvspan(onset, min(onset + dur, start + length), color='0.85', zorder=0)
                if ax is axes[0]:
                    ax.text(onset + 0.1, 1.35 * gap, 'left fist' if desc == 'T1' else 'right fist', fontsize=9)
    axes[1].set_xlabel('Time (s)')
    fig.suptitle('Shaded = one trial; we cut a 3-s window (0.5-3.5 s) from each trial', fontsize=10)
    fig.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)


def step2_decode():
    print('\n' + '=' * 70)
    print('STEP 2: Decoding left vs. right with CSP + LDA (15 sensorimotor channels)')
    print('=' * 70)
    tr, va, im = (np.load(DATA / f'{n}.npz') for n in ('train', 'val', 'imagery_test'))
    channels = [str(c) for c in tr['channels']]
    sel = [channels.index(c) for c in CENTRAL]
    model = Pipeline([('csp', CSP(n_components=4, reg=0.1, log=True, norm_trace=False, cov_est='concat')),
                      ('lda', LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))])
    print(f'Training on {len(tr["y"])} real-movement trials (run R03, 20 participants)...')
    model.fit(tr['X'][:, sel].astype(np.float64), tr['y'])

    pred = model.predict(va['X'][:, sel].astype(np.float64))
    print(f'\nTesting on {len(va["y"])} trials from a different run (R07):')
    print('  trial   true    predicted')
    for i in range(12):
        mark = 'ok' if pred[i] == va['y'][i] else '--'
        print(f'  {i + 1:>5}   {NAMES[int(va["y"][i])]}   {NAMES[int(pred[i])]}   {mark}')
    print(f'  ...\n  Balanced accuracy on R07: {100 * balanced_accuracy_score(va["y"], pred):.1f}%  (chance = 50%)')

    pause('Press Enter to test the same model on IMAGINED movements...')
    pred_im = model.predict(im['X'][:, sel].astype(np.float64))
    print(f'\nZero-shot test on {len(im["y"])} imagined-movement trials (runs R04, R08, R12),')
    print('with no imagery data used for training:')
    print(f'  Balanced accuracy: {100 * balanced_accuracy_score(im["y"], pred_im):.1f}%  (chance = 50%)')


def step3_rest_control():
    print('\n' + '=' * 70)
    print('STEP 3: The main finding - the rest-period control')
    print('=' * 70)
    print('Execution and imagery are recorded in separate runs. If the CNN reads the TASK,')
    print('it should be at chance on REST periods, where nobody is moving or imagining.\n')
    s = pd.read_csv(REST)
    s = s[s['model'] == 'RMS-normalized CNN'].set_index(['task', 'period'])
    rows = [('R03 vs R07', 'two execution runs'), ('R04 vs R08', 'two imagery runs'),
            ('four runs', 'execution runs vs imagery runs')]
    print(f'  {"comparison":<34}{"task":>8}{"rest":>8}')
    for key, label in rows:
        print(f'  {label:<34}{s.loc[(key, "task"), "participant_mean_pct"]:>7.1f}%'
              f'{s.loc[(key, "rest"), "participant_mean_pct"]:>7.1f}%')
    print('\nRest is decoded about as well as the task itself, so the CNN can tell the runs')
    print('apart without any task activity: its accuracy may reflect recording differences.')
    fig_path = ROOT / 'figures' / 'final_presentation' / 'fig_M1_rest_run_decoding.png'
    if fig_path.exists():
        plt.figure(figsize=(8, 5))
        plt.imshow(plt.imread(fig_path))
        plt.axis('off')
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.5)


def main():
    print('\nneuro-nudge demo: decoding motor execution and imagery from EEG')
    print('Code: https://github.com/refreshminht/neuro-nudge\n')
    step1_raw_vs_filtered()
    pause()
    step2_decode()
    pause()
    step3_rest_control()
    pause('Press Enter to finish.')


if __name__ == '__main__':
    main()
