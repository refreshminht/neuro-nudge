"""Figure 3: matched cross-participant EEG condition classification.

Run from neuro-nudge repository root:
 python figures/create_figure3_journal.py --out-dir figures

Inputs (all from 50-person condition classification, NOT 20-person transfer):
 results/condition_spectral_subject_50/matched_model_comparison.csv
 results/condition_cnn_subject_50/ordinary/validation_predictions_with_subject.csv
 results/condition_cnn_subject_50/power_normalized/validation_predictions_with_subject.csv
 results/condition_spectral_subject_50/absolute_log_power_validation_predictions.csv

Outputs: vector PDF, editable SVG, 600-dpi PNG.
Panel A: five-model balanced-accuracy comparison.
Panels B-D: row-normalized, matched CNN / spectral confusion matrices.
All values computed from supplied data; no re-training or test-set usage.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

MODEL_ORDER = ['cnn_ordinary', 'cnn_power_normalized', 'absolute_log_power',
               'relative_mu_beta', 'relative_spectral_shape']
MODEL_LABELS = ['CNN\nordinary', 'CNN\nRMS-normalized', 'Spectral\nabsolute power',
                'Spectral\nmu/beta ratio', 'Spectral\nrelative shape']
CM_MODELS = [ ('cnn_ordinary', 'Ordinary CNN'),
              ('cnn_power_normalized', 'RMS-normalized CNN'),
              ('absolute_log_power', 'Absolute mu/beta power') ]

def load_predictions(path: Path) -> np.ndarray:
    d = pd.read_csv(path)
    if 'condition_label' in d.columns and 'predicted_condition' in d.columns:
        y, yp = d['condition_label'].to_numpy(), d['predicted_condition'].to_numpy()
    elif 'true_condition' in d.columns and 'predicted_condition' in d.columns:
        y, yp = d['true_condition'].to_numpy(), d['predicted_condition'].to_numpy()
    else:
        raise ValueError(f'Unexpected prediction columns in {path}: {list(d.columns)}')
    y, yp = np.asarray(y,dtype=int), np.asarray(yp,dtype=int)
    if not np.isin(y,[0,1]).all() or not np.isin(yp,[0,1]).all():
        raise ValueError(f'Nonbinary condition labels in {path}')
    if len(y) != 630 or np.bincount(y,minlength=2).tolist() != [315,315]:
        raise ValueError(f'Expected 630 balanced validation trials in {path}; got {len(y)} / {np.bincount(y,minlength=2)}')
    return np.array([[( (y==i)&(yp==j)).sum() for j in (0,1)] for i in (0,1)],dtype=int)

def create(comparison: Path, ordinary: Path, normalized: Path, spectral: Path, output: Path):
    tab=pd.read_csv(comparison).set_index('model')
    missing=set(MODEL_ORDER)-set(tab.index)
    if missing: raise ValueError(f'Missing model(s) in comparison CSV: {missing}')
    ba=np.array([100*float(tab.loc[m,'validation_balanced_accuracy']) for m in MODEL_ORDER])
    mats={}
    for model,p in zip((m for m,_ in CM_MODELS), (ordinary,normalized,spectral)):
        if not p.exists(): raise FileNotFoundError(f'Missing {p}')
        mat=load_predictions(p)
        b=float((mat[0,0]/mat[0].sum()+mat[1,1]/mat[1].sum())/2)
        if not np.isclose(b, float(tab.loc[model,'validation_balanced_accuracy']),atol=1e-7):
            raise ValueError(f'Metric and predictions disagree for {model}: {b} vs {tab.loc[model,"validation_balanced_accuracy"]}')
        mats[model]=mat

    # Publication-oriented composition: only panel identifiers, data labels, and axes.
    # Grayscale is fully interpretable without a redundant color bar.
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.2,
        'axes.linewidth': 0.65, 'axes.edgecolor': '#252525',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(7.25, 5.65), facecolor='white')
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.00, 1.04],
        hspace=0.77, wspace=0.37,
        left=0.105, right=0.965, top=0.865, bottom=0.115,
    )

    # (A) Matched participant-held-out validation (S036–S042).
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(MODEL_ORDER))
    shades = ['#B3B3B3', '#343434', '#777777', '#CBCBCB', '#E3E3E3']
    ax.bar(x, ba, width=0.64, color=shades, edgecolor='#3F3F3F',
           linewidth=0.55, zorder=3)
    ax.axhline(50, ls=(0, (4, 3)), lw=0.85, color='#737373', zorder=2)
    ax.set_ylabel('Balanced accuracy (%)', labelpad=6, fontsize=8.7)
    ax.set_xticks(x, MODEL_LABELS)
    ax.set_ylim(0, 70)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlim(-0.48, 4.48)
    ax.tick_params(axis='x', length=0, pad=7, labelsize=8.1)
    ax.tick_params(axis='y', direction='out', length=3)
    ax.spines[['top', 'right']].set_visible(False)
    for i, v in enumerate(ba):
        ax.text(i, max(v+1.05, 52.5), f'{v:.1f}', ha='center', va='bottom', fontsize=8.7)
    # Panel marker is above the plot, not on top of the y-axis label.
    fig.text(0.105, 0.954, '(A)', ha='left', va='top', fontsize=9.5)

    # (B–D) Confusion matrices: grayscale encodes row percentage, each cell
    # additionally displays both exact trial counts and row percentage.
    cmap = plt.get_cmap('Greys')
    for ix, (model, name) in enumerate(CM_MODELS):
        cm = mats[model]
        pct = 100 * cm / cm.sum(axis=1, keepdims=True)
        a = fig.add_subplot(gs[1, ix])
        a.imshow(pct, cmap=cmap, vmin=0, vmax=100,
                 aspect='equal', interpolation='nearest')
        a.set_xticks([0, 1], ['Execution', 'Imagery'], fontsize=7.5)
        a.set_yticks([0, 1], ['Execution', 'Imagery'], fontsize=7.5)
        if ix == 0:
            a.set_ylabel('True condition', fontsize=8.2, labelpad=5)
        if ix == 1:
            a.set_xlabel('Predicted condition', fontsize=8.2, labelpad=7)
        # Model identity stays in-figure because it is necessary to decode panels;
        # explanatory methodological text belongs exclusively in the caption.
        a.set_title(name, fontsize=8.4, pad=11, fontweight='normal')
        a.tick_params(length=0, pad=4)
        for i in range(2):
            for j in range(2):
                v = pct[i, j]
                a.text(j, i, f'{cm[i,j]}\n({v:.1f}%)',
                       ha='center', va='center', fontsize=8.2,
                       color='white' if v >= 54 else '#171717',
                       linespacing=1.18)
        for spine in a.spines.values():
            spine.set_linewidth(0.68)
        # Align all panel letters along the same horizontal baseline.
        a.text(-0.04, 1.33, f'({"BCD"[ix]})', transform=a.transAxes,
               ha='left', va='top', fontsize=9.5, clip_on=False)

    # No colorbar: row percentages are printed inside all cells, and a bar
    # would crowd panel (D) at the target single-page manuscript width.
    output.mkdir(parents=True,exist_ok=True)
    target=output/'Figure_3_Condition_Classification_Journal'
    for ext in ('.png','.pdf','.svg'):
        fig.savefig(target.with_suffix(ext),dpi=600,facecolor='white')
    plt.close(fig)
    print('Saved', target,'[PNG/PDF/SVG]')
    for model,mat in mats.items(): print(model,mat.tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison',type=Path,default=Path('results/condition_spectral_subject_50/matched_model_comparison.csv'))
    p.add_argument('--ordinary-predictions',type=Path,default=Path('results/condition_cnn_subject_50/ordinary/validation_predictions_with_subject.csv'))
    p.add_argument('--normalized-predictions',type=Path,default=Path('results/condition_cnn_subject_50/power_normalized/validation_predictions_with_subject.csv'))
    p.add_argument('--spectral-predictions',type=Path,default=Path('results/condition_spectral_subject_50/absolute_log_power_validation_predictions.csv'))
    p.add_argument('--out-dir',type=Path,default=Path('figures'))
    a=p.parse_args()
    create(a.comparison,a.ordinary_predictions,a.normalized_predictions,a.spectral_predictions,a.out_dir)
