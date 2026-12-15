"""Reproduce Figure 2: 20-participant left/right motor decoding.

Run at repository root:
    python figures/create_figure2_journal.py --out-dir figures

Optional source-of-truth LSTM JSONs:
    --lstm-validation results/lstm_20/validation_metrics.json
    --lstm-evaluation results/lstm_20/evaluation_metrics.json

A: R03-trained CNN / LSTM / CSP+LDA evaluated on R07 (validation).
B: Only LSTM, selected using R07, evaluated on R11 and R04/R08/R12.
No missing CNN/CSP held-out outcomes are invented.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Verified results from original S001-S020 execution decoding protocol.
DEFAULTS = {
    'cnn_val': 0.4966666666666667,
    'lstm_val': 0.6000000000000000,
    'csp_val': 0.5300000000000000,
    'lstm_exec': 0.5450847005468854,
    'lstm_imagery': 0.5545375972342265,
}


def read_json_metric(path, *keys):
    with open(path, encoding='utf-8') as f:
        value = json.load(f)
    for key in keys:
        value = value[key]
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f'Invalid balanced accuracy in {path}: {value}')
    return value


def plot_figure(out_dir: str, lstm_validation=None, lstm_evaluation=None):
    d = DEFAULTS.copy()
    if lstm_validation:
        d['lstm_val'] = read_json_metric(lstm_validation, 'validation', 'balanced_accuracy')
    if lstm_evaluation:
        d['lstm_exec'] = read_json_metric(lstm_evaluation, 'execution', 'balanced_accuracy')
        d['lstm_imagery'] = read_json_metric(lstm_evaluation, 'imagery', 'balanced_accuracy')

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.5,
        'axes.linewidth': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'savefig.facecolor': 'white',
    })
    fig = plt.figure(figsize=(7.25, 3.05), facecolor='white')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.13, 0.92], wspace=0.37,
                          left=0.112, right=0.985, bottom=0.225, top=0.855)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    for ax in (ax_a, ax_b):
        ax.set_ylim(0, 75)
        ax.set_yticks([0, 25, 50, 75])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#222222')
        ax.spines['bottom'].set_color('#222222')
        ax.tick_params(axis='both', direction='out', width=0.8, length=3.0, pad=4)
        ax.axhline(50, color='#858585', ls=(0, (3.5, 2.5)), lw=0.9, zorder=1)
        ax.set_axisbelow(True)
    ax_b.tick_params(axis='y', left=False, labelleft=False)
    ax_b.spines['left'].set_visible(False)
    ax_a.set_ylabel('Balanced accuracy (%)', labelpad=7)

    x_a = np.arange(3)
    v_a = 100*np.array([d['cnn_val'], d['lstm_val'], d['csp_val']])
    labels_a = ['CNN', 'LSTM', 'CSP + LDA']
    gray_a = ['#CECECE', '#444444', '#989898']
    ax_a.bar(x_a, v_a, width=0.58, color=gray_a, edgecolor='#222222',
             linewidth=0.7, zorder=2)
    ax_a.set_xticks(x_a, labels_a)
    ax_a.set_xlim(-0.52, 2.52)
    for x, val in zip(x_a, v_a):
        ax_a.annotate(f'{val:.1f}%', (x, val), xytext=(0, 6),
                      textcoords='offset points', ha='center', va='bottom', fontsize=9)

    # Both bars represent evaluations of the SAME LSTM; same bar shading avoids
    # suggesting that a different model was fitted to imagery.
    x_b = np.arange(2)
    v_b = 100*np.array([d['lstm_exec'], d['lstm_imagery']])
    ax_b.bar(x_b, v_b, width=0.53, color='#444444', edgecolor='#222222',
             linewidth=0.7, zorder=2)
    ax_b.set_xticks(x_b, ['Execution\nR11', 'Imagery\nR04/R08/R12'])
    ax_b.set_xlim(-0.52, 1.52)
    # Model identity is given in the external figure caption.
    # No additional label beneath panel B.
    for x, val in zip(x_b, v_b):
        ax_b.annotate(f'{val:.1f}%', (x, val), xytext=(0, 6),
                      textcoords='offset points', ha='center', va='bottom', fontsize=9)

    # Consistent regular-weight panel identifiers with comfortable margins.
    fig.text(0.054, 0.935, '(A)', ha='left', va='top', fontsize=10)
    fig.text(0.608, 0.935, '(B)', ha='left', va='top', fontsize=10)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out/'Figure_2_Decoding_and_Transfer_Journal'
    fig.savefig(stem.with_suffix('.png'), dpi=600, facecolor='white')
    fig.savefig(stem.with_suffix('.pdf'), facecolor='white')
    fig.savefig(stem.with_suffix('.svg'), facecolor='white')
    plt.close(fig)
    print('Saved PNG, PDF, SVG:', stem)
    print('Panel A R07 balanced accuracy (%):', np.round(v_a, 4).tolist())
    print('Panel B LSTM held-out balanced accuracy (%):', np.round(v_b, 4).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir', default='figures')
    p.add_argument('--lstm-validation', default=None)
    p.add_argument('--lstm-evaluation', default=None)
    a = p.parse_args()
    plot_figure(a.out_dir, a.lstm_validation, a.lstm_evaluation)
