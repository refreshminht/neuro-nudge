"""Minimal black-and-white experimental protocol schematic for NEURO 240.

Usage (from repository root):
    python figures/create_figure1_journal.py --out-dir figures

Creates a vector PDF, editable SVG and 600-dpi PNG. No data input required.
The figure deliberately has no heading or explanatory commentary; put these in
its accompanying manuscript caption.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

INK = '#202020'
LINE = '#515151'

def text(ax, x, y, s, size=7.5, ha='center', va='center'):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=INK,
            fontweight='normal', linespacing=1.25)

def node(ax, x, y, w, h, s, fontsize=7.3, linestyle='solid'):
    ax.add_patch(Rectangle((x, y), w, h, linewidth=.85,
                           linestyle=linestyle, facecolor='white', edgecolor=LINE))
    text(ax, x+w/2, y+h/2, s, size=fontsize)

def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8,
                                 linewidth=.85, color=LINE,
                                 shrinkA=0, shrinkB=0))

def path(ax, xs, ys):
    ax.plot(xs, ys, color=LINE, linewidth=.85, solid_capstyle='butt')


def make(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 4.15), facecolor='white')
    ax = fig.add_axes([0.022, 0.025, 0.955, 0.955])
    ax.set(xlim=(0,100), ylim=(0,100)); ax.axis('off')

    # Panel A: same-participant, run-held-out execution-to-imagery transfer
    text(ax, 1, 94.5, '(A)', size=8.2, ha='left')
    node(ax, 4, 69, 23, 16, 'Execution R03\nS001–S020\ntrain')
    node(ax, 38, 72, 24, 10, 'CNN  /  LSTM  /  CSP + LDA', fontsize=7.15)
    arrow(ax, (27,77), (38,77))
    path(ax, [62, 67], [77,77]); path(ax, [67,67], [62.5,91.5])
    for cy, title in ((91.5,'Execution R07\nvalidation'),
                      (77,'Execution R11\nheld-out'),
                      (62.5,'Imagery R04 / R08 / R12\nzero-shot')):
        arrow(ax, (67,cy), (75,cy))
        node(ax, 75,cy-6.1,24,12.2,title,fontsize=7.05)

    # Panel B: participant-held-out classification of execution vs imagery.
    text(ax, 1, 49.8, '(B)', size=8.2, ha='left')
    node(ax, 4, 26, 28, 17, 'S001–S035\nExecution R03/R07/R11\nImagery R04/R08/R12\ntrain', fontsize=7.05)
    node(ax, 39, 26, 28, 17, 'S036–S042\nExecution R03/R07/R11\nImagery R04/R08/R12\nvalidate', fontsize=7.05)
    node(ax, 74, 26, 25, 17, 'S043–S050\nreserved test', fontsize=7.25, linestyle='dashed')
    arrow(ax, (18,26), (18,18.5))
    node(ax, 4, 6, 28, 12.5, '15-channel CNN /\nspectral baselines', fontsize=7.25)
    arrow(ax, (32,12.25), (39,12.25))
    arrow(ax, (53,26), (53,18.5))
    node(ax, 39, 6, 28, 12.5, 'Participant-held-out\nvalidation', fontsize=7.25)
    # No connector to reserved test partition.

    for ext in ('pdf','svg','png'):
        fig.savefig(out_dir/f'Figure_1_Experimental_Design_Journal.{ext}',
                    bbox_inches='tight', pad_inches=.045, dpi=600,
                    facecolor='white')
    plt.close(fig)
    print('Saved:', out_dir.resolve())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='figures', type=Path)
    args = parser.parse_args()
    make(args.out_dir)
