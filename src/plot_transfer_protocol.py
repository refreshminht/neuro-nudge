"""Diagram of the execution-to-imagery transfer protocol (no data needed)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'final_presentation'
BLUE, TAN, EDGE = '#0072B2', '#F2D9A6', '#444444'


def box(ax, x, y, w, h, title, lines, fill, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12',
                                facecolor=fill, edgecolor=EDGE, linewidth=1))
    ax.text(x + w / 2, y + h - 0.32, title, ha='center', va='center', fontsize=15, fontweight='bold', color=color)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.78 - 0.38 * i, line, ha='center', va='center', fontsize=12.5, color=color)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=18, linewidth=1.5, color=EDGE))


fig, ax = plt.subplots(figsize=(12, 4.2))
box(ax, 0.2, 1.35, 3.0, 1.6, 'Train', ['Run R03', 'executed movement'], BLUE, 'white')
box(ax, 4.2, 1.35, 3.0, 1.6, 'Validate', ['Run R07', 'executed movement'], BLUE, 'white')
box(ax, 8.4, 2.45, 3.4, 1.6, 'Test: execution', ['Run R11', 'executed movement'], BLUE, 'white')
box(ax, 8.4, 0.25, 3.4, 1.6, 'Test: imagery (zero-shot)', ['Runs R04, R08, R12', 'never used in training'], TAN, 'black')
arrow(ax, (3.25, 2.15), (4.15, 2.15))
arrow(ax, (7.25, 2.3), (8.35, 3.1))
arrow(ax, (7.25, 2.0), (8.35, 1.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 4.3); ax.axis('off')
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'fig_transfer_protocol.{ext}', dpi=200)
print('saved')
