"""Diagram of the six recording runs used for execution vs. imagery (no data needed)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'final_presentation'
RUNS = [('R03', 'execution'), ('R04', 'imagery'), ('R07', 'execution'),
        ('R08', 'imagery'), ('R11', 'execution'), ('R12', 'imagery')]
FILL = {'execution': '#0072B2', 'imagery': '#F2D9A6'}
TEXT = {'execution': 'white', 'imagery': 'black'}

fig, ax = plt.subplots(figsize=(12, 2.2))
for i, (run, kind) in enumerate(RUNS):
    ax.add_patch(FancyBboxPatch((i * 2 + 0.1, 0.1), 1.8, 1.3, boxstyle='round,pad=0.02,rounding_size=0.12',
                                facecolor=FILL[kind], edgecolor='#444444', linewidth=1))
    ax.text(i * 2 + 1, 0.95, run, ha='center', va='center', fontsize=20, fontweight='bold', color=TEXT[kind])
    ax.text(i * 2 + 1, 0.45, kind, ha='center', va='center', fontsize=14, color=TEXT[kind])
ax.set_xlim(0, 12); ax.set_ylim(0, 1.5); ax.axis('off')
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'fig_run_design.{ext}', dpi=200)
print('saved')
