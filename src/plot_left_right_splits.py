"""Diagrams of the left/right evaluation protocols (no data needed).

Writes the two-protocol figure and a compact participant-held-out bar.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / 'figures' / 'final_presentation'
NAVY, MID, LIGHT, TITLE = '#1F3A52', '#8FB8CE', '#DDE3E8', '#1F5F99'


def segment(ax, x, w, y, h, color, label, text_color, caption):
    ax.barh(y, w, left=x, height=h, color=color, edgecolor='white', linewidth=2)
    ax.text(x + w / 2, y, label, ha='center', va='center', fontsize=15, fontweight='bold', color=text_color)
    ax.text(x + w / 2, y - h / 2 - 0.16, caption, ha='center', va='top', fontsize=11, color='black')


fig, ax = plt.subplots(figsize=(10, 4.2))
# within participant: three runs of one person
ax.text(0, 3.05, 'Within participant (run-based)', fontsize=15, fontweight='bold', color=TITLE)
segment(ax, 0, 20 / 3, 2.5, 0.5, NAVY, 'R03', 'white', 'Training')
segment(ax, 20 / 3, 20 / 3, 2.5, 0.5, NAVY, 'R07', 'white', 'Training')
segment(ax, 40 / 3, 20 / 3, 2.5, 0.5, LIGHT, 'R11', 'black', 'Test')
ax.text(0, 1.72, 'Each run is the test run once; 45 test trials per participant', fontsize=11, style='italic')
# held-out participants: 20 people per fold
ax.text(0, 1.15, 'Participant-held-out (5 folds, 20 participants)', fontsize=15, fontweight='bold', color=TITLE)
segment(ax, 0, 12, 0.6, 0.5, NAVY, '12', 'white', 'Training')
segment(ax, 12, 4, 0.6, 0.5, MID, '4', 'black', 'Early stopping')
segment(ax, 16, 4, 0.6, 0.5, LIGHT, '4', 'black', 'Test (unseen)')
ax.text(0, -0.18, 'Every participant is in the test set once', fontsize=11, style='italic')
ax.set_xlim(0, 20); ax.set_ylim(-0.35, 3.3); ax.axis('off')
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'fig_left_right_splits.{ext}', dpi=200)
print('saved')

# compact version: participant-held-out bar only
fig, ax = plt.subplots(figsize=(10, 1.9))
ax.text(0, 1.2, 'Participant-Held-Out Evaluation (Left vs. Right)', fontsize=15, fontweight='bold', color=TITLE)
segment(ax, 0, 12, 0.6, 0.5, NAVY, '12', 'white', 'Training')
segment(ax, 12, 4, 0.6, 0.5, MID, '4', 'black', 'Validation')
segment(ax, 16, 4, 0.6, 0.5, LIGHT, '4', 'black', 'Test (unseen)')
ax.set_xlim(0, 20); ax.set_ylim(-0.05, 1.4); ax.axis('off')
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'fig_left_right_split_bar.{ext}', dpi=200)
print('saved compact')
