"""Execution vs. imagery: balanced accuracy of the three main models (seed 42).

Reads results/final_presentation/statistics/paired_bootstrap_ci.csv
(written by src/paired_model_comparison.py); no models are retrained.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / 'results' / 'final_presentation' / 'statistics' / 'paired_bootstrap_ci.csv'
OUT = ROOT / 'figures' / 'final_presentation'
MODELS = ['Ordinary CNN', 'RMS-normalized CNN', 'Absolute mu/beta spectral']
LABELS = ['Ordinary CNN', 'RMS-normalized\nCNN', 'Mu/beta spectral\nbaseline']
# grayscale fills and hatches, matching the other report figures
STYLES = [('white', '///'), ('#4d4d4d', ''), ('#bdbdbd', '')]

s = pd.read_csv(CI)
s = s[(s['cnn_seeds'] == 'seed 42') & (s['type'] == 'balanced accuracy (%)')].set_index('quantity').loc[MODELS]
fig, ax = plt.subplots(figsize=(6, 4.0))
x = range(len(MODELS))
for xi, m, (fill, hatch) in zip(x, s['participant_mean'], STYLES):
    ax.bar(xi, m, color=fill, hatch=hatch, edgecolor='black', width=0.6)
ax.errorbar(x, s['participant_mean'], yerr=[s['participant_mean'] - s['ci95_low'], s['ci95_high'] - s['participant_mean']],
            fmt='none', color='black', capsize=4)
for xi, (m, hi) in enumerate(zip(s['participant_mean'], s['ci95_high'])):
    ax.text(xi, hi + 1.5, f'{m:.1f}%', ha='center', fontsize=12)
ax.axhline(50, color='black', linestyle='--', linewidth=1)
ax.set_xticks(list(x)); ax.set_xticklabels(LABELS, fontsize=11)
ax.set_ylim(0, 100); ax.set_ylabel('Balanced accuracy (%)', fontsize=12)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'fig_model_accuracy.{ext}', dpi=200)
print(s[['participant_mean', 'ci95_low', 'ci95_high']])
