"""Figure 4: Stage 15 validation versus excluded-run evaluation.

Run from any folder: python figure4_nature_style.py
Requires: matplotlib, numpy
Outputs: PNG (600 dpi), PDF (vector), SVG (vector).
Values are from the NEURO 240 interim report (Stage 15), not new experiments.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Exact Stage 15 results in balanced accuracy (%).
models = ["Ordinary CNN", "RMS-normalized CNN", "Absolute spectral\npower"]
development = np.array([54.52, 59.05, 50.95])  # S029–S035; R03/R07 vs R04/R08
excluded = np.array([51.43, 50.48, 54.76])     # S036–S042; R11 vs R12

# Match the manuscript's existing grayscale figures: gray + charcoal bars,
# no background grid, thin axes, dashed 50% chance reference, simple sans serif.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})

fig, ax = plt.subplots(figsize=(6.6, 3.1), facecolor="white")
# Compact enough for manuscript page; same bar palette as Figure 3.
x = np.arange(len(models))
w = 0.33
bars_a = ax.bar(x - w/2, development, width=w, color="#bfbfbf",
                edgecolor="#8d8d8d", linewidth=0.55,
                label="Development validation", zorder=3)
bars_b = ax.bar(x + w/2, excluded, width=w, color="#4b4b4b",
                edgecolor="#373737", linewidth=0.55,
                label="Excluded-run evaluation", zorder=3)
ax.axhline(50, color="#909090", linestyle=(0, (3, 2.5)), linewidth=0.8, zorder=2)

# Small one-decimal labels match the original manuscript figures.
for group in (bars_a, bars_b):
    for bar in group:
        value = bar.get_height()
        ax.annotate(f"{value:.1f}",
                    (bar.get_x() + bar.get_width()/2, value),
                    xytext=(0, 3.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.6, color="#222222")

ax.set_ylim(0, 72)
ax.set_yticks([0, 20, 40, 60])
ax.set_ylabel("Balanced accuracy (%)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.tick_params(axis="both", direction="out", width=0.6, length=3, color="#666666")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#666666")
ax.spines["bottom"].set_color("#666666")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0),
          frameon=False, handlelength=1.1, labelspacing=0.4)
ax.grid(False)
fig.subplots_adjust(left=0.105, right=0.985, bottom=0.235, top=0.96)

out = Path(__file__).resolve().parent
for ext in ("png", "pdf", "svg"):
    options = {"dpi": 600} if ext == "png" else {}
    fig.savefig(out / f"figure4_runpair_nature.{ext}", bbox_inches="tight", pad_inches=0.045, **options)
plt.close(fig)
print(f"Saved Nature-style Figure 4 to {out}")
