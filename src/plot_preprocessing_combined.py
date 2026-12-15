"""Compact IEEE-style EEG preprocessing summary for the NEURO 240 pilot.

Save as: <repository>/src/plot_preprocessing_combined.py
Run at repository root: python -m src.plot_preprocessing_combined
Uses only existing outputs_3s/*.npz; does not train or preprocess data.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs_3s"
OUT = ROOT / "results" / "preprocessing_report" / "figures"
STEM = "fig_preprocessing_two_panel"

# Match clean journal typography and the CNN summary figure.
BLACK = "#181818"
BLUE = "#2878A3"
PURPLE = "#8871AE"
TEAL = "#228C8B"
ORANGE = "#D17A25"
GRID = "#E5E9ED"
CHANNEL_COLORS = (BLUE, PURPLE, TEAL)
CHANNEL_NAMES = ("C3", "Cz", "C4")
PARTITIONS = ("train", "val", "execution_test", "imagery_test")
PARTITION_LABELS = ("Execution\ntrain", "Execution\nvalidation", "Execution\ntest", "Imagery\ntest")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": BLACK, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def load_npz(name):
    path = DATA / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {path}")
    with np.load(path, allow_pickle=False) as arr:
        x = arr["X"].astype(np.float64, copy=False)
        y = arr["y"].astype(int, copy=False)
        channels = [str(ch).strip() for ch in arr["channels"]]
        sfreq = float(arr["sfreq"])
        start = float(arr["start"])
    if x.ndim != 3 or x.shape[1] != len(channels) or len(y) != len(x):
        raise ValueError(f"Unexpected data dimensions in {path}")
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Nonfinite EEG values or invalid binary labels in {path}")
    return {"X": x, "y": y, "channels": channels, "sfreq": sfreq, "start": start}


def clean_axis(ax, grid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=3, color=BLACK)
    if grid:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.7)


def main():
    data = {key: load_npz(key) for key in PARTITIONS}
    execution = data["execution_test"]
    imagery = data["imagery_test"]

    # Select first LEFT-fist example from each held-out condition, with no cherry-picking.
    traces = []
    for name, part in (("execution_test", execution), ("imagery_test", imagery)):
        matches = np.flatnonzero(part["y"] == 0)
        if not len(matches):
            raise ValueError(f"No left-fist epochs found in {name}")
        indices = []
        for ch in CHANNEL_NAMES:
            try:
                indices.append(next(i for i, value in enumerate(part["channels"])
                                    if value.lower() == ch.lower()))
            except StopIteration as exc:
                raise ValueError(f"Channel {ch} not found in {name}") from exc
        sample = part["X"][matches[0], indices, :]
        time = part["start"] + np.arange(sample.shape[-1]) / part["sfreq"]
        traces.append((time, sample))

    # Use exactly the same visual amplitude scale for both conditions.
    maximum = max(float(np.max(np.abs(x))) for _, x in traces)
    gain = 0.32 / maximum if maximum > 0 else 1.0
    offsets = np.array([2.0, 1.0, 0.0])

    fig = plt.figure(figsize=(10.8, 3.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0],
                          left=0.085, right=0.985, bottom=0.19, top=0.85,
                          wspace=0.29, hspace=0.57)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    bar_ax = fig.add_subplot(gs[:, 1])

    for k, (ax, (time, signal), condition) in enumerate(zip(
        axes, traces, ("Motor execution — left fist", "Motor imagery — left fist")
    )):
        for j, color in enumerate(CHANNEL_COLORS):
            ax.plot(time, offsets[j] + gain * signal[j],
                    color=color, linewidth=0.85, solid_capstyle="round")
        ax.set_yticks(offsets, CHANNEL_NAMES)
        ax.set_ylim(-0.49, 2.54)  # Dedicated headroom above C3 for the legend.
        ax.set_xlim(0.5, 3.5)
        ax.set_xticks(np.arange(0.5, 3.51, 0.5))
        ax.xaxis.grid(True, color=GRID, linewidth=0.65)
        ax.set_axisbelow(True)
        clean_axis(ax)
        # Keep condition titles outside the axes, away from the C3 trace.
        ax.set_title(condition, loc="left", fontsize=8.8, fontweight="normal",
                     color=BLACK, pad=7)
        if k == 0:
            handles = [Line2D([0], [0], color=c, lw=1.5, label=n)
                       for c, n in zip(CHANNEL_COLORS, CHANNEL_NAMES)]
            ax.legend(handles=handles, ncol=3, loc="upper right",
                      bbox_to_anchor=(1.0, 1.20), frameon=False,
                      handlelength=1.5, columnspacing=0.8, fontsize=8)
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Time from task onset (s)", labelpad=4)

    # One shared y-axis title for the two stacked EEG examples.
    fig.text(0.054, 0.52, "EEG channel (offset)", ha="center", va="center",
             rotation=90, fontsize=9, color=BLACK)

    # Compute trial counts directly from the stored datasets.
    counts = np.asarray([[np.count_nonzero(data[key]["y"] == label)
                          for label in (0, 1)] for key in PARTITIONS])
    xx = np.arange(len(PARTITIONS))
    width = 0.37
    left = bar_ax.bar(xx - width / 2, counts[:, 0], width, color=BLUE, label="Left fist")
    right = bar_ax.bar(xx + width / 2, counts[:, 1], width, color=ORANGE, label="Right fist")
    for bars in (left, right):
        bar_ax.bar_label(bars, padding=2.5, fontsize=8, color=BLACK)
    bar_ax.set_xticks(xx, PARTITION_LABELS)
    bar_ax.set_ylabel("Number of EEG epochs", labelpad=5)
    ceiling = int(np.ceil((counts.max() * 1.20) / 10) * 10)
    bar_ax.set_ylim(0, ceiling)
    clean_axis(bar_ax, grid=True)
    bar_ax.legend(loc="upper left", ncol=1, frameon=False,
                  fontsize=8, borderaxespad=0.45, labelspacing=0.25)

    # IEEE-style multipart labels only. Full explanation belongs in caption BELOW image.
    fig.text(0.085, 0.947, "(a)", fontsize=10, color=BLACK)
    fig.text(0.61, 0.947, "(b)", fontsize=10, color=BLACK)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        target = OUT / f"{STEM}.{ext}"
        fig.savefig(target, dpi=300, facecolor="white")
        print(f"Saved: {target}")
    plt.close(fig)
    print(f"Class counts (left, right): {dict(zip(PARTITIONS, counts.tolist()))}")
    print("Note: waveform traces are vertically offset and rescaled for display only.")


if __name__ == "__main__":
    main()
