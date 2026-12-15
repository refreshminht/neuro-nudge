"""Report-ready preprocessing figures for the NEURO 240 EEG five-subject pilot.

Run from the repository root:
    python -m src.plot_preprocessing_report

Reads existing NPZ partitions. Does not change data, train a model, or perform inference.
The QC audit numbers below are historical screening results, not rejected trials.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs_3s"
OUT = ROOT / "results" / "report_figures" / "preprocessing"

# Previously audited pilot QC counts: (all extracted epochs, flagged epochs).
# UPDATE these counts after changing screening criteria or participant selection.
QC_COUNTS = {
    "S001": (90, 65), "S002": (90, 6), "S003": (90, 76),
    "S004": (90, 86), "S005": (90, 4),
}

NAVY = "#21364D"
BLUE = "#2878A3"     # Left fist when showing class counts
ORANGE = "#CE7B28"   # Right fist; exploratory QC flags
PURPLE = "#8067A5"   # Cz electrode
TEAL = "#29817E"     # C4 electrode
GRAY = "#66717B"
GRID = "#E5EAEE"
CHANNELS = ("C3", "Cz", "C4")
CHANNEL_COLORS = (BLUE, PURPLE, TEAL)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": NAVY,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = OUT / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.11)
        print(f"Saved: {path.relative_to(ROOT)}")
    plt.close(fig)


def tidy(ax, horizontal_grid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, color=GRAY)
    if horizontal_grid:
        ax.grid(axis="y", color=GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def load_partition(name):
    path = DATA / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; generate the dataset splits first.")
    with np.load(path, allow_pickle=False) as d:
        required = {"X", "y", "channels", "start", "end", "sfreq"}
        missing = required.difference(d.files)
        if missing:
            raise ValueError(f"{path.name} is missing metadata: {sorted(missing)}")
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=np.int64)
        channels = np.asarray(d["channels"]).astype(str)
        start, end, sfreq = float(d["start"]), float(d["end"]), float(d["sfreq"])
    if X.ndim != 3 or X.shape[1] != 64 or X.shape[0] != y.size:
        raise ValueError(f"Unexpected shape in {path}: X={X.shape}, y={y.shape}")
    if len(channels) != X.shape[1] or not np.isfinite(X).all():
        raise ValueError(f"Invalid channels or nonfinite EEG in {path}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"Invalid binary labels in {path}")
    if not np.isclose(X.shape[2] / sfreq, end - start, atol=1/sfreq):
        raise ValueError(f"Window length and sampling rate disagree in {path}")
    return dict(name=name, X=X, y=y, channels=channels, start=start, end=end, sfreq=sfreq)


def electrode_indices(execution, imagery):
    def canonical(s):
        return s.strip().rstrip(".").upper()
    a = [canonical(s) for s in execution["channels"]]
    b = [canonical(s) for s in imagery["channels"]]
    if a != b:
        raise ValueError("Execution and imagery channel orders differ")
    missing = [c for c in ("C3", "CZ", "C4") if c not in a]
    if missing:
        raise ValueError(f"Missing EEG electrodes: {missing}")
    return [a.index(c) for c in ("C3", "CZ", "C4")]


def figure1_eeg_examples(execution, imagery):
    """Four comparable single-trial examples, without implying condition effects."""
    idx_ch = electrode_indices(execution, imagery)
    datasets = (execution, imagery)
    samples = []
    for d in datasets:
        for label in (0, 1):
            hits = np.flatnonzero(d["y"] == label)
            if not hits.size:
                raise ValueError(f"No trials with label {label} in {d['name']}")
            samples.append(d["X"][int(hits[0]), idx_ch, :])

    # Use identical physical plot scaling for all four exemplars.
    peak = max(float(np.max(np.abs(arr))) for arr in samples)
    spacing = max(3.0, 2.15 * peak)
    offsets = np.asarray((spacing, 0.0, -spacing))

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.9))
    fig.suptitle("Representative EEG epochs across motor conditions",
                 fontsize=11.5, fontweight="normal", y=0.972)
    panel_titles = (
        "A  Execution | left fist", "B  Execution | right fist",
        "C  Imagery | left fist", "D  Imagery | right fist",
    )
    for panel, (ax, title, arr) in enumerate(zip(axes.flat, panel_titles, samples)):
        dataset = datasets[panel // 2]
        times = dataset["start"] + np.arange(arr.shape[-1]) / dataset["sfreq"]
        for channel, signal, offset, color in zip(CHANNELS, arr, offsets, CHANNEL_COLORS):
            ax.plot(times, signal + offset, color=color, linewidth=0.85,
                    label=channel, zorder=2)

        ax.set_title(title, fontsize=9.8, fontweight="semibold", pad=7)
        ax.set_yticks(offsets, CHANNELS)
        ax.set_ylim(-1.58 * spacing, 1.58 * spacing)
        ax.set_xlim(dataset["start"], dataset["end"])
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        # Each panel is self-contained, including x/y labels and tick labels.
        ax.set_xlabel("Time from task onset (s)", fontsize=8.7)
        ax.set_ylabel("EEG channel (offset traces)", fontsize=8.7)
        ax.tick_params(axis="both", labelsize=8.0)
        tidy(ax, horizontal_grid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.55)
        # Small in-axes legend, with no separate figure-wide legend.
        ax.legend(loc="upper right", ncol=3, fontsize=7.5, frameon=False,
                  handlelength=1.35, columnspacing=0.9, borderaxespad=0.25)

    # Methodological caveats belong in the report caption, not inside the plot.
    fig.subplots_adjust(top=0.87, bottom=0.09, left=0.105, right=0.985,
                        wspace=0.28, hspace=0.44)
    save(fig, "fig_preproc_1_execution_imagery_by_class")


def figure2_partition_balance():
    names = ("train", "val", "execution_test", "imagery_test")
    labels = ("Execution\ntrain", "Execution\nvalidation",
              "Execution\ntest", "Imagery\ntest")
    counts = np.asarray([np.bincount(load_partition(n)["y"], minlength=2)
                         for n in names])
    x = np.arange(len(names))
    width = 0.33
    fig, ax = plt.subplots(figsize=(7.5, 3.85))
    ax.set_title("Left–right class balance across dataset partitions",
                 fontsize=11, fontweight="normal", pad=11)
    for j, (name, color) in enumerate((("Left fist", BLUE), ("Right fist", ORANGE))):
        bars = ax.bar(x + (j - .5) * width, counts[:, j], width, label=name,
                      color=color, edgecolor="white", linewidth=0.6, zorder=2)
        ax.bar_label(bars, padding=2.5, fontsize=8.5, color=NAVY)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Number of EEG epochs")
    ax.set_ylim(0, counts.max() * 1.29)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.legend(ncol=2, frameon=False, loc="upper left", fontsize=8.5)
    tidy(ax)
    fig.subplots_adjust(top=0.90, left=0.11, right=0.98, bottom=0.18)
    save(fig, "fig_preproc_2_partition_class_balance")


def figure3_qc_flags():
    subjects = list(QC_COUNTS)
    totals = np.asarray([QC_COUNTS[s][0] for s in subjects], dtype=int)
    flagged = np.asarray([QC_COUNTS[s][1] for s in subjects], dtype=int)
    if np.any(totals <= 0) or np.any(flagged < 0) or np.any(flagged > totals):
        raise ValueError("Invalid QC audit counts")
    fractions = flagged / totals * 100
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.set_title("Exploratory EEG quality-control flags by participant",
                 fontsize=11, fontweight="normal", pad=11)
    bars = ax.bar(subjects, fractions, width=0.60, color=ORANGE,
                  edgecolor="white", linewidth=0.65, zorder=2)
    ax.bar_label(bars,
                 labels=[f"{k}/{n}  ({p:.1f}%)" for k, n, p in zip(flagged, totals, fractions)],
                 padding=3.5, fontsize=8.5, color=NAVY)
    ax.set_ylabel("Flagged EEG epochs (%)")
    ax.set_xlabel("Participant")
    ax.set_ylim(0, 113)
    ax.set_yticks(np.arange(0, 101, 20))
    tidy(ax)
    fig.subplots_adjust(top=0.89, bottom=0.15, left=0.12, right=0.98)
    save(fig, "fig_preproc_3_exploratory_qc_flags")
    print("QC counts were taken from the prior pilot audit; update QC_COUNTS if changed.")


def main():
    print("Generating report figures from existing EEG splits (no model training).")
    execution = load_partition("execution_test")
    imagery = load_partition("imagery_test")
    figure1_eeg_examples(execution, imagery)
    figure2_partition_balance()
    figure3_qc_flags()
    print("Generated three PNGs and three vector PDFs.")


if __name__ == "__main__":
    main()
