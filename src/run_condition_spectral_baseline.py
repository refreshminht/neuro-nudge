"""NEURO 240: interpretable execution-vs-imagery spectral baseline.

Reads ONLY outputs_condition_20/{train,val}.npz and corresponding metadata.
Training: R03 (execution) / R04 (imagery).
Validation: R07 (execution) / R08 (imagery).
Does not load R11/R12. Results are exploratory; condition and run ID are confounded.

Usage (from repository root):
 python -m src.run_condition_spectral_baseline --data-dir outputs_condition_20
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NAMES = ["Execution", "Imagery"]
BANDS = [("mu", 8.0, 13.0), ("beta", 13.0, 30.0)]


def load_partition(root, name, expected_runs):
    with np.load(root / f"{name}.npz", allow_pickle=False) as z:
        X = z["X"].astype(np.float64)
        y = z["y"].astype(np.int64)
        channels = [str(c) for c in z["channels"].tolist()]
        fs = float(z["sfreq"])
        start, end = float(z["start"]), float(z["end"])
    metadata = pd.read_csv(root / f"{name}_metadata.csv")
    if X.shape[1:] != (15, 480) or not np.isfinite(X).all():
        raise ValueError(f"{name}: invalid EEG data shape or values: {X.shape}")
    if not np.allclose([fs, start, end], [160.0, 0.5, 3.5]):
        raise ValueError(f"{name}: incorrect sampling frequency or epoch window")
    if len(y) != len(X) or len(metadata) != len(y):
        raise ValueError(f"{name}: metadata length mismatch")
    if not np.array_equal(metadata["condition_label"].to_numpy(dtype=int), y):
        raise ValueError(f"{name}: label/metadata mismatch")
    if set(metadata["run"].unique()) != set(expected_runs):
        raise ValueError(f"{name}: unexpected runs {sorted(metadata['run'].unique())}")
    if np.bincount(y, minlength=2).min() == 0:
        raise ValueError(f"{name}: both classes are required")
    return X, y, metadata, channels


def power_features(X, sfreq=160.0):
    # Original EEG in volts. Welch PSD is evaluated per epoch/channel.
    freqs, psd = welch(X * 1e6, fs=sfreq, nperseg=256, noverlap=128,
                       axis=-1, detrend="constant")
    powers = []
    for _, lo, hi in BANDS:
        keep = (freqs >= lo) & (freqs <= hi)
        powers.append(trapezoid(psd[..., keep], freqs[keep], axis=-1))
    return np.stack(powers, axis=-1)  # [epoch, channel, band]


def make_features(powers, kind):
    if kind == "absolute_log_power":
        return (10 * np.log10(np.maximum(powers, 1e-12))).reshape(len(powers), -1)
    if kind == "relative_mu_beta":
        # Ratio removes common multiplicative amplitude per channel but not
        # spectral-shape differences, artifacts, or run/condition confounding.
        ratio = np.log(np.maximum(powers[..., 0], 1e-12) /
                       np.maximum(powers[..., 1], 1e-12))
        return ratio
    raise ValueError(kind)


def save_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    for (r, c), count in np.ndenumerate(cm):
        ax.text(c, r, str(int(count)), ha="center", va="center", fontsize=15,
                color="white" if count >= cm.max() * 0.58 else "black")
    ax.set_xticks(range(2), NAMES)
    ax.set_yticks(range(2), NAMES)
    ax.set_xlabel("Predicted condition")
    ax.set_ylabel("True condition")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Trials", shrink=0.75)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("outputs_condition_20"))
    p.add_argument("--results-dir", type=Path,
                   default=Path("results/condition_spectral_baseline_20"))
    args = p.parse_args()
    train, ytrain, mtrain, ctr = load_partition(args.data_dir, "train", [3, 4])
    val, yval, mval, cva = load_partition(args.data_dir, "val", [7, 8])
    if ctr != cva:
        raise ValueError("Train and validation channel order differ")
    print(f"Train: {train.shape} R03/R04 | counts {np.bincount(ytrain).tolist()}")
    print(f"Validation: {val.shape} R07/R08 | counts {np.bincount(yval).tolist()}")
    print("Test R11/R12 are NOT accessed. Condition/run confounding remains.")
    train_power = power_features(train)
    val_power = power_features(val)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for kind in ("absolute_log_power", "relative_mu_beta"):
        Xtr = make_features(train_power, kind)
        Xva = make_features(val_power, kind)
        # Both scaling and classifier are fitted exclusively on R03/R04.
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, max_iter=3000, random_state=42))
        clf.fit(Xtr, ytrain)
        train_pred = clf.predict(Xtr)
        pred = clf.predict(Xva)
        cm = confusion_matrix(yval, pred, labels=[0, 1])
        row = {"feature_set": kind, "n_train": len(ytrain), "n_val": len(yval),
               "train_balanced_accuracy": balanced_accuracy_score(ytrain, train_pred),
               "validation_accuracy": accuracy_score(yval, pred),
               "validation_balanced_accuracy": balanced_accuracy_score(yval, pred),
               "predicted_execution": int((pred == 0).sum()),
               "predicted_imagery": int((pred == 1).sum())}
        summaries.append(row)
        print(f"{kind}: train BA={row['train_balanced_accuracy']:.3f}, "
              f"val BA={row['validation_balanced_accuracy']:.3f}, "
              f"predictions={[row['predicted_execution'],row['predicted_imagery']]}")
        out = mval[["subject", "run", "hand", "condition_label"]].copy()
        out["prediction"] = pred
        out["correct"] = pred == yval
        out.to_csv(args.results_dir / f"{kind}_validation_predictions.csv", index=False)
        by_subject = []
        for subject, group in out.groupby("subject"):
            by_subject.append({"subject": subject,
                               "n_trials": len(group),
                               "balanced_accuracy": balanced_accuracy_score(
                                   group["condition_label"], group["prediction"])})
        pd.DataFrame(by_subject).to_csv(
            args.results_dir / f"{kind}_validation_by_subject.csv", index=False)
        save_confusion(cm, f"{kind.replace('_', ' ').title()} — R07/R08 validation",
                       args.results_dir / f"{kind}_confusion_matrix.png")
        (args.results_dir / f"{kind}_metrics.json").write_text(json.dumps(
            {**row, "confusion_matrix": cm.tolist()}, indent=2), encoding="utf-8")
    pd.DataFrame(summaries).to_csv(args.results_dir / "comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labs = ["Absolute mu/beta\nlog power", "Within-channel\nmu/beta ratio"]
    values = [100 * r["validation_balanced_accuracy"] for r in summaries]
    ax.bar(labs, values, width=0.55)
    ax.axhline(50, color="black", linestyle="--", label="50% reference")
    ax.set_ylabel("Validation balanced accuracy (%)")
    ax.set_ylim(0, max(65, max(values) + 10))
    ax.legend()
    ax.set_title("Spectral-feature baselines: execution vs imagery\nR03/R04 train → R07/R08 validate")
    for i, value in enumerate(values):
        ax.text(i, value + 1.1, f"{value:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(args.results_dir / "spectral_baseline_comparison.png", dpi=200)
    plt.close(fig)
    print(f"Saved results to: {args.results_dir}")
    print("Exploratory only; cannot isolate neural condition information from run effects.")


if __name__ == "__main__":
    main()
