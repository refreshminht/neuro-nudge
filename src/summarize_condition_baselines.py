"""Summarize NEURO 240 execution-vs-imagery spectral baseline validation results.

Run from neuro-nudge repository root:
    python -m src.summarize_condition_baselines --results-dir results/condition_spectral_baseline_20

Reads only saved per-subject validation results. No retraining or test-data access.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results/condition_spectral_baseline_20"))
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("--bootstrap-reps must be at least 100")

    root = args.results_dir
    names = {
        "absolute": "absolute_log_power_validation_by_subject.csv",
        "relative": "relative_mu_beta_validation_by_subject.csv",
    }
    frames = []
    for kind, filename in names.items():
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run src.run_condition_spectral_baseline first")
        df = pd.read_csv(path)
        needed = {"subject", "n_trials", "balanced_accuracy"}
        if not needed.issubset(df.columns):
            raise ValueError(f"{filename}: required columns are {sorted(needed)}")
        if df["subject"].duplicated().any():
            raise ValueError(f"{filename}: duplicate subjects")
        if not df["balanced_accuracy"].between(0, 1).all():
            raise ValueError(f"{filename}: balanced accuracy must lie between 0 and 1")
        frames.append(df[["subject", "n_trials", "balanced_accuracy"]].rename(columns={
            "n_trials": f"n_trials_{kind}",
            "balanced_accuracy": f"balanced_accuracy_{kind}",
        }))

    if set(frames[0]["subject"]) != set(frames[1]["subject"]):
        raise ValueError("The two baselines cover different participants")
    combined = frames[0].merge(frames[1], on="subject", validate="one_to_one")
    combined = combined.sort_values("subject").reset_index(drop=True)
    if not (combined["n_trials_absolute"] == combined["n_trials_relative"]).all():
        raise ValueError("Per-subject trial counts differ between baselines")
    combined["difference_absolute_minus_relative"] = (
        combined["balanced_accuracy_absolute"] - combined["balanced_accuracy_relative"]
    )
    root.mkdir(parents=True, exist_ok=True)
    combined.to_csv(root / "paired_subject_comparison.csv", index=False)

    rng = np.random.default_rng(args.seed)
    n = len(combined)
    sampled_rows = rng.integers(0, n, size=(args.bootstrap_reps, n))
    summary = []
    for name, col in [
        ("absolute_log_power", "balanced_accuracy_absolute"),
        ("relative_mu_beta", "balanced_accuracy_relative"),
        ("absolute_minus_relative", "difference_absolute_minus_relative"),
    ]:
        values = combined[col].to_numpy(dtype=float)
        bootstrap_means = values[sampled_rows].mean(axis=1)
        low, high = np.quantile(bootstrap_means, [0.025, 0.975])
        summary.append({
            "metric": name,
            "participants": n,
            "mean": float(values.mean()),
            "ci_lower_95": float(low),
            "ci_upper_95": float(high),
            "bootstrap_reps": args.bootstrap_reps,
            "bootstrap_seed": args.seed,
        })
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(root / "participant_bootstrap_summary.csv", index=False)

    x = np.arange(n)
    width = 0.39
    fig, ax = plt.subplots(figsize=(max(11, n * 0.55), 5.7))
    ax.bar(x - width / 2, combined["balanced_accuracy_absolute"] * 100,
           width=width, label="Absolute mu/beta log power")
    ax.bar(x + width / 2, combined["balanced_accuracy_relative"] * 100,
           width=width, label="Within-channel mu/beta ratio")
    ax.axhline(50, color="black", linestyle="--", linewidth=1.3,
               label="50% reference")
    ax.set_xticks(x, combined["subject"], rotation=45, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Validation balanced accuracy (%)")
    ax.set_xlabel("Participant")
    ax.set_title("Execution vs imagery: spectral baselines by participant\n"
                 "R03/R04 training → R07/R08 validation")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    fig.savefig(root / "participant_baseline_comparison.png", dpi=200)
    plt.close(fig)

    print(f"Participants: {n}; each baseline evaluated on the same subjects")
    for row in summary:
        print(f"{row['metric']:>24}: mean={100*row['mean']:.2f}% "
              f"95% participant-bootstrap CI [{100*row['ci_lower_95']:.2f}%, "
              f"{100*row['ci_upper_95']:.2f}%]")
    print(f"Saved to: {root}")
    print("Validation-only, exploratory intervals; resampling participants, not trials.")
    print("Does NOT access R11/R12, retrain models, or resolve condition/run confounding.")


if __name__ == "__main__":
    main()
