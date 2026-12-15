"""NEURO 240 — ALL six same-condition run pairs, absolute vs late-rest power.

Extends the completed R03/R07 and R04/R08 control to all same-condition pairs:
  execution: R03/R07, R03/R11, R07/R11
  imagery:   R04/R08, R04/R12, R08/R12

Each pair: S001–S035 training, S036–S042 validation, 15 electrodes,
8–30 Hz task epochs (3 s), late-rest reference (1.5 s), matching Welch
and StandardScaler + logistic regression. Paired 10,000-resample participant
bootstrap describes uncertainty in the REST - ABSOLUTE difference.

Uses the SAME functions as the previous working run-control script; preserves
its exact preprocessing and extraction choices. No changes to prior results.

Save at: src/run_all_rest_referenced_run_pairs.py
Run from repository root:
    python -m src.run_all_rest_referenced_run_pairs
Optional fresh output directory:
    python -m src.run_all_rest_referenced_run_pairs --out-dir results/final_presentation/rest_run_control/all_pairs_v2

NOTE: validation-run resting EEG is used for UNSUPERVISED run-specific
calibration. Above-chance decoding does not identify fatigue/alertness causes;
near-chance decoding does not establish removal of ALL run confounds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

from src.run_rest_referenced_spectral import CHANNELS, SFREQ, WINDOW_SECONDS, extract_rest_reference, read_split
from src.run_rest_referenced_run_control import (
    TRAIN, VALIDATION, RESERVED, N_BOOTSTRAP, BOOTSTRAP_SEED,
    ensure, validate_manifest, load_rest_manifest, features, model_fit_predict,
    participant_results, paired_bootstrap,
)

PAIRS = {
    "execution_R03_vs_R07": ("R03", "R07"),
    "execution_R03_vs_R11": ("R03", "R11"),
    "execution_R07_vs_R11": ("R07", "R11"),
    "imagery_R04_vs_R08": ("R04", "R08"),
    "imagery_R04_vs_R12": ("R04", "R12"),
    "imagery_R08_vs_R12": ("R08", "R12"),
}


def figure(summary: pd.DataFrame, out_dir: Path) -> None:
    names = list(PAIRS)
    labels = ["Execution: " + a + " vs " + b if name.startswith("execution")
              else "Imagery: " + a + " vs " + b
              for name, (a, b) in PAIRS.items()]
    fig, ax = plt.subplots(figsize=(9.1, 5.5))
    y = np.arange(len(names))
    height = 0.34
    for offset, method, label, shade in [
        (-height / 2, "matched_absolute", "Absolute task mu/beta", "0.72"),
        (height / 2, "rest_referenced", "Task/rest mu/beta", "0.28"),
    ]:
        values = []
        for name in names:
            selection = summary.loc[(summary.pair == name) & (summary.method == method), "balanced_accuracy"]
            ensure(len(selection) == 1, f"Missing or repeated summary for {name}, {method}")
            values.append(float(selection.iloc[0]) * 100)
        bars = ax.barh(y + offset, values, height=height, color=shade,
                       edgecolor="black", linewidth=0.7, label=label)
        for bar, value in zip(bars, values):
            ax.text(min(value + 0.6, 96), bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f}%", va="center", fontsize=9)
    ax.axvline(50, color="0.35", linestyle="--", linewidth=1.0, label="Chance (50%)")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Validation balanced accuracy (%)")
    ax.set_title("Same-condition run discrimination: all six run pairs")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_all_rest_run_pairs.png", dpi=300)
    fig.savefig(out_dir / "fig_all_rest_run_pairs.pdf")
    plt.close(fig)


def aggregate_by_condition(participant_df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive, equally weighted pair-mean BA per participant and condition.

    Resampling unit is still participant, not three correlated pairs; this
    summary is for visualization/context, not an independent replication.
    """
    df = participant_df.copy()
    df["condition"] = df["pair"].str.split("_").str[0]
    avg = df.groupby(["condition", "subject", "method"], as_index=False).balanced_accuracy.mean()
    rows = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for condition, group in avg.groupby("condition"):
        pivot = group.pivot(index="subject", columns="method", values="balanced_accuracy").sort_index()
        ensure(set(pivot.index) == VALIDATION and not pivot.isna().any().any(),
               f"Incomplete paired participant means for {condition}")
        diff = (pivot["rest_referenced"] - pivot["matched_absolute"]).to_numpy()
        bootstrap_idx = rng.integers(0, len(diff), size=(N_BOOTSTRAP, len(diff)))
        lo, hi = np.percentile(diff[bootstrap_idx].mean(axis=1), [2.5, 97.5])
        rows.append({"condition": condition, "n_pairs": 3, "n_participants": len(diff),
                     "participant_pair_mean_absolute_ba": pivot["matched_absolute"].mean(),
                     "participant_pair_mean_rest_ba": pivot["rest_referenced"].mean(),
                     "paired_difference_pp": 100 * diff.mean(),
                     "ci_low_95_pp": 100 * lo, "ci_high_95_pp": 100 * hi,
                     "bootstrap_reps": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("outputs_condition_subject_50"))
    ap.add_argument("--rest-manifest", type=Path,
                    default=Path("results/final_presentation/rest_referenced_spectral/rest_annotation_manifest.csv"))
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/final_presentation/rest_run_control/all_pairs"))
    args = ap.parse_args()
    ensure(not args.out_dir.exists() or not any(args.out_dir.iterdir()),
           f"Output folder is not empty; choose another --out-dir: {args.out_dir}")
    validate_manifest(args.data_dir)
    Xtr, ytr_condition, mtr = read_split(args.data_dir, "train", TRAIN)
    Xva, yva_condition, mva = read_split(args.data_dir, "val", VALIDATION)

    for split, labels, meta, expected in [
        ("training", ytr_condition, mtr, TRAIN),
        ("validation", yva_condition, mva, VALIDATION),
    ]:
        for pair, (run0, run1) in PAIRS.items():
            subset = meta.run.isin((run0, run1))
            exp_label = 0 if pair.startswith("execution") else 1
            ensure(subset.any() and np.all(labels[subset] == exp_label),
                   f"Incorrect condition labels for {split} {pair}")
            counts = meta.loc[subset].groupby("subject").run.nunique()
            ensure(set(counts.index) == expected and (counts == 2).all(),
                   f"Missing participant/run cells for {split} {pair}")

    runs = {run for pair in PAIRS.values() for run in pair}
    required = {(subject, run) for subject in TRAIN | VALIDATION for run in runs}
    rest = load_rest_manifest(args.rest_manifest, required)
    references = {}
    ref_rows = []
    groups = list(rest.groupby(["subject", "run"], sort=True))
    print(f"Processing {len(groups)} recordings, one late-rest reference per participant/run...", flush=True)
    for index, ((subject, run), group) in enumerate(groups, start=1):
        paths = group.edf_file.unique()
        ensure(len(paths) == 1, f"Multiple EDF paths for {subject}/{run}")
        ref, n_windows = extract_rest_reference(group, Path(paths[0]))
        references[(subject, run)] = ref
        ref_rows.append({"subject": subject, "run": run, "n_rest_windows": n_windows,
                         "window_seconds": WINDOW_SECONDS, "edf_file": paths[0]})
        if index % 20 == 0 or index == len(groups):
            print(f"  Rest references: {index}/{len(groups)}", flush=True)

    summaries, prediction_parts = [], []
    for pair, (run0, run1) in PAIRS.items():
        tr_indices = np.flatnonzero(mtr.run.isin((run0, run1)).to_numpy())
        va_indices = np.flatnonzero(mva.run.isin((run0, run1)).to_numpy())
        mt = mtr.iloc[tr_indices].reset_index(drop=True)
        mv = mva.iloc[va_indices].reset_index(drop=True)
        ytr = (mt.run == run1).to_numpy(dtype=int)
        yva = (mv.run == run1).to_numpy(dtype=int)
        ensure(np.array_equal(np.bincount(ytr, minlength=2), [525, 525]),
               f"Unexpected training class counts for {pair}")
        ensure(np.array_equal(np.bincount(yva, minlength=2), [105, 105]),
               f"Unexpected validation class counts for {pair}")
        print(f"\n{pair}: training {len(ytr)}, validation {len(yva)}", flush=True)
        for method, normalized in [("matched_absolute", False), ("rest_referenced", True)]:
            ftr = features(Xtr[tr_indices], mt, references, normalized=normalized)
            fva = features(Xva[va_indices], mv, references, normalized=normalized)
            pred = model_fit_predict(ftr, ytr, fva)
            ba = balanced_accuracy_score(yva, pred)
            recalls = recall_score(yva, pred, labels=[0, 1], average=None, zero_division=0)
            cm = confusion_matrix(yva, pred, labels=[0, 1])
            summaries.append({"pair": pair, "run_label_0": run0, "run_label_1": run1,
                              "method": method, "balanced_accuracy": ba,
                              "run0_recall": float(recalls[0]), "run1_recall": float(recalls[1]),
                              "n_train": len(ytr), "n_validation": len(yva),
                              "n_features": ftr.shape[1], "confusion_matrix": json.dumps(cm.tolist())})
            result = mv[["subject", "run", "condition_label"]].copy()
            if "hand" in mv.columns:
                result["hand"] = mv.hand.to_numpy()
            result.insert(0, "pair", pair)
            result.insert(1, "method", method)
            result["trial_index_in_validation_split"] = va_indices
            result["true_run_label"] = yva
            result["predicted_run_label"] = pred
            result["correct"] = (pred == yva).astype(int)
            prediction_parts.append(result)
            print(f"  {method}: BA={ba*100:.2f}%", flush=True)

    summary_df = pd.DataFrame(summaries)
    pred_df = pd.concat(prediction_parts, ignore_index=True)
    participant_df = participant_results(pred_df)
    bootstrap_df = paired_bootstrap(participant_df)
    condition_df = aggregate_by_condition(participant_df)

    # Reproduce the two previous run-pair results as an implementation parity check.
    reference_ba = {
        ("execution_R03_vs_R07", "matched_absolute"): 0.5952380952380952,
        ("execution_R03_vs_R07", "rest_referenced"): 0.49523809523809526,
        ("imagery_R04_vs_R08", "matched_absolute"): 0.5333333333333333,
        ("imagery_R04_vs_R08", "rest_referenced"): 0.49523809523809526,
    }
    for (pair, method), expected in reference_ba.items():
        values = summary_df.loc[(summary_df.pair == pair) & (summary_df.method == method), "balanced_accuracy"]
        ensure(len(values) == 1, f"Missing previously evaluated pair {pair}/{method}")
        if not np.isclose(float(values.iloc[0]), expected, atol=1e-10, rtol=0):
            print(f"WARNING: Previous {pair}/{method} BA {expected:.6f} != new {values.iloc[0]:.6f}; "
                  "investigate estimator/data differences before interpreting new results.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_dir / "all_run_pairs_model_summary.csv", index=False)
    pred_df.to_csv(args.out_dir / "all_run_pairs_predictions.csv", index=False)
    participant_df.to_csv(args.out_dir / "all_run_pairs_participant_ba.csv", index=False)
    bootstrap_df.to_csv(args.out_dir / "all_run_pairs_paired_bootstrap.csv", index=False)
    condition_df.to_csv(args.out_dir / "all_run_pairs_condition_summary.csv", index=False)
    pd.DataFrame(ref_rows).to_csv(args.out_dir / "all_run_pairs_rest_references.csv", index=False)
    figure(summary_df, args.out_dir)
    config = {
        "analysis": "six within-condition run pairs; exploratory participant-held-out validation",
        "pairs": {name: list(pair) for name, pair in PAIRS.items()},
        "train_subjects": sorted(TRAIN), "validation_subjects": sorted(VALIDATION),
        "reserved_subjects_not_read": sorted(RESERVED),
        "sampling_rate_hz": SFREQ, "channels": CHANNELS,
        "task_epoch_seconds": [0.5, 3.5], "rest_window_seconds": WINDOW_SECONDS,
        "rest_preprocessing": "Reuse src.run_rest_referenced_spectral.extract_rest_reference; 8–30 Hz FIR filtered continuous EDF",
        "spectral_features": "Reuse src.run_rest_referenced_run_control.features; 30 mu/beta power features",
        "matched_classifier": "StandardScaler fitted on training data + logistic regression C=1 lbfgs max_iter=2000",
        "bootstrap": {"resamples": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED,
                      "unit": "participant; retain paired classifier predictions"},
        "cautions": [
            "The paired run comparisons are not statistically independent; aggregate summary resamples participants.",
            "Validation-run late-rest EEG provides unsupervised test-time calibration.",
            "Condition and recording run remain linked in execution-vs-imagery classification.",
            "Task EEG lasts 3 s; late-rest reference lasts 1.5 s.",
            "Near-chance decoding does not prove absence of run-specific information.",
            "This script does not evaluate rest-only run decoding or CNN representations.",
            "The study uses seven validation participants; confidence intervals are exploratory.",
        ],
    }
    (args.out_dir / "all_run_pairs_configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nPaired (rest - absolute) differences and 95% bootstrap CIs:")
    for row in bootstrap_df.itertuples(index=False):
        print(f"  {row.pair}: {row.mean_paired_difference_pp:+.2f} pp "
              f"[{row.ci_low_95_pp:+.2f}, {row.ci_high_95_pp:+.2f}]")
    print("\nDescriptive average across three pairs per condition:")
    for row in condition_df.itertuples(index=False):
        print(f"  {row.condition}: {row.paired_difference_pp:+.2f} pp "
              f"[{row.ci_low_95_pp:+.2f}, {row.ci_high_95_pp:+.2f}]")
    print(f"\nSaved new files to: {args.out_dir}")
    print("Original experiment outputs unchanged; S043-S050 were not loaded.")


if __name__ == "__main__":
    main()
