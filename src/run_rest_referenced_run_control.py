"""NEURO 240 — within-condition recording-run spectral control.

Question: can two recording runs of the SAME motor condition be distinguished
from their task EEG, and does *within-run late-rest referencing* change that?

For each pair (R03,R07) and (R04,R08), fit TWO logistic regressions:
  1. Absolute task mu/beta log power (matched spectral estimator).
  2. Task mu/beta power relative to late-rest power from the SAME run.

Both pipelines share the exact task epochs, participants, labels, channels,
Welch settings and training-only StandardScaler. Validation-run rest EEG is
used for UNSUPERVISED run-specific test-time calibration: NOT a deployment-
ready, calibration-free result. Normalization may retain run signatures.

Uses the original rest annotation manifest and PhysioNet EDFs; does not touch
reserved participants S043–S050 or alter existing results.

Run from repository ROOT after saving in src/:
    python -m src.run_rest_referenced_run_control

Requires the existing src/run_rest_referenced_spectral.py in the same folder.
Output directory must be empty/nonexistent to avoid overwriting earlier runs.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Reuse EXACTLY the task/rest estimator and continuous-EDF filtering validated
# for the prior 65.08% execution-versus-imagery analysis.
from src.run_rest_referenced_spectral import (
    CHANNELS, EPS, SFREQ, WINDOW_SECONDS, band_power,
    extract_rest_reference, normalize_run, normalize_subject, read_split,
)

PAIRS = {
    "execution_R03_vs_R07": ("R03", "R07"),
    "imagery_R04_vs_R08": ("R04", "R08"),
}
TRAIN = {f"S{i:03d}" for i in range(1, 36)}
VALIDATION = {f"S{i:03d}" for i in range(36, 43)}
RESERVED = {f"S{i:03d}" for i in range(43, 51)}
BANDS = ("mu", "beta")
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 42


def ensure(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_manifest(root: Path) -> None:
    data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ensure(data.get("protocol") == "cross-participant development validation; all three runs per condition",
           "Unexpected dataset protocol")
    for key, expected in (("train_subjects", TRAIN),
                          ("validation_subjects", VALIDATION),
                          ("RESERVED_test_subjects_not_read", RESERVED)):
        found = {normalize_subject(v) for v in data[key]}
        ensure(found == expected, f"Incorrect participant split in manifest: {key}")


def load_rest_manifest(path: Path, required_pairs: set[tuple[str, str]]) -> pd.DataFrame:
    rest = pd.read_csv(path)
    required_cols = {"subject", "run", "late_start_s", "late_end_s", "late_duration_s", "edf_file", "annotation_index"}
    ensure(required_cols.issubset(rest.columns), f"Rest manifest missing {required_cols-set(rest.columns)}")
    rest["subject"] = rest.subject.map(normalize_subject)
    rest["run"] = rest.run.map(normalize_run)
    rest = rest.loc[[pair in required_pairs for pair in zip(rest.subject, rest.run)]].copy()
    found_pairs = set(zip(rest.subject, rest.run))
    ensure(found_pairs == required_pairs, f"Required rest recordings missing: {sorted(required_pairs-found_pairs)[:5]}")
    ensure((rest.late_duration_s >= WINDOW_SECONDS).all(), "Late rest shorter than 1.5 seconds")
    ensure((rest.late_end_s > rest.late_start_s).all(), "Invalid rest interval boundaries")
    ensure(not rest.duplicated(["subject", "run", "annotation_index"]).any(), "Duplicated rest annotations")
    paths = [Path(p) for p in rest.edf_file.unique()]
    absent = [str(p) for p in paths if not p.is_file()]
    ensure(not absent, f"Missing EDF recording(s), e.g.: {absent[:2]}")
    return rest


def model_fit_predict(train_x: np.ndarray, ytrain: np.ndarray, valid_x: np.ndarray) -> np.ndarray:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000))
    clf.fit(train_x, ytrain)
    return clf.predict(valid_x).astype(int)


def features(X: np.ndarray, meta: pd.DataFrame, references: dict, normalized: bool) -> np.ndarray:
    # Welch: 160 Hz, nperseg=160, noverlap=80, nfft=256, constant detrend.
    # Task epochs are 3 s; rest reference windows are 1.5 s.
    powers = band_power(X)
    columns = []
    for band in BANDS:
        p_task = powers[band]
        if normalized:
            p_rest = np.stack([references[(s, r)][band] for s, r in zip(meta.subject, meta.run)])
            columns.append(10.0 * np.log10(np.maximum(p_task, EPS) / np.maximum(p_rest, EPS)))
        else:
            columns.append(10.0 * np.log10(np.maximum(p_task, EPS)))
    out = np.concatenate(columns, axis=1)
    ensure(out.shape == (len(X), 30), f"Unexpected feature shape: {out.shape}")
    ensure(np.isfinite(out).all(), "Nonfinite spectral features")
    return out


def participant_results(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pair, method, subject), group in pred.groupby(["pair", "method", "subject"], sort=True):
        counts = group.true_run_label.value_counts()
        ensure(set(counts.index) == {0, 1}, f"Missing class for participant {subject}, pair {pair}")
        y = group.true_run_label.to_numpy(dtype=int)
        p = group.predicted_run_label.to_numpy(dtype=int)
        recalls = recall_score(y, p, labels=[0, 1], average=None, zero_division=0)
        rows.append({"pair": pair, "method": method, "subject": subject,
                     "n_validation_trials": len(group),
                     "balanced_accuracy": balanced_accuracy_score(y, p),
                     "run0_recall": recalls[0], "run1_recall": recalls[1]})
    return pd.DataFrame(rows)


def paired_bootstrap(subject_df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    records = []
    for pair, group in subject_df.groupby("pair", sort=True):
        pivot = group.pivot(index="subject", columns="method", values="balanced_accuracy")
        ensure(set(pivot.index) == VALIDATION, f"Participant mismatch for {pair}")
        ensure(not pivot.isna().any().any(), f"Missing paired BA for {pair}")
        difference = (pivot["rest_referenced"] - pivot["matched_absolute"]).to_numpy()
        indices = rng.integers(0, len(difference), size=(N_BOOTSTRAP, len(difference)))
        replicate_means = difference[indices].mean(axis=1)
        low, high = np.percentile(replicate_means, [2.5, 97.5])
        records.append({"pair": pair, "comparison": "rest_referenced minus matched_absolute",
                        "n_validation_participants": len(difference),
                        "mean_paired_difference_pp": 100 * difference.mean(),
                        "ci_low_95_pp": 100 * low, "ci_high_95_pp": 100 * high,
                        "improved_participants": int((difference > 0).sum()),
                        "bootstrap_reps": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED})
    return pd.DataFrame(records)


def make_figure(summary: pd.DataFrame, out_dir: Path) -> None:
    order = list(PAIRS)
    fig, ax = plt.subplots(figsize=(7.7, 4.8))
    centers = np.arange(len(order), dtype=float)
    width = 0.30
    for j, (method, label, shade) in enumerate([
        ("matched_absolute", "Absolute task mu/beta", "0.72"),
        ("rest_referenced", "Task/rest mu/beta", "0.28"),
    ]):
        vals = [100.0 * float(summary.loc[(summary.pair == pair) & (summary.method == method),
                                          "balanced_accuracy"].iloc[0]) for pair in order]
        positions = centers + (j - 0.5) * width
        bars = ax.bar(positions, vals, width=width, label=label, color=shade, edgecolor="black", linewidth=0.9)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, value + 0.9, f"{value:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.axhline(50, color="0.35", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticks(centers, ["Execution: R03 vs R07", "Imagery: R04 vs R08"])
    ax.set_ylabel("Validation balanced accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Same-condition run decoding: absolute vs rest-referenced power")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_rest_run_comparison.{extension}", dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("outputs_condition_subject_50"))
    ap.add_argument("--rest-manifest", type=Path,
                    default=Path("results/final_presentation/rest_referenced_spectral/rest_annotation_manifest.csv"))
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/final_presentation/rest_run_control/spectral_task_rest_1p5s"))
    args = ap.parse_args()
    ensure(not args.out_dir.exists() or not any(args.out_dir.iterdir()),
           f"Output directory already has files; choose a new --out-dir: {args.out_dir}")
    validate_manifest(args.data_dir)
    Xtr, ytr_condition, mtr = read_split(args.data_dir, "train", TRAIN)
    Xva, yva_condition, mva = read_split(args.data_dir, "val", VALIDATION)
    for split, labels, meta in [("train", ytr_condition, mtr), ("val", yva_condition, mva)]:
        for pair_name, (run0, run1) in PAIRS.items():
            subset = meta.run.isin((run0, run1))
            ensure(subset.any(), f"Missing {pair_name} {split} trials")
            expected_condition = 0 if run0 in ("R03", "R07") else 1
            ensure(np.all(labels[subset] == expected_condition),
                   f"Condition mismatch in {split} {pair_name}")
            # Each participant must contribute to BOTH runs, avoiding a subject/run confound.
            per_subject = meta.loc[subset].groupby("subject").run.nunique()
            expected_subjects = TRAIN if split == "train" else VALIDATION
            ensure(set(per_subject.index) == expected_subjects and (per_subject == 2).all(),
                   f"Missing participant/run combination in {split} {pair_name}")

    relevant_runs = {r for runs in PAIRS.values() for r in runs}
    expected_pairs = {(subject, run) for subject in TRAIN | VALIDATION for run in relevant_runs}
    manifest = load_rest_manifest(args.rest_manifest, expected_pairs)
    references = {}
    reference_rows = []
    groups = list(manifest.groupby(["subject", "run"], sort=True))
    print(f"Processing {len(groups)} EDF recordings for run-specific late-rest references...", flush=True)
    for index, ((subject, run), group) in enumerate(groups, 1):
        paths = group.edf_file.unique()
        ensure(len(paths) == 1, f"Multiple EDF paths for {subject} {run}")
        ref, n_windows = extract_rest_reference(group, Path(paths[0]))
        references[(subject, run)] = ref
        reference_rows.append({"subject": subject, "run": run, "n_rest_windows": n_windows,
                               "window_seconds": WINDOW_SECONDS, "edf_file": paths[0]})
        if index % 20 == 0 or index == len(groups):
            print(f"  Rest references: {index}/{len(groups)}", flush=True)

    predictions = []
    summary = []
    for pair, (run0, run1) in PAIRS.items():
        train_indices = np.flatnonzero(mtr.run.isin((run0, run1)).to_numpy())
        val_indices = np.flatnonzero(mva.run.isin((run0, run1)).to_numpy())
        mt = mtr.iloc[train_indices].reset_index(drop=True)
        mv = mva.iloc[val_indices].reset_index(drop=True)
        ytrain = (mt.run == run1).to_numpy(dtype=int)
        yvalid = (mv.run == run1).to_numpy(dtype=int)
        ensure(set(np.unique(ytrain)) == {0, 1} and set(np.unique(yvalid)) == {0, 1},
               f"Missing run classes for {pair}")
        print(f"\n{pair}: training {len(ytrain)} trials; validation {len(yvalid)} trials", flush=True)
        for method, norm in (("matched_absolute", False), ("rest_referenced", True)):
            Ftr = features(Xtr[train_indices], mt, references, normalized=norm)
            Fva = features(Xva[val_indices], mv, references, normalized=norm)
            pred = model_fit_predict(Ftr, ytrain, Fva)
            ba = balanced_accuracy_score(yvalid, pred)
            recalls = recall_score(yvalid, pred, labels=[0, 1], average=None, zero_division=0)
            cm = confusion_matrix(yvalid, pred, labels=[0, 1])
            summary.append({"pair": pair, "run_label_0": run0, "run_label_1": run1,
                            "method": method, "balanced_accuracy": ba,
                            "run0_recall": float(recalls[0]), "run1_recall": float(recalls[1]),
                            "n_train": len(ytrain), "n_validation": len(yvalid),
                            "n_features": Fva.shape[1], "confusion_matrix": json.dumps(cm.tolist())})
            out = mv[["subject", "run", "condition_label"]].copy()
            if "hand" in mv.columns:
                out["hand"] = mv.hand.to_numpy()
            out.insert(0, "pair", pair)
            out.insert(1, "method", method)
            out["trial_index_in_validation_split"] = val_indices
            out["true_run_label"] = yvalid
            out["predicted_run_label"] = pred
            out["correct"] = (pred == yvalid).astype(int)
            predictions.append(out)
            print(f"  {method}: BA={100 * ba:.2f}%; run recalls={100 * recalls[0]:.1f}%, {100 * recalls[1]:.1f}%", flush=True)

    summary_df = pd.DataFrame(summary)
    predictions_df = pd.concat(predictions, ignore_index=True)
    participant_df = participant_results(predictions_df)
    bootstrap_df = paired_bootstrap(participant_df)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.out_dir / "rest_run_model_summary.csv", index=False)
    predictions_df.to_csv(args.out_dir / "rest_run_predictions.csv", index=False)
    participant_df.to_csv(args.out_dir / "rest_run_participant_ba.csv", index=False)
    bootstrap_df.to_csv(args.out_dir / "rest_run_paired_bootstrap.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(args.out_dir / "rest_run_reference_manifest.csv", index=False)
    make_figure(summary_df, args.out_dir)
    config = {
        "analysis": "exploratory within-condition run decoding; participant-held-out development validation",
        "training_subjects": sorted(TRAIN), "validation_subjects": sorted(VALIDATION),
        "reserved_subjects_not_used": sorted(RESERVED),
        "pairs_run0_run1": {k: list(v) for k, v in PAIRS.items()},
        "class_label_definition": "0=first run in pair, 1=second run in pair",
        "sampling_frequency_hz": SFREQ, "channels": CHANNELS,
        "task_epochs_seconds_after_onset": [0.5, 3.5],
        "late_rest_window_seconds": WINDOW_SECONDS,
        "rest_reference": "per-participant/per-run mean band power from all inspected late-rest T0 windows",
        "rest_extraction": "8-30 Hz zero-phase FIR filter on continuous EDF; 1.5 s late-rest windows",
        "spectral_estimator": "Welch fs=160, nperseg=160, noverlap=80, nfft=256; trapezoid band integration",
        "band_edges_hz": {"mu": [8, 13], "beta": [13, 30]},
        "features": {"matched_absolute": "10log10(task power): 30 features",
                     "rest_referenced": "10log10(task power / same-run rest reference): 30 features"},
        "classifier": "StandardScaler trained on S001-S035 + LogisticRegression(C=1, lbfgs, max_iter=2000)",
        "statistical_unit": "validation participant (n=7)",
        "paired_bootstrap": {"resamples": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED,
                              "ci": "percentile 2.5-97.5 of paired participant-mean BA differences"},
        "limitations": [
            "Both classes are run identities, NOT execution-versus-imagery classes.",
            "Validation-run rest EEG supplies UNSUPERVISED run-specific test-time calibration.",
            "This control does not isolate fatigue, alertness, or task-specific neural mechanisms.",
            "Task epochs (3 s) and reference rest windows (1.5 s) differ in duration.",
            "Historical CNN run-decoding results are not matched comparisons to this logistic classifier.",
            "Participant bootstrap with seven validation participants is exploratory.",
        ],
    }
    (args.out_dir / "rest_run_configuration.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("\nPaired participant differences (rest-reference - absolute):")
    for row in bootstrap_df.itertuples(index=False):
        print(f"  {row.pair}: {row.mean_paired_difference_pp:+.2f} pp; "
              f"95% CI [{row.ci_low_95_pp:+.2f}, {row.ci_high_95_pp:+.2f}] pp")
    print(f"\nSaved outputs to: {args.out_dir}")
    print("No existing results altered; no S043-S050 used.")


if __name__ == "__main__":
    main()
