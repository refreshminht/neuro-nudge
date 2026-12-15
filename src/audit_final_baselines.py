"""
NEURO 240 - Task A: Baseline Experiment Audit

Checks:
1. Participant splits and reserved subjects
2. EEG input dimensions and class counts
3. Dataset metadata consistency
4. Existing ordinary and normalized CNN results
5. Existing experiment configuration

This script does NOT train models or overwrite existing results.

Run:
    python -m src.audit_final_baselines
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)


DATA_DIR = Path("outputs_condition_subject_50")
RESULTS_DIR = Path("results/condition_cnn_subject_50")
OUTPUT_DIR = Path("results/final_presentation/spectral_comparison")

EXPECTED_TRAIN = {f"S{i:03d}" for i in range(1, 36)}
EXPECTED_VAL = {f"S{i:03d}" for i in range(36, 43)}
EXPECTED_TEST = {f"S{i:03d}" for i in range(43, 51)}

EXPECTED_RESULTS = {
    "ordinary": 53.81,
    "power_normalized": 59.05,
}


def load_json(path):
    if not path.exists():
        print(f"[MISSING] {path}")
        return None

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_subjects(values):
    subjects = set()

    for value in values:
        text = str(value).strip()

        if text.upper().startswith("S"):
            subjects.add(f"S{int(text[1:]):03d}")
        else:
            subjects.add(f"S{int(text):03d}")

    return subjects


def check_dataset():
    print("\n" + "=" * 65)
    print("1. DATASET CONFIGURATION")
    print("=" * 65)

    manifest = load_json(DATA_DIR / "manifest.json")

    if manifest is None:
        return None

    print("Protocol:", manifest.get("protocol"))

    for name, key, expected in [
        ("Training", "train_subjects", EXPECTED_TRAIN),
        ("Validation", "validation_subjects", EXPECTED_VAL),
        (
            "Reserved test",
            "RESERVED_test_subjects_not_read",
            EXPECTED_TEST,
        ),
    ]:
        actual = normalize_subjects(manifest.get(key, []))

        print(f"\n{name} participants: {len(actual)}")
        print("IDs:", ", ".join(sorted(actual)))

        if actual == expected:
            print("[PASS] Participant IDs match expected split")
        else:
            print("[CHECK] Participant IDs differ from expected split")
            print("Missing:", sorted(expected - actual))
            print("Unexpected:", sorted(actual - expected))

    return manifest


def check_arrays():
    print("\n" + "=" * 65)
    print("2. EEG ARRAYS")
    print("=" * 65)

    for split in ["train", "val"]:
        path = DATA_DIR / f"{split}.npz"

        if not path.exists():
            print(f"[MISSING] {path}")
            continue

        with np.load(path, allow_pickle=False) as data:
            X = data["X"]
            y = data["y"]

        print(f"\n{split.upper()}")
        print("EEG shape:", X.shape)
        print("Labels:", np.bincount(y.astype(int), minlength=2))
        print("Finite values:", bool(np.isfinite(X).all()))

        expected_shape = (15, 480)

        if X.ndim == 3 and X.shape[1:] == expected_shape:
            print("[PASS] Channel/time dimensions")
        else:
            print("[CHECK] Unexpected EEG dimensions")

        metadata_path = DATA_DIR / f"{split}_metadata.csv"

        if metadata_path.exists():
            metadata = pd.read_csv(metadata_path)

            print("Metadata rows:", len(metadata))
            print("Unique participants:", metadata["subject"].nunique())

            if "run" in metadata.columns:
                print(
                    "Runs:",
                    sorted(metadata["run"].astype(str).unique()),
                )

            if "condition_label" in metadata.columns:
                labels_match = np.array_equal(
                    y.astype(int),
                    metadata["condition_label"].to_numpy(dtype=int),
                )
                print("Labels match metadata:", labels_match)


def check_cnn_results():
    print("\n" + "=" * 65)
    print("3. EXISTING CNN RESULTS")
    print("=" * 65)

    rows = []

    for mode, expected_ba in EXPECTED_RESULTS.items():
        folder = RESULTS_DIR / mode

        metrics_path = folder / "validation_metrics.json"
        predictions_path = (
            folder / "validation_predictions_with_subject.csv"
        )

        metrics = load_json(metrics_path)

        if metrics is None:
            continue

        reported_ba = (
            float(metrics["validation_balanced_accuracy"]) * 100
        )

        print(f"\nModel: {mode}")
        print(f"Reported balanced accuracy: {reported_ba:.2f}%")
        print(f"Reference balanced accuracy: {expected_ba:.2f}%")
        print(f"Difference: {reported_ba - expected_ba:+.4f} pp")

        if abs(reported_ba - expected_ba) < 0.02:
            print("[PASS] Reported accuracy reproduced")
        else:
            print("[CHECK] Accuracy differs from reference")

        result = {
            "model": mode,
            "reported_balanced_accuracy_percent": reported_ba,
            "reference_balanced_accuracy_percent": expected_ba,
            "difference_percentage_points": reported_ba - expected_ba,
        }

        if predictions_path.exists():
            predictions = pd.read_csv(predictions_path)

            required = {
                "subject",
                "condition_label",
                "predicted_condition",
            }

            if required.issubset(predictions.columns):
                y_true = predictions["condition_label"].to_numpy()
                y_pred = predictions["predicted_condition"].to_numpy()

                recalculated_ba = (
                    balanced_accuracy_score(y_true, y_pred) * 100
                )

                cm = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                )

                print(
                    "Recalculated balanced accuracy:",
                    f"{recalculated_ba:.2f}%",
                )
                print("Confusion matrix:")
                print(cm)

                result["recalculated_ba_percent"] = recalculated_ba
                result["n_validation_trials"] = len(predictions)
                result["n_validation_participants"] = (
                    predictions["subject"].nunique()
                )

                if abs(recalculated_ba - reported_ba) < 0.01:
                    print("[PASS] Predictions reproduce saved metrics")
                else:
                    print("[CHECK] Metrics and predictions differ")
        else:
            print("[MISSING] Participant-level prediction file")

        rows.append(result)

    return rows


def save_summary(rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / "baseline_cnn_audit.csv"

    if not rows:
        print("\nNo CNN results available to export.")
        return

    fieldnames = sorted(
        {key for row in rows for key in row.keys()}
    )

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved:", path)


def main():
    print("NEURO 240 - TASK A BASELINE AUDIT")
    print("Read-only verification of existing experiments")

    if not DATA_DIR.exists():
        raise FileNotFoundError(DATA_DIR)

    check_dataset()
    check_arrays()

    rows = check_cnn_results()
    save_summary(rows)

    print("\nAudit complete.")
    print("No models were retrained.")
    print("Existing experiment outputs were not modified.")


if __name__ == "__main__":
    main()