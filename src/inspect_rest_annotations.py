"""NEURO 240 — Inspect late-rest intervals in PhysioNet EEG EDF recordings.

This is a read-only inspection utility; it does not train models or modify EEG.
The output manifest is written separately under results/final_presentation/.

Run from the neuro-nudge repository root (with its Python environment active):
    python -m src.inspect_rest_annotations --edf-root data

Use --edf-root PATH to point to the directory that actually contains EDF files.

IMPORTANT: PhysioNet's T0 is a rest annotation. Some EDF exports encode
annotations as onsets with zero duration; in that case, the interval until the
next annotation is treated as the candidate rest interval. Inspect a few
recordings manually before extracting data for classifier training.
"""

import argparse
import csv
import re
from pathlib import Path

import mne
import numpy as np

RUNS = {3, 4, 7, 8, 11, 12}
TRAIN_AND_VALIDATION_SUBJECTS = set(range(1, 43))


def recording_id(path: Path):
    match = re.search(r"S(\d{3})R(\d{2})", path.stem.upper())
    if not match:
        return None
    subject_number, run = map(int, match.groups())
    if subject_number not in TRAIN_AND_VALIDATION_SUBJECTS or run not in RUNS:
        return None
    return f"S{subject_number:03d}", run


def find_recordings(root: Path):
    if not root.is_dir():
        raise FileNotFoundError(f"EDF directory not found: {root.resolve()}")
    files = (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".edf")
    return sorted((p for p in files if recording_id(p)), key=str)


def inspect_recording(path: Path, late_fraction: float, end_margin_s: float):
    subject, run = recording_id(path)
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    try:
        annotations = raw.annotations
        rows = []
        # Use the next annotation as an upper bound. EDF T0 often has duration 0.
        recording_end_s = raw.n_times / raw.info["sfreq"]
        onsets = np.asarray(annotations.onset, dtype=float)
        descriptions = [str(d).strip().upper() for d in annotations.description]
        durations = np.asarray(annotations.duration, dtype=float)

        for i, description in enumerate(descriptions):
            if description != "T0":
                continue
            onset = float(onsets[i])
            next_onset = float(onsets[i + 1]) if i + 1 < len(onsets) else recording_end_s
            annotated_end = onset + float(durations[i])
            # With zero-duration event annotations, T0 lasts until next event.
            # With nonzero duration, do not exceed either the explicit end or next event.
            nominal_end = min(next_onset, annotated_end) if durations[i] > 0 else next_onset
            nominal_end = min(nominal_end, recording_end_s)
            duration = max(0.0, nominal_end - onset)
            late_start = onset + (1.0 - late_fraction) * duration
            late_end = max(late_start, nominal_end - end_margin_s)
            available = max(0.0, late_end - late_start)
            rows.append({
                "subject": subject,
                "run": f"R{run:02d}",
                "annotation_index": i,
                "rest_onset_s": onset,
                "rest_end_s": nominal_end,
                "rest_duration_s": duration,
                "rest_duration_source": "annotation_duration" if durations[i] > 0 else "next_annotation",
                "late_start_s": late_start,
                "late_end_s": late_end,
                "late_duration_s": available,
                "supports_1s": available >= 1.0,
                "supports_2s": available >= 2.0,
                "supports_3s": available >= 3.0,
                "edf_file": str(path.resolve()),
            })
        return rows
    finally:
        raw.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edf-root", type=Path, default=Path("data"),
                        help="Directory containing source EDF files (recursive search)")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("results/final_presentation/rest_referenced_spectral"))
    parser.add_argument("--late-fraction", type=float, default=0.5,
                        help="Fraction of each candidate rest interval to use at its end (default: 0.5)")
    parser.add_argument("--end-margin-s", type=float, default=0.2,
                        help="Exclude this many seconds before the next annotation (default: 0.2)")
    args = parser.parse_args()
    if not 0 < args.late_fraction <= 1:
        parser.error("--late-fraction must be in (0, 1]")
    if args.end_margin_s < 0:
        parser.error("--end-margin-s must be nonnegative")

    files = find_recordings(args.edf_root)
    print(f"Relevant EDF recordings found: {len(files)}")
    if not files:
        print("No matching EDF recordings found. Set --edf-root to their actual parent directory.")
        return

    rows = []
    for index, path in enumerate(files, 1):
        print(f"[{index}/{len(files)}] {path.name}")
        try:
            rows.extend(inspect_recording(path, args.late_fraction, args.end_margin_s))
        except Exception as exc:
            print(f"  WARNING: Could not inspect {path}: {exc}")

    if not rows:
        print("No T0 rest annotations found. Check your EDF annotations before proceeding.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "rest_annotation_manifest.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    durations = np.array([row["late_duration_s"] for row in rows], dtype=float)
    print("\nREST ANNOTATION SUMMARY")
    print(f"Intervals: {len(rows)}")
    print(f"Late-rest duration: min={durations.min():.2f}s, "
          f"mean={durations.mean():.2f}s, max={durations.max():.2f}s")
    for window in (1, 2, 3):
        count = int(np.sum(durations >= window))
        print(f"At least {window}s available: {count}/{len(rows)} ({100*count/len(rows):.1f}%)")
    print(f"Saved: {output}")
    print("Inspection only: no EEG features or classifier results were generated.")


if __name__ == "__main__":
    main()
