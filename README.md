# neuro-nudge: Decoding Motor Execution and Imagery from EEG

NEURO 240 (Biological and Artificial Intelligence), Harvard, Fall 2026.
Ozgur Ege Aydogan and Minh-Thy Tyler.

We use the PhysioNet EEG Motor Movement/Imagery dataset to ask two questions:

1. **Left vs. right hand.** How well do CSP + LDA, a temporal CNN and an LSTM decode
   left- vs. right-hand trials, both within participants and on participants the model
   has never seen?
2. **Execution vs. imagery.** Can a model tell real movement from imagined movement on
   held-out participants, and is it reading the task itself or just which recording run
   the trial came from? (We test this with run-decoding and rest-period controls.)

This README maps every script to the part of the report it produces.

---

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt               # analysis + models
python -m pip install -r requirements-preprocessing.txt # preprocessing + tests
```

Download the dataset (https://physionet.org/content/eegmmidb/1.0.0/) and unzip it into
`data/files/` (so you have `data/files/S001/S001R03.edf`, ...). You can also pass
`--download` to `src.preprocess` and MNE will fetch the subjects for you.

Run every command from the repository root. Scripts are run as modules
(`python -m src.<name>`), not as plain files.

## 2. Repository layout

| Folder | What is in it |
|---|---|
| `src/` | Preprocessing, splits, CSP + LDA, LSTM, statistics, controls and all report figures |
| `model/` | Temporal CNN code: architecture, data loader, training and evaluation |
| `preprocessing/` | First-pass data inspection and the trial quality check (Q3 + 3·IQR rule) |
| `tests/` | Unit tests for the preprocessing pipeline and the analysis audit |
| `results/` | Saved metrics, predictions and summary CSVs, one folder per experiment |
| `figures/final_presentation/` | Final figures (PNG + PDF) used in the report and slides |
| `outputs_rest_runs_50/` | Rest-period epochs and manifest for the rest control |
| `report/` | Final report source (Typst) |

Generated arrays (`outputs*/`, `*.npz`, `*.edf`) and model weights (`*.pt`, `*.joblib`)
are not committed. Re-create them with the commands below.

## 3. Pipeline, step by step

### Step 1: Preprocess and split

| Script | What it does | Command |
|---|---|---|
| `src/preprocess.py` | Bandpass 8–30 Hz, epoch each trial, save one `.npz` per subject | `python -m src.preprocess --subjects $(seq 1 20) --data-dir data/files --output-dir outputs_3s_20 --start 0.5 --end 3.5` |
| `src/split_data.py` | Leakage-safe run split; normalization fit on training data only | `python -m src.split_data --subjects $(seq 1 20) --output-dir outputs_3s_20` |
| `src/audit_preprocessing.py` | Checks shapes, labels and windows across preprocessing versions | `python -m src.audit_preprocessing --output-dir outputs_3s --compare-dir outputs` |
| `preprocessing/check_quality.py` | Flags noisy trials with the Q3 + 3·IQR amplitude rule (Methods: preprocessing) | `python preprocessing/check_quality.py` |
| `preprocessing/inspect_eeg.py`, `preprocess_eeg.py`, `split_data.py` | Early exploration versions; kept for the record | — |

For the 50-subject execution-vs-imagery task, run the same two commands with
`$(seq 1 50)` and `--output-dir outputs_3s_50`.

### Step 2: Left vs. right hand (Report: Methods and Results, left/right sections)

| Script | Report result | Command |
|---|---|---|
| `src/run_csp_lda_validation.py` | CSP + LDA baseline | `python -m src.run_csp_lda_validation --data-dir outputs_3s_20` |
| `model/train_cnn_expanded.py` | Temporal CNN on 20 subjects (`results/cnn_20`) | `python -m model.train_cnn_expanded` |
| `model/evaluate_cnn.py` | Evaluate a trained CNN | `python -m model.evaluate_cnn` |
| `src/train_lstm.py` | LSTM (32 units); seeds 42, 123, 2026 | `python -m src.train_lstm --data-dir outputs_3s_20 --out-dir results/lstm_20` (add `--seed 123 --out-dir results/lstm_20_seed123` for other seeds) |
| `src/evaluate_lstm.py` | LSTM test metrics | `python -m src.evaluate_lstm --data-dir outputs_3s_20 --out-dir results/lstm_20` |
| `src/export_lstm_validation.py` | LSTM validation predictions | `python -m src.export_lstm_validation --data-dir outputs_3s_20 --out-dir results/lstm_20` |
| `src/compare_models.py` | CSP + LDA vs. CNN vs. LSTM table (`results/model_comparison_20`) | `python -m src.compare_models` |
| `src/confidence_intervals.py` | Participant bootstrap intervals for that table | `python -m src.confidence_intervals` |
| `src/within_subject_left_right.py` | Within-participant accuracy | `python -m src.within_subject_left_right --data-dir outputs_3s_20` |
| `src/within_subject_csp_configs.py` | CSP settings for the within-participant split | `python -m src.within_subject_csp_configs --data-dir outputs_3s_20` |
| `src/cross_subject_left_right.py` | New-participant accuracy (within vs. across figure) | `python -m src.cross_subject_left_right --data-dir outputs_3s_20` |
| `src/matched_left_right.py` | Matched comparison: all three models on the same 15 or 64 channels and the same splits | `python -m src.matched_left_right --data-dir outputs_3s_20` |
| `src/analyze_c3_c4.py` | C3/C4 signal check (Appendix) | `python -m src.analyze_c3_c4 --data-dir outputs_3s_20` |
| `src/analyze_channel_frequency.py` | Channel and frequency sensitivity (Appendix) | `python -m src.analyze_channel_frequency --data-dir outputs_3s_20` |

### Step 3: Execution vs. imagery (Report: Methods and Results, execution-vs-imagery sections)

Split: train S001–S035, validate S036–S042. S043–S050 are reserved and never read.

| Script | Report result | Command |
|---|---|---|
| `src/build_condition_subject_holdout.py` | Builds the participant-held-out execution/imagery dataset | `python -m src.build_condition_subject_holdout --source-dir outputs_3s_50 --output-dir outputs_condition_subject_50` |
| `model/train_condition_subject_holdout.py` | Ordinary and RMS-normalized compact CNNs | `python -m model.train_condition_subject_holdout --data-dir outputs_condition_subject_50 --results-dir results/condition_cnn_subject_50` |
| `model/train_condition_cnn.py` | Earlier execution/imagery CNN (run-split version) | `python -m model.train_condition_cnn --data-dir outputs_condition_20` |
| `src/spectral_baseline_predictions.py` | Mu/beta spectral baseline (logistic regression) | `python -m src.spectral_baseline_predictions` |
| `src/paired_model_comparison.py` | Paired bootstrap differences between models (Fig. M3) | `python -m src.paired_model_comparison` |

### Step 4: Controls (Report: run-decoding and rest-period controls)

| Script | Report result | Command |
|---|---|---|
| `src/run_decoding_control.py` | Can the model tell recording runs apart? | `python -m src.run_decoding_control --data-dir outputs_condition_subject_50` |
| `src/summarize_run_decoding.py` | Summary table and figure for that control | `python -m src.summarize_run_decoding` |
| `src/build_rest_run_dataset.py` | Rest-period epochs from each run (`outputs_rest_runs_50/`) | `python -m src.build_rest_run_dataset --data-dir data/files --output-dir outputs_rest_runs_50` |
| `src/run_rest_run_control.py` | Decode run type from rest alone | `python -m src.run_rest_run_control` |
| `src/summarize_rest_run_control.py` | Rest vs. task comparison (Figs. M1, M2) | `python -m src.summarize_rest_run_control` |

### Step 5: Figures

| Script | Figure (in `figures/final_presentation/`) |
|---|---|
| `src/summarize_rest_run_control.py` | `fig_M1_rest_run_decoding`, `fig_M2_task_rest_run_differences` |
| `src/paired_model_comparison.py` | `fig_M3_paired_model_differences` |
| `src/plot_left_right_protocols.py` | `fig_M5_left_right_protocols` |
| `src/plot_matched_left_right.py` | `fig_M6_left_right_matched` |
| `src/plot_model_accuracy.py` | `fig_model_accuracy` |
| `src/plot_run_design.py` | `fig_run_design` |
| `src/plot_transfer_protocol.py` | `fig_transfer_protocol` |
| `src/plot_transfer_results.py` | `fig04_transfer_results` (report Figure 4: R07 validation and zero-shot imagery) |
| `src/plot_fig03_left_right.py` | `fig03_left_right_results` (report Figure 3: left/right protocols and matched comparison) |
| `src/plot_fig05_fig08.py` | `fig05_representations`, `fig08_uncertainty_excluded_runs` (report Figures 5 and 8) |
| `src/plot_report_figures.py` | Final report Figures 3, 4, 5, 8, 9, 10 drawn at print size (`figures/report/`) |
| `src/plot_seed_robustness.py` | `fig_seed_robustness` (CNN seeds and per-participant accuracy, execution vs. imagery) |
| `src/plot_excluded_run.py` | `fig_excluded_run` (development validation vs. excluded runs R11/R12) |
| `src/plot_left_right_splits.py` | `fig_left_right_splits`, `fig_left_right_split_bar` |
| `src/figures.py`, `src/report_figures.py` | Preprocessing example trials and audit figures |
| `model/plot_cnn.py`, `model/plot_cnn_subject_holdout.py` | CNN training curves and the five-subject pilot |

Run any of them as `python -m src.<name>` (or `python -m model.<name>`).

## 4. Supporting code (imported, not run directly)

| File | Role |
|---|---|
| `model/temporal_cnn.py` | Temporal CNN architecture (~66k parameters) |
| `model/data_loader.py` | Loads the `.npz` splits for PyTorch |
| `src/lstm_model.py` | LSTM architecture (~12.6k parameters) |
| `src/build_subject_holdout.py` | Participant-held-out left/right split for the CNN |
| `model/train_cnn.py`, `model/train_cnn_subject_holdout.py` | Five-subject pilot and subject-holdout CNN training |
| `model/verify_dataset.py`, `model/diagnostics/` | Sanity checks: dataset shapes, tiny-overfit test, validation check |

## 5. Demo

`python -m src.demo` walks through the pipeline in three steps (raw vs. filtered EEG, CSP + LDA left/right decoding with zero-shot imagery transfer, and the rest-period control). Each step waits for Enter, so it can be narrated while screen recording.

## 6. Tests

```bash
python -m pytest -q
```

## 7. Results folders

| Folder | Made by |
|---|---|
| `results/csp_lda_20/` | `src.run_csp_lda_validation` |
| `results/cnn_20/` | `model.train_cnn_expanded` |
| `results/lstm_20*/` | `src.train_lstm`, `src.evaluate_lstm`, `src.export_lstm_validation` |
| `results/model_comparison_20/` | `src.compare_models`, `src.confidence_intervals` |
| `results/within_subject_left_right_20/` | `src.within_subject_left_right`, `src.within_subject_csp_configs` |
| `results/cross_subject_left_right_20/` | `src.cross_subject_left_right` |
| `results/channel_frequency_20/` | `src.analyze_channel_frequency` |
| `results/run_decoding_control_50/` | `src.run_decoding_control`, `src.summarize_run_decoding` |
| `results/final_presentation/left_right_matched/` | `src.matched_left_right` |
| `results/final_presentation/rest_run_control/` | `src.run_rest_run_control`, `src.summarize_rest_run_control` |
| `results/final_presentation/statistics/` | `src.spectral_baseline_predictions`, `src.paired_model_comparison` |

More detail on preprocessing is in `README-PREPROCESSING.md` and `README-ADDON.md`.
