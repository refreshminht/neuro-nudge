# Motor Execution and Imagery: EEG Decoding with CNNs, LSTMs, and Spectral Features

**neuro-nudge | Harvard University — NEURO 240: Biological and Artificial Intelligence | Fall 2026**

**Authors:** Ozgur Ege Aydogan and Minh-Thy Tyler

**Final report:** [Download the research report (PDF)](report/NEURO240_Final_Report.pdf)

## Project overview

Training EEG classifiers on motor execution (ME) may reduce motor imagery (MI) calibration requirements in brain–computer interfaces (BCIs). However, when execution and imagery are recorded in separate runs, classifiers may exploit recording-associated differences rather than exclusively task-related neural activity.

Using the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/), we compare common spatial patterns with linear discriminant analysis (CSP–LDA), TemporalCNN, CompactCNN, long short-term memory (LSTM) networks, and spectral logistic regression.

**Central research question:** To what extent can EEG classifiers distinguish motor execution from motor imagery after amplitude normalization, and how does recording-run variability influence this discrimination?

We address this question through three complementary analyses:

1. **Movement-direction decoding and zero-shot transfer:** Compare left/right decoding within and across participants, and evaluate execution-trained models on unseen imagery recordings from the same participants.
2. **Motor-condition classification:** Compare ordinary and RMS-normalized EEG inputs, historical absolute and relative spectral features, and matched absolute versus rest-referenced mu/beta power.
3. **Recording-run controls:** Evaluate joint participant- and run-held-out generalization, all 15 pairwise run comparisons, matched task/rest decoding, and rest-referenced classification across six same-condition run pairs.

### Dataset and evaluation

| Item | Configuration |
|---|---|
| Dataset | 109 participants available; 64 channels at 160 Hz |
| Selected runs | ME: R03, R07, R11; MI: R04, R08, R12 |
| Primary preprocessing | 8–30 Hz zero-phase FIR bandpass; 0.5–3.5 s after cue onset (480 samples); no conventional epoch baseline correction |
| Channels | Full 64-channel montage or 15 sensorimotor electrodes |
| Left/right decoding and transfer | S001–S020 |
| Motor-condition development | S001–S035 for development; S036–S042 for held-out development validation; S043–S050 reserved and not evaluated |
| Joint participant/run holdout | Train S001–S028; checkpoint selection S029–S035 on R03/R07/R04/R08; evaluate S036–S042 on R11/R12 |
| Metric | Balanced accuracy (BA); binary chance reference: 50% |
| Uncertainty | Participant-level bootstrap, 10,000 resamples; paired comparisons reported in percentage points (pp) |

High-amplitude epochs were flagged but retained in the primary analyses. RMS normalization is an input representation, not an artifact-removal procedure.

## Key findings

All values below are balanced accuracy unless otherwise specified and follow the final report (Sections 4.1–4.6).

| Analysis | Main result |
|---|---|
| Movement-direction decoding | TemporalCNN: 61.4% within participants and 51.7% on held-out participants in the initial comparison. |
| Matched 15-channel comparison | CSP–LDA: 60.9%; TemporalCNN: 54.7%; LSTM: 52.5%. |
| Zero-shot execution-to-imagery transfer | Execution-trained LSTM: 54.5% on held-out execution (R11) and 55.5% on unseen imagery (R04/R08/R12), from the same 20 participants. |
| Motor-condition classification (seed 42) | Ordinary CompactCNN: 53.81%; RMS-normalized CompactCNN: 59.05%; historical absolute mu/beta baseline: 55.87%; relative mu/beta: 52.06%; relative spectral shape: 48.25%. |
| Three-seed robustness | Ordinary CompactCNN: 54.76%; RMS-normalized CompactCNN: 58.73% (seeds 42, 123, 2026). |
| Joint participant- and run-held-out evaluation | RMS-normalized CNN: 50.5%; ordinary CNN: 51.4%; absolute spectral classifier: 54.8%. |
| Same-condition run classification | RMS-normalized CNN: 57.1% for R03 vs. R07 and 57.0% for R04 vs. R08 (three-seed means). |
| Matched task/rest control | Execution-associated vs. imagery-associated run labels: 57.0% during task and 57.6% during rest. |
| Matched rest-referenced spectral classification | Absolute mu/beta: 58.41%; rest-referenced mu/beta: 65.08%; difference +6.67 pp (paired 95% CI: −1.75 to 14.13 pp). |
| Rest-referenced run controls | Run-classification BA decreased in five of six same-condition pairs, but increased in one; recording invariance was not established. |
| Exploratory spectral topography | No electrode reached FDR-corrected significance in either mu or beta band. |

### Interpretation and limitations

RMS normalization and rest referencing increased observed motor-condition classification performance, but paired 95% confidence intervals for both improvements included zero. The historical absolute-power baseline (55.87%) and matched absolute-power comparator (58.41%) use different Welch configurations and must not be treated as interchangeable. Rest referencing uses resting EEG from the recording being evaluated, constituting unsupervised recording-specific test-time calibration.

The recording-run and rest-only controls demonstrate that recording-associated information remains available, but do not quantify how much the primary classifier relies on it. The joint participant/run holdout also changes training-data allocation, so the performance decrease cannot be attributed exclusively to run exclusion. Comprehensive ICA-based artifact removal was not performed, and rest EEG may contain residual or anticipatory motor-related activity.

**Conclusion:** Higher observed decoding accuracy does not establish recording invariance or task-specific neural discrimination. Motor-condition results are exploratory development-validation results, not independent final-test results on S043–S050.

This repository provides code, saved results, experimental configurations, figures, and instructions for inspecting and reproducing the analyses.

---

## 1. Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/refreshminht/neuro-nudge.git
cd neuro-nudge
python -m venv .venv
```

Activate the environment on Linux/macOS or Git Bash:

```bash
source .venv/bin/activate  # Linux/macOS
# On Windows Git Bash: source .venv/Scripts/activate
```

On Windows Command Prompt instead:

```cmd
.venv\Scripts\activate
```

Install dependencies in the activated environment:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-preprocessing.txt
```

Download the dataset (https://physionet.org/content/eegmmidb/1.0.0/) and unzip it into
`data/files/` (so you have `data/files/S001/S001R03.edf`, ...). You can also pass
`--download` to `src.preprocess` and MNE will fetch the subjects for you.

Run commands from the repository root. The pipeline examples use Bash syntax (including `$(seq ...)`); on Windows, use Git Bash or WSL for these examples. Most analysis scripts are invoked as modules (`python -m src.<name>` or `python -m model.<name>`); standalone scripts are noted separately.

## 2. Repository layout

| Folder | Contents |
|---|---|
| `src/` | Preprocessing, dataset splits, CSP + LDA, LSTM, spectral analyses, statistics, controls, and report-figure scripts |
| `model/` | CNN architecture, data loading, training, evaluation, multi-seed and sensitivity analyses |
| `preprocessing/` | Early EEG inspection and trial-quality assessment (Q3 + 3·IQR amplitude rule) |
| `tests/` | Preprocessing and analysis-audit tests |
| `results/` | Saved metrics, predictions, statistical summaries, plots, and selected trained checkpoints |
| `figures/` | Additional publication-style figures and generation scripts |
| `figures/final_presentation/` | Presentation and report visualizations |
| `figures/report/` | Print-size report figures |
| `outputs_3s_20/`, `outputs_3s_50/` | Preprocessing and split metadata for the 20- and 50-participant configurations |
| `outputs_condition_20/`, `outputs_condition_subject_50/`, `outputs_condition_runpair_50/` | Condition-classification and excluded-run configurations and split metadata |
| `outputs_rest_runs_50/` | Rest-period configuration and epoch manifest |
| `report/` | Earlier Typst report draft and bibliography |

Raw EEG recordings (`.edf`) and large generated EEG arrays (`.npz`) are excluded. Experimental metadata, saved predictions, evaluation metrics, figures, and selected trained model checkpoints (`.pt`, `.joblib`) are included. Regenerate the required EEG arrays using the pipeline below before running training or evaluation. Some scripts overwrite generated outputs when rerun.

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
| `src/train_lstm.py` | LSTM (32 units); primary movement-direction seed 42; additional seed runs available | `python -m src.train_lstm --data-dir outputs_3s_20 --out-dir results/lstm_20` (add `--seed 123 --out-dir results/lstm_20_seed123` for other seeds) |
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

Split: train S001–S035, validate S036–S042. S043–S050 are reserved from model development and evaluation. Preprocessing the 50-participant configuration may still generate their arrays.

| Script | Report result | Command |
|---|---|---|
| `src/build_condition_subject_holdout.py` | Builds the participant-held-out execution/imagery dataset | `python -m src.build_condition_subject_holdout --source-dir outputs_3s_50 --output-dir outputs_condition_subject_50` |
| `model/train_condition_subject_holdout.py` | Ordinary and RMS-normalized compact CNNs | `python -m model.train_condition_subject_holdout --data-dir outputs_condition_subject_50 --results-dir results/condition_cnn_subject_50` |
| `src/build_condition_splits.py` | Builds the earlier run-split condition dataset | `python -m src.build_condition_splits --source-dir outputs_3s_20 --output-dir outputs_condition_20` |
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

### Step 5: Robustness and excluded-run evaluation

Run after the participant-held-out condition models and datasets are available.

| Script | Purpose | Command |
|---|---|---|
| `model/run_cnn_multiseed.py` | Evaluate seeds 42, 123, and 2026 using the existing seed-42 results | `python -m model.run_cnn_multiseed` |
| `src/build_run_pair_control.py` | Construct excluded-run datasets | `python -m src.build_run_pair_control` |
| `model/run_run_pair_control.py` | Evaluate models on excluded runs R11/R12 | `python -m model.run_run_pair_control` |
| `model/run_cnn_input_sensitivity.py` | Assess trained CNN input sensitivity | `python -m model.run_cnn_input_sensitivity` |

### Step 6: Rest-referenced spectral classification and supplementary analyses

The rest-referenced analyses are part of the main report (Sections 3.3, 3.5 and 4.6; Figure 11 and Table 4). The remaining scripts support spectral, quality-control and preprocessing analyses. Inspect script options and input paths before rerunning.

| Script | Purpose |
|---|---|
| `src/analyze_execution_imagery.py` | Execution/imagery band power and lateralization |
| `src/analyze_qc_sensitivity.py` | Signal-quality sensitivity |
| `src/run_condition_spectral_baseline.py` | Spectral classification baselines |
| `src/run_matched_spectral_baselines.py` | Matched spectral comparisons |
| `src/inspect_rest_annotations.py` | Inspect rest annotations |
| `src/run_rest_referenced_spectral.py` | Rest-referenced spectral classification |
| `src/run_rest_referenced_run_control.py` | Rest-referenced run controls |
| `src/run_all_rest_referenced_run_pairs.py` | Rest-referenced comparisons across run pairs |
| `src/audit_rest_referenced_results.py`, `src/audit_final_baselines.py` | Audit spectral results and baseline comparisons |
| `src/summarize_condition_baselines.py` | Summarize condition-classification baselines |
| `src/plot_preprocessing_combined.py`, `src/plot_preprocessing_report.py` | Preprocessing visualizations |

#### Reproduce the rest-referenced spectral comparisons

After generating the participant-held-out condition dataset and obtaining the raw EDF recordings, use the committed rest-annotation manifest (check its EDF paths against your local dataset location). The matched task/rest Welch configuration uses 160-sample segments, 80-sample overlap and a 256-point FFT; the resting reference uses 1.5-s late-rest windows ending 0.2 s before the rest interval ends.

```bash
python -m src.run_rest_referenced_spectral
python -m src.run_all_rest_referenced_run_pairs
python -m src.audit_rest_referenced_results
```

Saved outputs are in [`results/final_presentation/rest_referenced_spectral/`](results/final_presentation/rest_referenced_spectral/) and [`results/final_presentation/rest_run_control/all_pairs/`](results/final_presentation/rest_run_control/all_pairs/). The former includes matched predictions, participant-level balanced accuracies and bootstrap audit results; the latter includes the six same-condition run comparisons.

### Step 7: Figures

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
| `src/plot_report_figures.py` | Print-size versions of Figures 3, 4, 5, 8, 9, 10 (`figures/report/`) |
| `src/plot_seed_robustness.py` | `fig_seed_robustness` (CNN seeds and per-participant accuracy, execution vs. imagery) |
| `src/plot_excluded_run.py` | `fig_excluded_run` (development validation vs. excluded runs R11/R12) |
| `src/plot_left_right_splits.py` | `fig_left_right_splits`, `fig_left_right_split_bar` |
| `src/figures.py`, `src/report_figures.py` | Preprocessing example trials and audit figures |
| `model/plot_cnn.py`, `model/plot_cnn_subject_holdout.py` | CNN training curves and the five-subject pilot |

Run these report-figure scripts as `python -m src.<name>` (or `python -m model.<name>`) after their required results are available.

#### Additional publication-style figures

The following scripts in `figures/` generate additional PDF and PNG visualizations. Their numbering is independent of the report-figure numbering above.

| Script | Visualization |
|---|---|
| `figures/create_figure1.py`, `figures/create_figure1_journal.py` | Experimental design |
| `figures/create_figure2_journal.py` | Motor decoding and transfer |
| `figures/create_figure3_journal.py` | Condition classification |
| `figures/create_figure4_journal.py` | Robustness and generalization |
| `figures/create_figure5_journal.py` | Spectral topography and regional contrast |
| `figures/create_stage16_figure.py` | CNN input sensitivity |
| `figures/figure4_nature_style.py` | Alternative run-pair visualization |

The rendered figures are included in [`figures/`](figures/). The final report also includes exploratory spectral topography (Figure 6), three-seed and participant-level results (Figure 7), and matched rest-referenced spectral comparisons (Figure 11). Figure numbering in older presentation outputs and scripts may differ from the final PDF.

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
| `results/condition_cnn_20/` | Earlier run-split condition classification |
| `results/condition_cnn_subject_50/` | Ordinary and RMS-normalized CNN metrics and predictions |
| `results/condition_cnn_multiseed_50/` | Multi-seed robustness |
| `results/condition_spectral_baseline_20/`, `results/condition_spectral_subject_50/` | Spectral classification baselines |
| `results/condition_runpair_50/` | Excluded-run generalization |
| `results/condition_qc_50/` | Signal-quality sensitivity |
| `results/cnn_sensitivity_50/` | CNN input sensitivity |
| `results/execution_imagery_20/`, `results/c3_c4_20/` | Spectral and physiological analyses |
| `results/preprocessing_audit/`, `results/preprocessing_report/`, `results/report_figures/` | Preprocessing audits and visualizations |
| `results/final_presentation/` | Consolidated analyses, including rest-referenced spectral results and statistics |

## 8. Report and additional documentation

The final research report is titled **Motor Execution and Imagery: EEG Decoding with CNNs, LSTMs, and Spectral Features** (Harvard NEURO 240 / PHYS 240, Fall 2026). Sections 3–4 describe the methods and experimental results summarized above.

- [Final research report (PDF)](report/NEURO240_Final_Report.pdf).
- [Earlier Typst report draft](report/main.typ).
- [Bibliography](report/references.bib).
- [Detailed preprocessing documentation](README-PREPROCESSING.md).
- [Supplementary preprocessing and validation documentation](README-ADDON.md).
- [Original dataset and documentation (PhysioNet)](https://physionet.org/content/eegmmidb/1.0.0/).

### AI assistance

ChatGPT and Claude Code were used for technical learning, selected implementation and debugging tasks (including parts of the LSTM pipeline), methodological review, and manuscript preparation. The authors checked AI-assisted outputs against source code, experimental configurations, saved results, and relevant literature, and retained responsibility for the experimental decisions and scientific interpretations. See Section 7 of the final report for the full AI reflection.
