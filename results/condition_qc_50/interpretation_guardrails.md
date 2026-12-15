# Stage 14 QC sensitivity — interpretation limits

- QC flags indicate amplitude-screening thresholds, not confirmed artifact labels.
- The flagged/unflagged sets vary by participant, recording run, and condition.
- Both-class balanced accuracy is undefined within one-class strata; inspect counts.
- QC-stratified performance is descriptive and not a causal artifact-removal experiment.
- Never select model hyperparameters or exclude trials based on validation-QC performance.
- Execution/imagery labels are confounded with run families, regardless of participant holdout.
- Do not read reserved S043-S050 recordings until the full protocol is frozen.
