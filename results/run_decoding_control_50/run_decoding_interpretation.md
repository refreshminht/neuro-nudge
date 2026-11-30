# Run-decoding control for the execution-vs-imagery CNN

## Question

Imagery runs always follow execution runs (R03 → R04, R07 → R08, R11 → R12). A model could therefore separate
"execution" from "imagery" by recognising the recording run instead of the condition. Following Artem's
suggestion, we trained the same pipeline to tell apart two runs of the same condition. If that is at chance,
the condition result is not a run artifact; if it is close to the condition result, the condition result cannot
be interpreted.

## Method

Identical to `model/train_condition_subject_holdout.py`: CompactCNN, ordinary and RMS-normalized inputs,
15 central channels, 8–30 Hz, 0.5–3.5 s epochs, train S001–S035, validate S036–S042, seeds 42, 123 and 2026,
checkpoint with the lowest validation loss. Only the labels change: for every pair of the six runs, the model
predicts which run a trial came from (1,050 training and 210 validation trials per pair).

- Same condition, different run (6 pairs): R03–R07, R03–R11, R07–R11 (execution); R04–R08, R04–R12, R08–R12 (imagery).
- Different condition (9 pairs): every execution run against every imagery run.
- The full six-run condition task was re-run as a check and reproduces the reported values exactly
  (ordinary 53.81%, RMS-normalized 59.05% for seed 42; three-seed means 54.76% and 58.73%).

Balanced accuracy is computed per validation participant and seed and then averaged. The 95% confidence
intervals resample the seven validation participants (10,000 bootstrap samples). S043–S050 were not loaded.

## Results

| Comparison | Ordinary CNN | RMS-normalized CNN |
|---|---|---|
| Execution vs. imagery, all six runs | 54.8% (51.4–58.5) | 58.7% (53.6–64.1) |
| R03 vs. R07, both execution | 54.8% (48.6–61.4) | 57.1% (53.7–60.0) |
| R04 vs. R08, both imagery | 51.9% (48.6–57.1) | 57.0% (50.5–66.5) |
| Same condition, different run (mean of 6 pairs) | 53.8% (51.2–56.8) | 54.3% (51.6–57.3) |
| Different condition (mean of 9 pairs) | 55.4% (52.5–59.0) | 56.3% (54.6–58.1) |
| Different minus same | +1.6 points (0.7 to 2.7) | +2.0 points (−0.4 to 4.5) |

## Interpretation

**Run identity is decodable.** With the RMS-normalized CNN, the two controls Artem named reach 57.1% and
57.0%, almost the same as the 58.7% obtained for execution versus imagery. By the criterion in his email, the
59% execution-versus-imagery result cannot be attributed to the condition.

**Condition adds little beyond run.** Comparing like with like (one run per class, same amount of data),
different-condition pairs are only 1.6 to 2.0 points easier to separate than same-condition pairs. For the
RMS-normalized CNN the confidence interval of that difference includes zero. For the ordinary CNN it excludes
zero, but the effect is under 3 points and rests on seven validation participants.

**Early runs differ most.** Pairs that include the first run of a condition are the most separable (R03 vs. R07
57.1%, R03 vs. R11 54.9%, R04 vs. R08 57.0%), while two later runs are at chance (R07 vs. R11 51.0%). This is
what a session-time effect such as settling, drying electrodes or fatigue would produce. It agrees with the
spectral analysis on S001–S020, where central mu power rose about 0.7 dB between two runs of the same
condition, twice the imagery-minus-execution difference.

**Adjacent runs are not special.** The directly adjacent execution–imagery pairs give 60.5% (R03 vs. R04),
55.2% (R07 vs. R08) and 56.0% (R11 vs. R12) with the RMS-normalized CNN, a range that overlaps the
same-condition controls.

## Limitations

- Seven validation participants, so every interval is wide, and some pairs differ by seed as much as by task.
- Each run pair uses a third of the training data of the six-run task, so pair results should be compared
  with each other, not directly with the 58.7%.
- Validation data were used to select the checkpoint for every task, which inflates all numbers equally.
- Run and time in session cannot be separated in this dataset, because the run order is fixed.

## Conclusion

The execution-versus-imagery accuracy of about 59% is not clearly above what the same model achieves when
asked to tell apart two runs of the same condition. Most of it can be explained by recording-run differences.
Any condition-specific signal is at most a few points and is not statistically distinguishable from zero for
the RMS-normalized CNN. This also explains why accuracy fell to about 50% on the excluded run pair.

## Files

- `all_predictions.csv`: every validation prediction (task, mode, seed, participant, run).
- `run_pair_results.csv`: one row per task and model, with seed range and participant-bootstrap CI.
- `same_vs_different_summary.csv`: same-condition vs. different-condition means and their difference.
- `run_decoding_control.png`: all 15 run pairs plus the six-run task for both CNNs.
- Code: `src/run_decoding_control.py`, `src/summarize_run_decoding.py`.
