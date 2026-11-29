# Model comparison on execution validation (R07): interpretation

All three models were trained on execution R03 and evaluated on the same 300 execution R07 trials from
S001–S020 (`outputs_3s_20`). `src/compare_models.py` checks that the three prediction files list the same
participants and true labels in the same order. No test (R11) or imagery data are used here.

## Overall

| Model | Complexity | Selected epoch | Accuracy | Balanced accuracy | Left recall | Right recall | Predicted left / right |
|---|---|---|---|---|---|---|---|
| Temporal CNN | 66,146 parameters | 5 | 49.67% | 49.67% | 87.33% | 12.00% | 263 / 37 |
| LSTM | 12,610 parameters | 34 | 60.00% | 60.00% | 53.33% | 66.67% | 130 / 170 |
| CSP + LDA | 261 fitted values, closed-form (not directly comparable) | n/a | 53.00% | 53.00% | 71.33% | 34.67% | 205 / 95 |

The LSTM has the highest validation balanced accuracy and the most balanced predictions. The CNN predicts
"left" for 88% of trials and CSP + LDA for 68%, so both are close to a constant prediction.

## Is the LSTM advantage consistent across participants?

Only partly. Participant-level balanced accuracy (15 trials per participant):

| Model | Mean | SD | Participants above 50% | Participants with a single predicted class |
|---|---|---|---|---|
| Temporal CNN | 50.1% | 6.2 | 5 of 20 | 11 of 20 |
| LSTM | 59.2% | 13.0 | 12 of 20 | 7 of 20 |
| CSP + LDA | 51.8% | 5.5 | 5 of 20 | 12 of 20 |

- The LSTM is higher than the CNN in 12 participants, lower in 4 and tied in 4. The mean paired difference is
  +9.1 points (SD 14.5; Wilcoxon signed-rank across participants, p = 0.014).
- The advantage is concentrated in a few participants: S010 (+42.9), S005 (+31.2), S001 (+29.5) and
  S015 (+29.5) account for most of it. Without these four, the mean difference is about +3 points.
- For 7 participants the LSTM predicts the same class for all 15 trials, which gives exactly 50%. So for a
  third of the cohort the LSTM is not discriminating left from right at all.
- The LSTM is also the most variable model across participants (SD 13.0 vs. 6.2 and 5.5).

So the 60% is not a uniform ten-point gain: it reflects good performance in roughly a quarter of the
participants and chance-level performance in most of the rest.

## Seed stability (LSTM, validation only)

| Seed | Selected epoch | Balanced accuracy | Left recall | Right recall | Predicted left / right |
|---|---|---|---|---|---|
| 42 | 34 | 60.00% | 53.33% | 66.67% | 130 / 170 |
| 123 | 33 | 59.00% | 53.33% | 64.67% | 133 / 167 |
| 2026 | 36 | 58.00% | 56.67% | 59.33% | 146 / 154 |

Mean 59.0%, SD 1.0 across three seeds. The validation result is stable to the random seed. Seeds 123 and 2026
were trained and scored on R03/R07 only; they were not evaluated on the test or imagery runs, and no seed was
chosen using test results.

## Validation vs. held-out test performance

Validation accuracy is optimistic for the CNN and LSTM because R07 was used to pick the checkpoint (the epoch
with the lowest validation loss). The held-out runs were not used for any choice. For the seed-42 LSTM the
held-out balanced accuracy is 54.5% on execution R11 and 55.5% on imagery R04/R08/R12, against 60.0% on R07.
The comparison in this folder is therefore a validation comparison, not a final generalization estimate.

## Caveats

- 15 trials per participant: one trial moves a participant's balanced accuracy by 6–7 points, so individual
  values are noisy. Statistics above use the participant as the unit, not the trial.
- The CNN's selected epoch (5) is taken from the team's CNN_20_Run_Heldout run; its `training_history.csv`
  was not in the Drive folder, so this value was not re-derived here.
- CSP + LDA results were regenerated with `src/run_csp_lda_validation.py` on the same data and reproduce the
  reported 53.00%.
