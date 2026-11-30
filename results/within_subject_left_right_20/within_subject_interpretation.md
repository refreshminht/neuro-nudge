# Within-participant left vs. right fist: CSP + LDA vs. CNN (and LSTM)

## Question

Artem's first point: does the left/right pipeline work when a model is trained and tested inside one
participant, and does a neural network add anything over CSP + LDA? He expected CSP + LDA to reach roughly
65–80% within a participant.

## Method

S001–S020, execution runs only, original unstandardized 64-channel epochs (8–30 Hz, 0.5–3.5 s). For each
participant, leave-one-run-out cross-validation: train on two runs (30 trials), test on the third (15 trials),
for R03, R07 and R11 in turn, giving 45 test trials per participant.

- CSP + LDA: same settings as `src/run_csp_lda_validation.py` (4 components, regularization 0.1, shrinkage LDA).
- Temporal CNN (`model/temporal_cnn.py`) and LSTM (`src/lstm_model.py`): Adam, learning rate 0.001, batch 16,
  seed 42, fixed 30 epochs. No early stopping, so the test run is never used to choose a model.
- Channels are z-scored with training-fold statistics only.

Confidence intervals resample the 20 participants (10,000 bootstrap samples).

## Results (three runs: R03, R07, R11)

| Model | Mean balanced accuracy (95% CI) | SD | Participants above 50% | Participants at 65% or more |
|---|---|---|---|---|
| CSP + LDA | 55.6% (51.6–59.9) | 9.6 | 13 of 20 | 2 of 20 |
| Temporal CNN | 61.4% (57.4–65.6) | 9.7 | 18 of 20 | 7 of 20 |
| LSTM | 51.8% (49.3–54.8) | 6.5 | 11 of 20 | 1 of 20 |

Paired differences across participants: CNN minus CSP + LDA +5.8 points (95% CI 1.6 to 10.2); CNN minus LSTM
+9.6 points (5.3 to 13.9); CSP + LDA minus LSTM +3.8 points (−1.9 to 9.2).

For comparison, the same models trained across all 20 participants and validated on R07 gave 53.0%
(CSP + LDA), 49.7% (CNN) and 60.0% (LSTM).

## Interpretation

- **The pipeline carries left/right information.** Within a participant the CNN is above chance in 18 of 20
  people and its interval (57.4–65.6%) clearly excludes 50%.
- **The CNN adds something over CSP + LDA within participants.** It is 5.8 points higher on average and the
  interval of the difference excludes zero.
- **CSP + LDA is below the expected 65–80%.** It reaches 55.6%, with only 2 participants at 65% or more
  (S012 77.4%, S019 75.9%). Likely reasons: only 30 training trials per fold, 64-channel spatial filters
  estimated from very little data, and a single broad 8–30 Hz band. Restricting CSP to sensorimotor channels
  or using more runs per participant would be the standard next steps; they were not tried here to avoid
  tuning on the evaluation data.
- **The model ranking reverses between the two settings.** The CNN is the weakest model when trained across
  participants (49.7%) and the strongest within participants (61.4%); the LSTM is the opposite (60.0% vs.
  51.8%). The CNN appears to learn participant-specific patterns that do not transfer between people, while
  the LSTM needs more training data than one participant provides.
- **Performance varies widely between people.** Within-participant CNN accuracy ranges from 49.1% to 82.2%.

## Check without R11 (two runs: R03, R07)

R11 is the team's reserved execution test run, and the seed-42 LSTM has already been evaluated on it once.
Repeating the analysis with R03 and R07 only (15 training trials per fold) gives CSP + LDA 54.1% (50.1–58.3),
CNN 54.6% (50.4–58.9) and LSTM 48.6% (47.0–49.9). With so few training trials all models are near chance and
the CNN's advantage over CSP + LDA disappears, so the three-run result depends on having 30 training trials.

## Limitations

- One random seed and a fixed training length for the networks.
- 45 test trials per participant, so individual values are noisy (one trial is about 2 points).
- The three-run protocol uses R11, which is otherwise reserved; treat these numbers as exploratory.

## Files

- `predictions.csv`: every test prediction (protocol, participant, held-out run, model).
- `balanced_accuracy_by_subject.csv`, `summary.csv`: participant-level values and group statistics.
- `within_subject_accuracy.png`: participant-level accuracy for the three models (three-run protocol).
- Code: `src/within_subject_left_right.py`.
