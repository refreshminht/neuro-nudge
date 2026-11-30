# Left vs. right on held-out participants: CSP + LDA vs. CNN (and LSTM)

## Question

The second half of Artem's first point: when a model is tested on people it has never seen, does CSP + LDA
drop (because its spatial filters are participant-specific), and does the CNN beat it?

## Method

S001–S020, execution runs R03 and R07 (R11 and all imagery runs are not used), original unstandardized
epochs. 5-fold cross-validation over participants: each fold tests on 4 unseen participants (120 trials), so
all 600 trials are tested exactly once.

- CSP + LDA: fitted on the 16 training participants, with all 64 channels and with the project's 15 central
  sensorimotor channels. Settings as in `src/run_csp_lda_validation.py`.
- Temporal CNN and LSTM: team settings (Adam, learning rate 0.001, batch 16, at most 50 epochs, patience 10,
  lowest validation loss). Early stopping uses 4 of the 16 training participants. Test participants are
  never used for any choice.
- 95% confidence intervals resample the 20 participants (10,000 bootstrap samples).

## Results

| Model | Participant mean (95% CI) | Participants above 50% | Predicted left / right |
|---|---|---|---|
| CSP + LDA, 64 channels | 51.2% (49.4–53.3) | 5 of 20 | 408 / 192 |
| CSP + LDA, 15 central channels | 59.5% (54.7–64.4) | 14 of 20 | 336 / 264 |
| Temporal CNN | 51.7% (47.8–56.4) | 11 of 20 | 268 / 332 |
| LSTM | 55.2% (52.4–58.3) | 14 of 20 | 315 / 285 |

Paired differences: CNN minus CSP + LDA (64 channels) +0.5 points (−3.2 to 4.4); CNN minus CSP + LDA
(15 central) −7.8 points (−14.9 to −1.0); LSTM minus CNN +3.4 points (−0.7 to 7.6).

## Interpretation

- **The CNN does not beat CSP + LDA on unseen participants.** It is at chance (51.7%), level with 64-channel
  CSP + LDA and 7.8 points below CSP + LDA restricted to the central channels.
- **Channel selection matters more than model type.** Restricting CSP + LDA to the 15 sensorimotor channels
  raises it from chance to 59.5%, the best result across participants. With all 64 channels it mostly
  predicts one class.
- **CSP + LDA does not drop across participants here.** With central channels it reaches 59.5% on unseen
  participants, about the same as within participants (59.8%). That is different from the usual expectation,
  probably because within-participant models have only 30 training trials while the cross-participant model
  has 480.
- **The LSTM generalises modestly** (55.2%, interval excludes 50%), consistent with its 54.5% and 55.5% on the
  held-out runs.

## Limitations

- One random seed for the networks; the CNN's selected epoch ranges from 3 to 18 across folds, so it is
  unstable with this little data.
- S017–S020 on R07 were used earlier for validation in the run-held-out experiments, so this is exploratory.
- The networks train on 12 participants (4 are used for early stopping) while CSP + LDA trains on 16.
- The CNN and LSTM were not run on the 15 central channels; that is the obvious next comparison.

## Files

`predictions.csv`, `balanced_accuracy_by_subject.csv`, `summary.csv`, `cross_subject_accuracy.png`.
Code: `src/cross_subject_left_right.py`.
