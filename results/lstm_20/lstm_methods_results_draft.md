# LSTM: short Methods and Results draft for the interim report

## Methods

We trained a single-layer long short-term memory (LSTM) network to classify left- versus right-fist
movements from 64-channel EEG. Each trial is a 3-second epoch (0.5–3.5 s after cue onset, 160 Hz, 480
samples), band-pass filtered at 8–30 Hz and z-scored per channel using the mean and standard deviation of
the training run only. Trials are presented as sequences of 480 time steps with 64 features each. The LSTM
has 32 hidden units; its hidden states are averaged over time, passed through dropout (p = 0.5) and mapped
to two output classes by a linear layer (12,610 trainable parameters).

The model was trained on execution run R03 (300 trials, S001–S020) and validated on execution run R07
(300 trials), using cross-entropy loss and the Adam optimizer (learning rate 0.001, batch size 16, random
seed 42) for at most 50 epochs with early stopping (patience 10). The checkpoint with the lowest validation
loss was kept. Imagery data were not used for training or checkpoint selection. These settings match the
temporal CNN so that the two models can be compared on identical data.

## Results

Validation loss was lowest at epoch 34 and training stopped at epoch 44. On execution validation (R07) the
selected model reached 60.0% balanced accuracy (left recall 53.3%, right recall 66.7%; 130 left and 170
right predictions), compared with 49.7% for the temporal CNN and 53.0% for CSP + LDA on the same trials.
Two further seeds gave 59.0% and 58.0% (mean 59.0%, SD 1.0).

Performance varied widely between participants (mean 59.2%, SD 13.0, range 37.5–87.5%). Four participants
(S010, S005, S015, S001) scored 74–88%, while for seven participants the model predicted a single class for
every trial. The LSTM exceeded the CNN in 12 of 20 participants (mean difference +9.1 points, Wilcoxon
p = 0.014), with most of the gain coming from those four participants.

On the held-out runs, the seed-42 model reached 54.5% balanced accuracy on execution R11 and 55.5% on
imagery R04/R08/R12.

## Limitations

The similar execution and imagery accuracies do not establish zero-shot transfer: both are close to chance,
and the execution-test result (54.5% of 300 trials) is not distinguishable from 50%. Validation accuracy is
optimistic because R07 was used to select the checkpoint. The training set is small (15 trials per
participant), the training loss kept falling after validation loss stopped improving, and the result is
driven by a minority of participants. Trials from one participant are not independent, so trial-level
significance tests overstate the evidence. Finally, the channel/frequency analysis found that
execution-versus-imagery power differences are small and comparable to run-to-run changes, so non-neural
contributions such as muscle activity or recording drift cannot be excluded.
