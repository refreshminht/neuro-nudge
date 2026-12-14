// NEURO 240 final report (Typst, NeurIPS 2026 layout)
// Blue "To write" boxes summarize what still has to be written; delete each
// box once its section is done.
#import "@preview/bloated-neurips:0.8.0": neurips2026

#let affls = (
  harvard: (
    institution: "Harvard University",
  ),
)

#let authors = (
  (name: "Minh-Thy Tyler", affl: "harvard", email: "minhthytyler@g.harvard.edu"),
  (name: "Ozgur Ege Aydogan", affl: "harvard", email: "ozguregeaydogan@g.harvard.edu"),
)

// Blue box summarizing what still has to be written in a section.
#let note(body) = block(width: 100%, fill: rgb("#eef4fb"), stroke: (left: 2pt + rgb("#4a7ab5")), inset: 8pt, radius: 2pt, text(size: 9pt)[*To write:* #body])
// Visible marker for a single missing item.
#let todo(body) = text(fill: red)[[TODO: #body]]
// Grey box shown where a figure file still has to be added.
#let placeholder(body) = rect(width: 90%, height: 3cm, stroke: gray, inset: 8pt, align(center + horizon, text(fill: gray, size: 9pt, body)))

#show: neurips2026.with(
  title: [Motor Execution and Imagery: EEG Decoding with \ CNNs, LSTMs, and Spectral Features],
  authors: (authors, affls),
  keywords: ("EEG", "Motor Execution", "Motor Imagery", "CNN", "LSTM"), // taken from the title; change as you like
  abstract: [#note[
    - One paragraph, roughly 150 to 250 words, covering the project from start to finish.
    - The question and why it matters.
    - The dataset and the two tasks (execution vs. imagery; left vs. right fist).
    - Execution vs. imagery: RMS-normalized CNN 59.0%, ordinary CNN 53.8%, mu/beta baseline 55.9%; paired intervals for all model differences include zero.
    - The recording-run finding: same-condition runs separated at about 57%; rest epochs 57.6% versus task epochs 57.0% (difference −0.6 pp, 95% CI −5.9 to +5.4).
    - Left vs. right: CNN 61.4% within participants, 51.7% on held-out participants; matched comparison on 15 channels: CSP + LDA 60.9%, CNN 54.7%, LSTM 52.5%.
    - One sentence on what the results mean.
  ]],
  bibliography: bibliography("references.bib"),
  bibliography-opts: (title: [References], full: false, style: "ieee"), // only cited entries are listed
  accepted: none, // none shows author names
)

#show ref: it => {
  let el = it.element
  if el != none and el.func() == figure {
    strong(it)
  } else {
    it
  }
}

= Introduction

Motor imagery plays an important role in electroencephalography (EEG)-based brain--computer interfaces (BCIs), but reliable decoding often requires imagery-specific calibration data. Motor execution offers a potential alternative because executed and imagined movements engage overlapping neural systems #cite(<hardwick2018>)#cite(<miller2010>). A better understanding of the similarities and differences between these conditions could help identify EEG representations that support motor decoding across tasks.

Execution and imagery are usually recorded in separate blocks, so a classifier that separates the two conditions could be using differences between recordings rather than task-related brain activity #cite(<li2021>)#cite(<cecotti2025>). This raises the question: can CNNs distinguish motor execution from imagery in participants they have not seen, after normalization of overall EEG channel amplitude, and does this discrimination reflect task-related activity or differences between the recording runs in which the two conditions were collected? We address this question through comparisons with conventional spectral classifiers, amplitude normalization, participant-held-out validation, run-decoding and rest-period controls, and analyses of spatial, spectral, and recording-specific EEG characteristics.

= Related Work

Motor execution and imagery engage partially overlapping neural systems, including sensorimotor networks associated with movement preparation and control #cite(<hardwick2018>)#cite(<miller2010>). Both conditions involve changes in sensorimotor mu and beta rhythms over the central C3 and C4 electrodes, but the magnitude and spatial distribution of these responses differ between executed and imagined movements. Electrocorticography recordings showed that imagery changes activity in the same cortical areas as execution, but more weakly #cite(<miller2010>), and mobile EEG during walking showed shared mu and beta modulation along with differences suggesting that imagery requires additional cortical resources #cite(<mustile2024>). These studies compare brain activity at the group level, so they do not test whether a decoder can separate or transfer between the two conditions in new participants, which is the question we address.

Classical EEG decoders provide an established reference for motor classification. Common spatial patterns (CSP) identify spatial filters that emphasize differences in oscillatory activity, while linear discriminant analysis (LDA) uses the resulting features for classification. Because CSP estimates covariance matrices from every channel, it is sensitive to noise and small training sets, and regularized versions were developed to address this #cite(<lotte2011>). Previous studies have also investigated deep neural networks for motor imagery decoding #cite(<tayeb2019>), including compact convolutional networks designed for the small datasets typical of EEG #cite(<lawhern2018>), and transfer between motor execution and imagery #cite(<gwon2024>)#cite(<perezvelasco2025>). Generalizing to new participants is a separate challenge, because EEG features vary more between people than within a person across sessions #cite(<huang2023>). These findings show the need for a comparison between conventional spectral features and neural-network representations. CNNs offer the potential to capture temporal and cross-channel relationships beyond simple power measurements. However, comparisons between decoders often differ in training data, channels, or evaluation protocol. We assess the potential advantages of learned representations by comparing CNNs with classical classifiers under matched training conditions.

EEG is also non-stationary, and its statistics change within a session, across sessions, and across individuals #cite(<cecotti2025>). When all trials of a class are recorded in the same block, a classifier can learn block-level differences unrelated to the class and report inflated accuracy #cite(<li2021>). Motor execution and imagery are usually recorded in separate runs, so the same problem can affect execution-versus-imagery decoding. We address this with run-decoding and rest-period controls.

= Methods

== Dataset and Preprocessing

We used the PhysioNet EEG Motor Movement/Imagery Dataset #cite(<schalk2009>)#cite(<schalk2004>)#cite(<pollard2026>), which contains 64-channel EEG recordings at 160~Hz. We selected unilateral left- and right-fist execution runs R03, R07, and R11 and imagery runs R04, R08, and R12. We bandpass-filtered the continuous EEG recordings between 8 and 30~Hz using the default zero-phase finite impulse response (FIR) filter in MNE-Python #cite(<gramfort2013>). We extracted 3-second epochs from 0.5 to 3.5 seconds after task onset without baseline correction, yielding 480 samples per channel. Signal-quality assessments included checks for nonfinite values, flat channels, and excessive peak-to-peak amplitudes. We estimated electrode-specific high-amplitude thresholds using the upper quartile and interquartile range (Q3 + 3 × IQR) of peak-to-peak amplitudes from execution-training recordings. We retained flagged epochs in the primary analyses and used the quality-control results to assess signal variability across participants and conditions.

We used MNE-Python for preprocessing and CSP #cite(<gramfort2013>), PyTorch for the neural networks #cite(<paszke2019>), and scikit-learn for LDA, logistic regression, and evaluation metrics #cite(<pedregosa2011>). All code is available at #link("https://github.com/refreshminht/neuro-nudge")[github.com/refreshminht/neuro-nudge].

== Left/Right Motor Decoding and Execution-to-Imagery Transfer

For left/right motor decoding, we used 20 participants (S001--S020). We trained on 300 execution trials from R03, validated on 300 trials from R07, and kept 300 trials from R11 as a held-out execution test. We also set aside 900 imagery trials from R04, R08, and R12 to test zero-shot transfer from execution to imagery. We compared three decoders: a temporal CNN with 66,146 parameters, a single-layer LSTM with 32 hidden units and 12,610 parameters, and a classical CSP + LDA decoder.

The temporal CNN takes 64-channel epochs of 480 samples as input and uses three convolutional blocks that filter the signal over time. The first block applies 32 filters of length 15, the second applies 64 filters of length 7, and the third applies 64 filters of length 5. Each convolution is followed by batch normalization and an ELU activation. The first two blocks also use average pooling, which halves the length of the signal. Global average pooling then averages each of the 64 filter outputs over time. The result passes through dropout (p = 0.5) and a final linear layer that outputs the left and right classes.

The CSP + LDA decoder extracts four CSP components with a covariance regularization of 0.1. The log-variance of each component is used as a feature for an LDA classifier with automatic shrinkage. Both steps were implemented with MNE-Python and scikit-learn.

Both networks were trained with Adam, using a learning rate of 0.001 and cross-entropy loss. We kept the checkpoint with the best accuracy on the execution validation run and tested it on imagery without any imagery-specific fine-tuning. This gave a common benchmark for left/right decoding and let us compare classical spatial features with learned temporal representations. We also evaluated all three decoders under within-participant and held-out-participant protocols.

In the within-participant evaluation, each model was trained on 30 trials from two execution runs of a participant and tested on the 15 trials from that participant's remaining run. The networks were trained for a fixed 30 epochs with no early stopping or checkpoint selection, so the test run was never used to choose the model. Channels were standardized using statistics from the training data only. In the held-out-participant evaluation, we used five-fold cross-validation on execution runs R03 and R07. In each fold, 12 participants were used to train the networks, 4 for early stopping (patience 10, at most 50 epochs), and 4 for testing. CSP + LDA was fitted on all 16 non-test participants.

== Matched Left/Right Comparison

In the held-out-participant comparison for left/right decoding, CSP + LDA was fitted on all 16 development participants, while the neural networks were trained on 12 and used the remaining 4 for early stopping. The best CSP + LDA model also used only 15 sensorimotor channels (FC3, FC1, FCz, FC2, FC4, C3, C1, Cz, C2, C4, CP3, CP1, CPz, CP2, and CP4), while the neural networks used all 64. As a result, differences in accuracy between the decoders could come from differences in training data and channels rather than from the decoders themselves. To address this, we matched the inputs and repeated the comparison. We split participants S001–S020 into five folds of four participants each. In each fold, the same 12 participants were used to train every decoder, 4 participants were used only to choose the stopping epoch of the neural networks, and the remaining 4 participants formed the test set. The early-stopping participants were not added to the CSP + LDA training set, so all three decoders were trained on identical data. All decoders used execution runs R03 and R07, and we ran the full comparison twice, once with all 64 channels and once with the 15 sensorimotor channels.

The CNN and LSTM were trained with Adam (learning rate 0.001, batch size 16) for at most 50 epochs, with early stopping after 10 epochs without improvement on the early-stopping participants. Channels were standardized using statistics from the training participants only, and all runs used random seed 42.

== Execution-versus-Imagery Classification <sec-methods-condition>

Our second experiment addressed a complementary question: Can a classifier distinguish motor execution from imagery independent of movement direction? For this task, we used 50 participants and the same 15 sensorimotor channels. We assigned S001--S035 to training, S036--S042 to validation, and S043--S050 to a reserved final-test group. The development dataset contained 3,150 training trials and 630 validation trials, with equal numbers of execution and imagery examples.

We compared two CNN configurations. The ordinary CNN used channel standardization based on the training data. The root-mean-square (RMS)-normalized CNN divided each channel within each epoch by its RMS amplitude. This transformation reduced overall channel-amplitude differences while preserving aspects of temporal structure, relative spectral content, and within-channel waveform shape. Both configurations used the same compact CNN, a smaller version of the temporal CNN described above. It takes 15-channel epochs of 480 samples as input and uses three convolutional blocks with 16 filters of length 15, 32 filters of length 7, and 32 filters of length 5. Each convolution is followed by batch normalization and an ELU activation, and the first two blocks use average pooling by a factor of 4. Global average pooling, dropout (p = 0.4), and a linear layer then output the execution and imagery classes. The networks were trained with Adam (learning rate 0.001, batch size 32) and cross-entropy loss for up to 35 epochs, and we kept the epoch with the lowest validation loss, stopping early after 8 epochs without improvement. We also trained logistic-regression classifiers with three conventional feature representations: absolute mu/beta log power, within-channel mu/beta ratios, and relative spectral-shape features. These baselines allowed us to compare neural-network representations with conventional spectral measurements.

== Robustness and Signal-Level Analyses

We repeated the CNN experiments with three random seeds (42, 123, and 2026) and compared classification performance across validation participants. We also introduced an excluded-run evaluation. We trained models on execution R03/R07 and imagery R04/R08 from S001--S028, selected checkpoints with S029--S035, and evaluated them on execution R11 and imagery R12 from S036--S042.

We examined task-period mu/beta power, scalp topographies, and regional spectral differences. Additionally, we applied exploratory electrode and frequency-band perturbations to trained CNN inputs to characterize model sensitivity.
The results of these analyses are reported in #ref(<sec-appendix>, supplement: [Appendix]).

== Run-Decoding Control

To investigate recording-run effects, we evaluated both the ordinary and RMS-normalized CNNs on all 15 unique pairwise combinations of the six recording runs, comprising six same-condition pairs and nine different-condition pairs. These experiments were repeated with three random seeds (42, 123, and 2026) to assess whether recording runs remained distinguishable when motor condition was held constant. We retained the participant-level development split used for execution-versus-imagery classification, with S001--S035 for training and S036--S042 for validation.

== Rest-Period Control

If the CNN separates execution from imagery using task-related brain activity, it should not be able to separate the two run types when no task is performed. To test this, we trained the same CNNs on rest periods only. Each run alternates between task trials and rest periods that last about 4.1–4.3 s. From each rest period, we took the final 3 s and kept it only if at least 1 s had passed since rest began (median 1.1 s). We skipped the start of each rest period because beta activity rebounds for a short time after a movement ends, so early rest can still contain movement-related signals #cite(<bailey2025>). Rest epochs were processed in the same way as task epochs, with the same 8–30 Hz filter, the same 15 sensorimotor channels, and the same length of 480 samples.

We used runs R03 and R07 (execution) and R04 and R08 (imagery) from participants S001–S042, with 15 rest epochs per participant per run, for 2,520 rest epochs in total. Participants S001–S035 were used for training and S036–S042 for validation, and S043–S050 were not read. We trained the CNNs to separate three pairs of rest data: R03 vs. R07 and R04 vs. R08, where both runs have the same task, and R03 + R07 vs. R04 + R08, which compares rest from execution runs with rest from imagery runs. We used the same CNNs, settings, and three random seeds as in the execution-versus-imagery experiment. For comparison, we also classified task epochs from the same four runs.

== Rest-Referenced Spectral Analysis

#note[
  - Ozgur: describe the rest-referenced mu/beta normalization (how rest power is estimated, the formula, the classifier, and the split).
]

== Statistical Analysis

For the analyses in #ref(<sec-res-within>) and #ref(<sec-res-rundecoding>), balanced accuracy was computed separately for each evaluation participant. Where several seeds were run, values were first averaged across seeds within each participant. We then resampled participants with replacement 10,000 times and reported the 2.5th and 97.5th percentiles of the resampled means as 95% confidence intervals. For comparisons between models or between run-pair categories, we computed the difference within each participant and resampled those paired differences, so both sides of a comparison always used the same participants.

For the pooled validation results in #ref(<sec-res-transfer>), we instead pooled the trials of the resampled participants and recomputed balanced accuracy, consistent with how those point estimates were calculated. All reported analyses are exploratory development analyses. Confidence intervals should be interpreted cautiously, particularly for analyses based on the seven-participant validation cohort. Participants S043--S050 remain reserved for final evaluation.

#note[
  - Say how the three execution-versus-imagery classifiers were compared: differences computed within each validation participant, then the participant bootstrap.
  - State that the absolute mu/beta baseline was re-implemented to export trial-level predictions, give its settings (Welch spectrum with 2-s segments and 50% overlap, log power in 8–13 and 13–30 Hz for 15 channels, standardization, logistic regression), and that it reproduces 55.87%. Replace this with the original exported predictions if they are available.
  - Code: src/spectral_baseline_predictions.py, src/paired_model_comparison.py.
]

= Results

== Left/Right Motor Decoding and Execution-to-Imagery Transfer <sec-res-transfer>

We established CNN, LSTM, and CSP + LDA benchmarks under a common validation protocol. On execution-validation run R07, the CNN achieved 49.67% balanced accuracy, CSP + LDA achieved 53.00%, and the LSTM achieved 60.00% (#ref(<fig-transfer>)A). The CNN assigned 263 of 300 validation trials to the left-fist class, indicating a substantial imbalance in its class-specific predictions. Participant-bootstrap 95% confidence intervals were 54.9--65.5% for the LSTM, 50.8--55.4% for CSP + LDA, and 46.7--52.5% for the CNN. The LSTM achieved the highest validation accuracy among the tested approaches.

We next assessed the selected LSTM checkpoint without imagery-specific fine-tuning. The model achieved 54.5% balanced accuracy on held-out execution R11 and 55.5% on imagery R04/R08/R12 (#ref(<fig-transfer>)B).
These results established a common benchmark for classical and neural movement decoders and provided a quantitative comparison between execution validation, held-out execution, and zero-shot imagery evaluation. This comparison also motivated our subsequent analysis of execution--imagery EEG characteristics.

#figure(
  image("figures/fig_transfer_results.png", width: 100%),
  caption: [Execution-trained motor decoding and zero-shot imagery evaluation. (A) Execution-validation balanced accuracy of CNN, LSTM, and CSP + LDA classifiers across 20 participants. (B) Held-out execution and imagery performance of the selected LSTM checkpoint. Error bars show participant-bootstrap 95% confidence intervals, and dashed lines indicate 50% balanced accuracy.],
) <fig-transfer>

== Within- and Across-Participant Left/Right Decoding <sec-res-within>

We evaluated left/right motor decoding under within-participant and participant-held-out protocols to examine model performance across evaluation settings and determine whether neural-network decoders offer an advantage over CSP + LDA.

Within participants, the CNN reached 61.4% balanced accuracy (95% CI 57.4--65.6) and was above 50% in 18 of 20 participants, providing evidence of left/right discriminability under this protocol. CSP + LDA with all 64 channels reached 55.6% (51.6--59.9). Restricting CSP + LDA to the 15 sensorimotor channels increased balanced accuracy to 59.8% (54.2--65.7), with seven of 20 participants achieving at least 65%. The CNN did not demonstrate a clear performance advantage over sensorimotor-channel CSP + LDA ($+1.7$ percentage points, 95% CI $-4.4$ to $7.8$). The LSTM reached 51.8% (49.3--54.8) and performed near chance under this small-sample protocol.

In the participant-held-out evaluation, sensorimotor-channel CSP + LDA achieved 59.5% balanced accuracy (54.7--64.4), numerically similar to its within-participant performance (#ref(<fig-protocols>)). The LSTM reached 55.2% (52.4--58.3), whereas the CNN was not clearly above chance at 51.7% (47.8--56.4), 7.8 points below sensorimotor-channel CSP + LDA (95% CI $-14.9$ to $-1.0$). With all 64 channels, CSP + LDA was not clearly above chance (51.2%, 49.4--53.3). These results highlight the importance of sensorimotor-channel selection for CSP + LDA. The CNN achieved higher balanced accuracy in the within-participant evaluation than in the participant-held-out evaluation, motivating further investigation under matched channel configurations and recording-run protocols.

These analyses used a single random seed for the neural networks. The within-participant evaluation included R11, which was reserved for held-out execution evaluation in #ref(<sec-res-transfer>). When the analysis was restricted to R03 and R07, all models achieved balanced accuracies within five percentage points of chance. In the participant-held-out evaluation, CSP + LDA was fitted using 16 participants, whereas the neural networks used 12 participants for weight optimization and four for early stopping. Differences in recording-run composition and training-data allocation therefore limit direct conclusions about participant generalization and architecture-specific effects.
#ref(<sec-res-matched>) repeats the held-out-participant comparison with matched training participants, runs, and channels.

#figure(
  image("figures/fig_M5_left_right_protocols.png", width: 100%),
  caption: [Left/right decoding within and across participants. Participant-mean balanced accuracy of CSP + LDA (64 and 15 sensorimotor channels), the temporal CNN, and the LSTM. Left: each model is trained on two execution runs of a participant and tested on that participant's remaining run. Right: five-fold cross-validation over S001–S020 using runs R03 and R07, tested on held-out participants. Error bars show 95% confidence intervals, and the dashed line marks chance (50%).],
) <fig-protocols>


== Matched Left/Right Comparison on Held-Out Participants <sec-res-matched>

With all 64 channels, none of the decoders generalized well to new participants. CSP + LDA reached 50.2% balanced accuracy (95% CI 47.8–52.7), the CNN 51.8% (47.9–56.4), and the LSTM 55.2% (52.4–58.3). The LSTM was the only decoder clearly above chance, and it outperformed CSP + LDA by 5.0 percentage points (1.1 to 9.2).

With the 15 sensorimotor channels, CSP + LDA reached 60.9% (55.6–66.4) and was above 50% in 16 of 20 participants. The CNN reached 54.7% (52.1–57.9) and the LSTM 52.5% (49.0–55.4). CSP + LDA outperformed the CNN by 6.2 percentage points (0.7 to 12.0) and the LSTM by 8.4 percentage points (3.0 to 13.7), and both intervals excluded zero (#ref(<fig-matched>)).

The CSP + LDA advantage did not come from extra training participants. With 12 training participants it reached 60.9%, compared with 59.5% with 16 participants in the earlier comparison. Channel selection mattered much more for CSP + LDA than for the networks. Restricting CSP + LDA to the sensorimotor channels raised its accuracy from 50.2% to 60.9%, while the CNN and LSTM changed by less than 3 percentage points. We think this is because CSP has to estimate a covariance matrix from every channel. With 64 channels and limited data, it can fit noise from channels that do not carry motor signals, and picking the 15 channels over motor cortex removes that noise ahead of time. The networks have to learn which channels matter, and with only 12 training participants they may not learn it well. These results used a single random seed for the neural networks, so the network estimates may vary with initialization.

#figure(
  image("figures/fig_M6_left_right_matched.png", width: 85%),
  caption: [Matched left/right comparison on held-out participants. Participant-mean balanced accuracy of CSP + LDA, the temporal CNN, and the LSTM with all 64 channels (left) and the 15 sensorimotor channels (right). All decoders were trained on the same 12 participants and runs (R03 and R07) in each of five folds over S001–S020 and tested on the 4 held-out participants. Error bars show participant-bootstrap 95% confidence intervals, and the dashed line marks chance (50%). With matched training data, CSP + LDA on the sensorimotor channels outperformed both networks.],
) <fig-matched>

== Execution-versus-Imagery Classification and Spectral Baselines

We next examined whether CNNs could distinguish execution from imagery in unseen participants. The ordinary CNN achieved 53.81% balanced accuracy across 630 validation trials, while the RMS-normalized CNN achieved 59.05% (#ref(<fig-condition>)A). The confusion matrices (#ref(<fig-condition>)B--D) illustrate differences in class-specific predictions across the models. The RMS-normalized CNN correctly classified 66.67% of execution trials and 51.43% of imagery trials.

The conventional spectral baselines achieved 55.87% balanced accuracy with absolute mu/beta power, 52.06% with within-channel mu/beta ratios, and 48.25% with relative spectral-shape features. The RMS-normalized CNN achieved the highest participant-held-out validation balanced accuracy among the tested configurations, exceeding the strongest spectral baseline by 3.18 percentage points.

These findings suggest that EEG recordings from motor execution and imagery remain distinguishable after normalization of overall channel amplitude. However, the extent to which this discrimination reflects task-specific neural activity or recording-run characteristics requires further investigation, as addressed in #ref(<sec-res-rundecoding>) and #ref(<sec-res-rest>).

#figure(
  placeholder[Interim report Figure 3: put the image file in report/figures/ and replace this box with an image(...) call],
  caption: [Execution--imagery classification with CNN and spectral features. (A) Participant-held-out validation balanced accuracy of two CNN configurations and three spectral-feature classifiers (S036--S042). (B--D) Confusion matrices for the ordinary CNN, RMS-normalized CNN, and absolute mu/beta power classifier.],
) <fig-condition>

== Robustness Across Training Seeds and Participants

We repeated the execution-versus-imagery CNN experiments with three random seeds to assess the consistency of the normalization advantage.

The RMS-normalized CNN achieved balanced accuracies of 59.05%, 59.05%, and 58.10%, with a mean of 58.73%. The ordinary CNN achieved 53.81%, 55.40%, and 55.08%, with a mean of 54.76% (#ref(<fig-seeds>)A). The RMS-normalized CNN achieved higher validation accuracy across all three seeds. This result indicates that the observed advantage was consistent across the tested model initializations.

We also compared results across the seven validation participants (#ref(<fig-seeds>)B). Performance varied between individuals. The RMS-normalized CNN was higher than the ordinary CNN for six of the seven participants (all except S042), and the relative performance of the CNN and spectral baseline differed across participants. This comparison provides two complementary perspectives on model robustness: random-seed experiments characterize variation across training runs, while participant-level analyses show how performance differs across individuals. Because all seeds were evaluated on the same seven participants, we tested whether the differences between classifiers hold across participants in the next section.

#figure(
  image("figures/fig_seed_robustness.png", width: 100%),
  caption: [CNN robustness across random seeds and validation participants. (A) Balanced accuracy of ordinary and RMS-normalized CNNs across three seeds. (B) Participant-level balanced accuracy of both CNNs (seed 42) and the absolute mu/beta power classifier on S036--S042. Dashed lines indicate 50% balanced accuracy.],
) <fig-seeds>

== Paired Comparison of Execution-versus-Imagery Classifiers

The RMS-normalized CNN had higher accuracy than the ordinary CNN for every seed. However, all three seeds were evaluated on the same seven validation participants, so this does not show that the gap would hold for other people. To test this, we compared the three classifiers within each participant and estimated 95% confidence intervals with a participant bootstrap.

For seed 42, the RMS-normalized CNN outperformed the ordinary CNN by 5.2 percentage points (95% CI −0.6 to +10.3) and the mu/beta spectral baseline by 3.2 percentage points (−1.6 to +8.6). The ordinary CNN was 2.1 percentage points below the baseline (−7.5 to +3.3). Averaging the CNNs over three seeds gave similar results, with differences of +4.0 (−2.5 to +9.9), +2.9 (−0.8 to +7.2), and −1.1 (−6.7 to +4.1) percentage points (#ref(<fig-paired>)).

Every interval included zero. The RMS-normalized CNN showed a consistent trend toward higher accuracy, but with seven validation participants we could not establish an advantage for any of the three classifiers.

#figure(
  image("figures/fig_M3_paired_model_differences.png", width: 85%),
  caption: [Paired comparison of execution-versus-imagery classifiers. Each row shows the difference in balanced accuracy between two classifiers, computed within each validation participant (S036--S042). Filled circles use the CNNs from seed 42, and open squares use the CNNs averaged over three seeds. The mu/beta spectral baseline does not depend on the seed. Horizontal lines show participant-bootstrap 95% confidence intervals, and the dashed line marks no difference. All intervals include zero.],
) <fig-paired>

== Generalization to an Excluded Recording-Run Pair

We conducted an additional experiment to examine how execution-versus-imagery classification changes across participant groups and recording-run pairs. Under this protocol, we trained the models on execution R03/R07 and imagery R04/R08 from S001--S028 and selected checkpoints with S029--S035. We then evaluated the models on execution R11 and imagery R12 from S036--S042.

The RMS-normalized CNN achieved 59.05% balanced accuracy during development validation and 50.48% on the excluded-run evaluation. The ordinary CNN achieved 54.52% and 51.43%, respectively. The absolute spectral-power baseline achieved 50.95% during development validation and 54.76% on the excluded-run evaluation (#ref(<fig-excluded>)). The RMS-normalized CNN exhibited an 8.57-percentage-point reduction in balanced accuracy, whereas the spectral-power baseline showed a modest increase. This contrasting behavior motivated the run-decoding control in #ref(<sec-res-rundecoding>).

Because both participant identity and recording-run pair changed between evaluations, this analysis reflects their combined influence. We therefore interpret it as an additional generalization control rather than a direct estimate of either factor individually.

#figure(
  image("figures/fig_excluded_run.png", width: 75%),
  caption: [Development validation and excluded-run evaluation of execution-versus-imagery classifiers. Balanced accuracy of ordinary CNN, RMS-normalized CNN, and absolute spectral-power models under the additional run-pair protocol. Solid bars show development validation on S029--S035 with execution R03/R07 and imagery R04/R08, and hatched bars show the excluded-run evaluation on S036--S042 with execution R11 and imagery R12. Dashed line indicates 50% balanced accuracy.],
) <fig-excluded>

== Run-Decoding Control <sec-res-rundecoding>

We investigated whether recording-run characteristics could contribute to execution-versus-imagery classification by evaluating the CNNs on pairwise recording-run discrimination tasks (#ref(<fig-rundecoding>)). In the selected dataset runs, each imagery run follows its corresponding execution run, creating a potential confound between task condition and recording order. We first verified the original six-run classification results, reproducing balanced accuracies of 53.81% and 59.05% for the ordinary and RMS-normalized CNNs, respectively, using seed 42.

With the RMS-normalized CNN, R03 versus R07 (both execution) reached 57.1% (95% CI 53.7--60.0) and R04 versus R08 (both imagery) reached 57.0% (50.5--66.5), close to the 58.7% (53.6--64.1) for execution versus imagery. Across all run pairs, same-condition pairs averaged 54.3% (51.6--57.3) and different-condition pairs 56.3% (54.6--58.1), a difference of 2.0 percentage points ($-0.4$ to $4.5$). For the ordinary CNN, the corresponding difference was 1.6 percentage points (95% CI 0.7--2.7). Run pairs involving the first recording run of a condition generally showed greater discriminability, whereas discrimination between later execution runs approached chance level (R07 versus R11, 51.0%).

Selected same-condition run pairs were distinguishable at accuracies approaching those observed for execution-versus-imagery classification. Across all run pairs, the RMS-normalized CNN showed a modest difference between same-condition and different-condition classification, with the paired confidence interval spanning zero. Together with the reduced performance on the excluded-run evaluation, these findings suggest that recording-related variability may contribute to condition-classification performance. However, the fixed association between motor condition and recording run, differences in training-data availability between the six-run and pairwise tasks, and the limited validation cohort prevent a direct quantification of the respective contributions of recording-related variability and task-specific neural activity.

#figure(
  image("figures/fig_run_decoding_control.png", width: 100%),
  caption: [Run-decoding control. Validation balanced accuracy of the ordinary CNN (left) and RMS-normalized CNN (right) when trained to tell two recording runs apart. Black diamonds show the six-run execution-versus-imagery task, open circles show pairs of runs with the same condition, and gray squares show pairs of runs with different conditions. Points are means over seven validation participants (S036–S042) and three seeds, horizontal lines are participant-bootstrap 95% confidence intervals, and dashed lines indicate 50% balanced accuracy.],
) <fig-rundecoding>

== Rest-Period Control <sec-res-rest>

If the CNN relied on task-related brain activity, it should perform at chance (50% for two balanced classes) when trained and tested on rest periods. Instead, the RMS-normalized CNN separated rest epochs from execution runs and imagery runs with 57.6% balanced accuracy (95% CI 53.3–62.1), and six of the seven validation participants were above 50%. This was almost the same as its accuracy on task epochs from the same four runs, 57.0% (53.3–61.3). The difference between task and rest was −0.6 percentage points (−5.9 to +5.4) (#ref(<fig-rest>)).

Rest epochs could also be separated when both runs had the same task. For the two execution runs (R03 vs. R07), accuracy was 61.6% on rest and 57.1% on task epochs, a difference of −4.4 pp (−10.8 to +2.4). For the two imagery runs (R04 vs. R08), accuracy was 52.4% on rest and 57.0% on task epochs, a difference of +4.6 pp (−2.9 to +12.2). All three task-minus-rest intervals included zero. Rest pairs that included R03, the first run, were the easiest to separate (62.7% against R04 and 64.3% against R08), while R07 vs. R08 was at chance (50.5%). This matches the pattern in the run-decoding control. The ordinary CNN showed the same result, with 57.9% on rest compared with 53.7% on task epochs.

These results show that differences between recording runs are enough to explain the CNN's accuracy in separating execution from imagery. They do not show that task information is absent, but the CNN performed no better on task epochs than on rest epochs.

#figure(
  image("figures/fig_M1_rest_run_decoding.png", width: 85%),
  caption: [Rest-period control. Validation balanced accuracy of the RMS-normalized CNN when trained on task epochs (solid bars) or rest epochs (hatched bars) from the same runs. The three comparisons are two execution runs (R03 vs. R07), two imagery runs (R04 vs. R08), and execution runs vs. imagery runs (R03 and R07 vs. R04 and R08). Rest epochs are the final 3 s of each rest period, starting at least 1 s after rest began. Bars show the mean over three seeds for validation participants S036–S042. Error bars show participant-bootstrap 95% confidence intervals, and the dashed line marks chance (50%). Rest epochs were separated about as well as task epochs, so recording-run differences are enough to explain the accuracy.],
) <fig-rest>

== Rest-Referenced Spectral Analysis

#note[
  - Ozgur: results of the rest-referenced mu/beta normalization and the rest-referenced run-decoding controls, with a figure and caption.
]

= Discussion

In this work, the RMS-normalized CNN achieved the highest participant-held-out validation balanced accuracy among the tested execution-versus-imagery classifiers and consistently outperformed the ordinary CNN across three random seeds. However, paired participant-level comparisons did not establish an advantage for any of the three classifiers, and the CNN reached similar accuracy on same-condition run pairs and on rest periods. This suggests that recording-run differences, rather than task-related activity, can account for its accuracy.

The left/right decoding experiments highlighted the benefits of sensorimotor-channel selection for CSP + LDA and revealed differences in model performance across evaluation protocols. Execution-to-imagery transfer was limited. Sensorimotor-channel CSP + LDA achieved competitive performance in both within-participant and participant-held-out evaluations, and it achieved the highest accuracy when all decoders were trained on the same participants, runs, and 15 sensorimotor channels. The CNN performed much worse on new participants than within participants, likely because EEG varies greatly from person to person, so a model trained on one group of people does not transfer well to someone new.

The excluded-run evaluation and run-decoding control identified recording-related variability as an important consideration for interpreting execution-versus-imagery classification. Selected same-condition recording runs were distinguishable at accuracies approaching those observed for execution-versus-imagery classification, and run-related information remained decodable during rest. Rest referencing did not consistently reduce this discriminability. Our spatial and spectral analyses also identified modest regional differences in mu- and beta-band power, while input-perturbation experiments highlighted electrodes and frequency ranges associated with CNN prediction sensitivity.

#note[
  - Ozgur: one or two sentences on what the rest-referenced analysis adds.
]

Our study has two main limitations. The execution-versus-imagery validation set included only seven participants, so confidence intervals are wide, and rest periods lasted only about 4 s, so post-movement beta rebound may still be present in rest epochs from execution runs #cite(<bailey2025>).

Overall, our results suggest that execution-versus-imagery decoding in this dataset largely reflects differences between recording runs rather than task-related brain activity.

= AI Reflection

#note[
  - Worth 4 points. Write it yourselves; it is graded on how clearly and thoughtfully you describe your use of the tools.
  - Which AI tools you used (chat assistants, coding assistants).
  - What you used them for: writing and debugging code, running analyses, finding papers, drafting or editing text, making figures.
  - Where they helped and where they did not.
  - How you checked that their output was correct.
  - Which parts of the code and the text they produced.
]

// ---------------------------------------------------------------------------
// Appendix.
#pagebreak(weak: true)
#counter(heading).update(0)
#set heading(numbering: "A.1")

= Supporting Analyses <sec-appendix>

== Spatial and Spectral Differences Between Motor Execution and Imagery

We compared task-period mu- and beta-band power across 20 participants to characterize the spatial distribution of execution--imagery differences. The scalp topographies revealed spatially varying power differences between the two conditions in both frequency bands (#ref(<fig-topo>)A,B). Imagery showed approximately 0.35~dB higher mu power over central electrodes and 0.04~dB higher power over peripheral electrodes.

Beta-band differences showed a distinct regional pattern. Imagery-minus-execution beta power averaged approximately $+0.11$~dB centrally and $-0.18$~dB peripherally. Participant-level central-minus-peripheral contrasts averaged approximately $+0.30$~dB for mu and $+0.29$~dB for beta (#ref(<fig-topo>)C). The individual contrasts illustrated substantial interparticipant variability in both frequency bands. The individual-electrode comparisons did not reach the false-discovery-rate-adjusted significance threshold of $q < 0.05$, which supports a cautious interpretation of the regional patterns.

We also examined spectral differences between recording runs within the same condition. Some within-condition differences were comparable to the execution-versus-imagery contrasts, which further motivates explicit recording-run controls. The reported values represent task-period spectral power rather than baseline-normalized event-related desynchronization.

#figure(
  placeholder[Interim report Figure 7: put the image file in report/figures/ and replace this box with an image(...) call],
  caption: [Spatial and spectral differences between motor execution and imagery. (A,B) Scalp topographies of imagery-minus-execution task-period mu- and beta-band power across 20 participants. (C) Participant-level central-minus-peripheral contrasts (gray) and group means (black diamonds). No individual electrode survived false-discovery-rate correction.],
) <fig-topo>

== Channel, Frequency-Band, and Signal-Quality Sensitivity

We further examined how changes in electrode inputs, frequency content, and signal quality affected CNN predictions. Our quality-control analyses characterized high-amplitude artifact flags across participants and recording conditions. These measurements provided an additional reference for the interpretation of condition-dependent EEG differences.

We then conducted input-perturbation experiments with the RMS-normalized CNN and the development-validation recordings from S029--S035. The model achieved 59.05% balanced accuracy with its original inputs. After removal of the mu band, balanced accuracy was 50.95%; after removal of the beta band, it was 50.24%. Electrode perturbations also affected classification performance, with removal of CPz and C4 reducing balanced accuracy by 7.38 and 5.24 percentage points, respectively.

These experiments demonstrate that the CNN's predictions are sensitive to specific electrodes and frequency ranges. They also provide a basis for subsequent comparisons of models with different input representations. Because the perturbations modified inputs after model training, the results characterize sensitivity to input changes rather than isolated physiological contributions. Future matched-training experiments can examine these signal components under controlled model configurations.
