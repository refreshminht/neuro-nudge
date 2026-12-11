// NEURO 240 final report (Typst, NeurIPS 2026 layout)
// The text is the interim report, moved into the final-report sections.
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
  bibliography-opts: (title: [References], full: false), // only cited entries are listed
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

Motor imagery plays an important role in electroencephalography (EEG)-based brain--computer interfaces (BCIs), but reliable decoding often requires imagery-specific calibration data. Motor execution offers a potential alternative because executed and imagined movements engage overlapping neural systems. A better understanding of the similarities and differences between these conditions could help identify EEG representations that support motor decoding across tasks.

Our initial project investigated whether convolutional neural networks (CNNs) and long short-term memory (LSTM) networks could learn left- and right-fist movements from execution EEG and transfer that knowledge to imagery without task-specific fine-tuning. The preliminary experiments established our preprocessing and model-training pipeline and highlighted the importance of dataset size, class-specific predictions, and evaluation design.

We subsequently expanded the dataset, introduced classical decoding baselines, and developed a complementary execution-versus-imagery classification task.
Our current research question is: Can CNNs distinguish motor execution from imagery in participants they have not seen, after normalization of overall EEG channel amplitude, and does this discrimination reflect task-related activity or differences between the recording runs in which the two conditions were collected? We address this question through comparisons with conventional spectral classifiers, amplitude normalization, participant-held-out validation, run-decoding and rest-period controls, and analyses of spatial, spectral, and recording-specific EEG characteristics.

The PhysioNet dataset records execution and imagery in separate runs. This structure provides an opportunity to examine how recording order, electrode characteristics, participant variability, and movement-related activity influence classification. We therefore evaluate whether condition discrimination persists after amplitude normalization and how classification performance changes across participants and recording runs.

Building on our interim results, this report makes four contributions:

- *A matched left/right comparison.* We retrain CSP + LDA, the CNN, and the LSTM on the same participants, runs, and channels, so that differences between models on new participants are not caused by differences in training data (#ref(<sec-res-matched>)).
- *Paired comparisons of execution-versus-imagery classifiers.* We compare the RMS-normalized CNN, the ordinary CNN, and the spectral baseline within each validation participant, with participant-bootstrap confidence intervals (#ref(<sec-methods-condition>)).
- *A rest-period control.* We test whether the CNN can tell execution runs from imagery runs using only rest epochs, when no task is performed (#ref(<sec-res-rest>)).
- *A rest-referenced spectral analysis.* We normalize mu and beta power to rest-period activity to reduce run-level differences in the spectral features.

#todo[Ozgur: check that the last bullet describes the rest-referenced analysis correctly.]

= Related Work

Motor execution and imagery engage partially overlapping neural systems, including sensorimotor networks associated with movement preparation and control #cite(<hardwick2018>)#cite(<miller2010>). Both conditions involve changes in sensorimotor mu (8--13~Hz) and beta (13--30~Hz) rhythms, particularly over central electrodes such as C3 and C4. The magnitude and spatial distribution of these responses can differ between executed and imagined movements.

Classical EEG decoders provide an established reference for motor classification. Common spatial patterns (CSP) identify spatial filters that emphasize differences in oscillatory activity, while linear discriminant analysis (LDA) uses the resulting features for classification. Previous studies have also investigated deep neural networks for motor imagery decoding #cite(<tayeb2019>) and transfer between motor execution and imagery #cite(<gwon2024>)#cite(<perezvelasco2025>). These findings motivate a comparison between conventional spectral features and neural-network representations. CNNs offer the potential to capture temporal and cross-channel relationships beyond simple power measurements. By comparing CNNs with classical classifiers, we can assess the potential advantages of learned representations under comparable evaluation conditions.

#note[
  - The rubric gives 8 points to the introduction and literature review, and the handout asks for at least five sources with their contributions, limitations, and relation to your work. Expand this section beyond the current citations.
  - Execution versus imagery: say what earlier work found about shared and different mu/beta activity. Possible source: Mustile et al. 2024 (bib key mustile2024).
  - Classical versus deep decoders: explain why CSP is regularized and how compact networks are designed for small EEG datasets. Possible sources: Lotte and Guan 2011 (lotte2011), Lawhern et al. 2018, EEGNet (lawhern2018).
  - Generalization across participants: differences between people are larger than differences within a person, which is the setting of the held-out-participant tests. Possible source: Huang et al. 2023 (huang2023).
  - Recording-related confounds: EEG changes over a session, and block designs let a classifier use block-level differences unrelated to the class. Connect this to execution and imagery being recorded in separate runs. Possible sources: Li et al. 2021 (li2021), Cecotti et al. 2025 (cecotti2025).
  - Post-movement beta rebound: how long it lasts and why that matters for a rest-period control. Possible source: Bailey and Bardouille 2025 (bailey2025).
  - All of these entries are already in references.bib. Read each paper before describing it.
]

= Methods

== Dataset and Preprocessing

We used the PhysioNet EEG Motor Movement/Imagery Dataset #cite(<schalk2009>)#cite(<schalk2004>)#cite(<pollard2026>), which contains 64-channel EEG recordings at 160~Hz. We selected unilateral left- and right-fist execution runs R03, R07, and R11 and imagery runs R04, R08, and R12.

We bandpass-filtered the continuous EEG recordings between 8 and 30~Hz using the default zero-phase finite impulse response (FIR) filter in MNE-Python #cite(<gramfort2013>). We extracted 3-second epochs from 0.5 to 3.5 seconds after task onset without baseline correction, yielding 480 samples per channel. Signal-quality assessments included checks for nonfinite values, flat channels, and excessive peak-to-peak amplitudes. We estimated electrode-specific high-amplitude thresholds using the upper quartile and interquartile range (Q3 + 3 × IQR) of peak-to-peak amplitudes from execution-training recordings. We retained flagged epochs in the primary analyses and used the quality-control results to assess signal variability across participants and conditions.

== Left/Right Motor Decoding and Execution-to-Imagery Transfer

We expanded our original five-participant dataset to 20 participants (S001--S020). The execution dataset contained 300 training trials from R03, 300 validation trials from R07, and 300 held-out execution trials from R11. We reserved an additional 900 imagery trials from R04, R08, and R12 for zero-shot transfer evaluation. We compared three approaches: a temporal CNN with approximately 66,146 parameters, a single-layer LSTM with 32 hidden units and approximately 12,610 parameters, and a classical CSP + LDA decoder.

The temporal CNN takes 64-channel epochs of 480 samples as input and uses three convolutional blocks that filter the signal over time. The first block applies 32 filters of length 15, the second applies 64 filters of length 7, and the third applies 64 filters of length 5. Each convolution is followed by batch normalization and an ELU activation. The first two blocks also use average pooling, which halves the length of the signal. Global average pooling then averages each of the 64 filter outputs over time. The result passes through dropout (p = 0.5) and a final linear layer that outputs the left and right classes.

The CSP + LDA decoder extracts four CSP components with a covariance regularization of 0.1. The log-variance of each component is used as a feature for an LDA classifier with automatic shrinkage. Both steps were implemented with MNE-Python and scikit-learn.

The neural networks used Adam optimization with a learning rate of 0.001 and cross-entropy loss. We selected checkpoints according to execution-validation performance and evaluated transfer without imagery-specific fine-tuning. This protocol established a common reference for movement-direction classification and allowed us to compare classical spatial features with learned temporal representations. For left/right decoding, we also evaluated CSP + LDA, the CNN, and the LSTM under within-participant and participant-held-out protocols.

In the within-participant evaluation, each model was trained on 30 trials from two execution runs and evaluated on 15 trials from the remaining run. The neural networks were trained for a fixed 30 epochs (Adam, learning rate 0.001, batch size 16, seed 42) with no early stopping or checkpoint selection, so the held-out run was never used for model selection. Channels were standardized with training-fold statistics only. For held-out-participant evaluation, we performed five-fold cross-validation using execution runs R03 and R07. Within each fold, 12 participants were used for neural-network training, four for early stopping (patience 10, maximum 50 epochs), and four for held-out evaluation. CSP + LDA was fitted using all 16 development participants.

== Matched Left/Right Comparison

#note[
  - Why: in the first held-out-participant test, CSP + LDA was fitted on 16 participants and the networks on 12, and the best CSP + LDA used 15 channels while the networks used 64.
  - Design: five folds over S001–S020; in each fold the same 12 participants train every decoder, 4 are used only to choose the stopping epoch of the networks, and 4 are the test set.
  - Same runs for all decoders (R03, R07); run once with 64 channels and once with the 15 sensorimotor channels.
  - Training settings: Adam, learning rate 0.001, batch size 16, at most 50 epochs, patience 10, seed 42; channels standardized with training participants only.
  - Code: src/matched_left_right.py.
]

== Execution-versus-Imagery Classification <sec-methods-condition>

Our second experiment addressed a complementary question: Can a classifier distinguish motor execution from imagery independent of movement direction?

We expanded the cohort to 50 participants and selected 15 sensorimotor EEG channels: FC3, FC1, FCz, FC2, FC4, C3, C1, Cz, C2, C4, CP3, CP1, CPz, CP2, and CP4. We assigned S001--S035 to training, S036--S042 to validation, and S043--S050 to a reserved final-test group. The development dataset contained 3,150 training trials and 630 validation trials, with equal numbers of execution and imagery examples.

We compared two CNN configurations. The ordinary CNN used channel standardization based on the training data. The root-mean-square (RMS)-normalized CNN divided each channel within each epoch by its RMS amplitude. This transformation reduced overall channel-amplitude differences while preserving aspects of temporal structure, relative spectral content, and within-channel waveform shape. We also trained logistic-regression classifiers with three conventional feature representations: absolute mu/beta log power, within-channel mu/beta ratios, and relative spectral-shape features. These baselines allowed us to compare neural-network representations with conventional spectral measurements. The temporal CNN takes 64-channel epochs of 480 samples as input and uses three convolutional blocks that filter the signal over time. The first block applies 32 filters of length 15, the second applies 64 filters of length 7, and the third applies 64 filters of length 5. Each convolution is followed by batch normalization and an ELU activation. The first two blocks also use average pooling, which halves the length of the signal. Global average pooling then averages each of the 64 filter outputs over time. The result passes through dropout (p = 0.5) and a final linear layer that outputs the left and right classes. The CSP + LDA decoder extracts four CSP components with a covariance regularization of 0.1. The log-variance of each component is used as a feature for an LDA classifier with automatic shrinkage. Both steps were implemented with MNE-Python and scikit-learn.


== Robustness and Signal-Level Analyses

We repeated the CNN experiments with three random seeds (42, 123, and 2026) and compared classification performance across validation participants. We also introduced an excluded-run evaluation. We trained models on execution R03/R07 and imagery R04/R08 from S001--S028, selected checkpoints with S029--S035, and evaluated them on execution R11 and imagery R12 from S036--S042.

We examined task-period mu/beta power, scalp topographies, and regional spectral differences. Additionally, we applied exploratory electrode and frequency-band perturbations to trained CNN inputs to characterize model sensitivity.
The results of these analyses are reported in #ref(<sec-appendix>, supplement: [Appendix]).

== Run-Decoding Control

To investigate recording-run effects, we evaluated both the ordinary and RMS-normalized CNNs on all 15 unique pairwise combinations of the six recording runs, comprising six same-condition pairs and nine different-condition pairs. These experiments were repeated with three random seeds (42, 123, and 2026) to assess whether recording runs remained distinguishable when motor condition was held constant. We retained the participant-level development split used for execution-versus-imagery classification, with S001--S035 for training and S036--S042 for validation.

== Rest-Period Control

#note[
  - Purpose: test whether the CNN can separate execution runs from imagery runs when no task is performed.
  - Rest epochs: each trial is followed by a rest period (annotation T0) of about 4.1–4.3 s. Explain that you took the final 3 s of each rest period and kept it only if at least 1 s had passed since rest began (median 1.1 s), and why (post-movement beta rebound; suggested by the TA).
  - Same 8–30 Hz filter, same 15 channels, same length (480 samples) as task epochs.
  - Data: runs R03, R04, R07, R08 of S001–S042; 15 rest epochs per participant per run; 2,520 in total. S043–S050 were not read.
  - Classification tasks: R03 vs. R07, R04 vs. R08, and R03 + R07 vs. R04 + R08; same CNNs, same settings, three seeds; the task-epoch comparison uses the same four runs.
  - Code: src/build_rest_run_dataset.py, src/run_rest_run_control.py, src/summarize_rest_run_control.py.
]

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

== Software and Code

#note[
  - The instructions ask you to name and cite the software, libraries and any starting code. List MNE-Python (bib key gramfort2013), PyTorch (paszke2019) and scikit-learn (pedregosa2011), and say what each was used for.
  - Link the repository: https://github.com/refreshminht/neuro-nudge.
  - Name any tutorials or starting code you built on.
]

= Results

== Expanded Motor Decoding and Execution-to-Imagery Transfer <sec-res-transfer>

We increased the CNN training dataset from 75 to 300 execution trials and established CNN, LSTM, and CSP + LDA benchmarks under a common validation protocol. On execution-validation run R07, the CNN achieved 49.67% balanced accuracy, CSP + LDA achieved 53.00%, and the LSTM achieved 60.00% (#ref(<fig-transfer>)A). The CNN assigned 263 of 300 validation trials to the left-fist class, indicating a substantial imbalance in its class-specific predictions. Participant-bootstrap 95% confidence intervals were 54.9--65.5% for the LSTM, 50.8--55.4% for CSP + LDA, and 46.7--52.5% for the CNN. The LSTM achieved the highest validation accuracy among the tested approaches.

We next assessed the selected LSTM checkpoint without imagery-specific fine-tuning. The model achieved 54.5% balanced accuracy on held-out execution R11 and 55.5% on imagery R04/R08/R12 (#ref(<fig-transfer>)B).
These results established a common benchmark for classical and neural movement decoders and provided a quantitative comparison between execution validation, held-out execution, and zero-shot imagery evaluation. This comparison also motivated our subsequent analysis of execution--imagery EEG characteristics.

#figure(
  placeholder[Interim report Figure 1: put the image file in report/figures/ and replace this box with an image(...) call],
  caption: [Execution-trained motor decoding and zero-shot imagery evaluation. (A) Execution-validation balanced accuracy of CNN, LSTM, and CSP + LDA classifiers across 20 participants. (B) Held-out execution and imagery performance of the selected LSTM checkpoint. Dashed lines indicate 50% balanced accuracy.],
) <fig-transfer>

== Within- and Across-Participant Left/Right Decoding <sec-res-within>

We evaluated left/right motor decoding under within-participant and participant-held-out protocols to examine model performance across evaluation settings and determine whether neural-network decoders offer an advantage over CSP + LDA.

Within participants, the CNN reached 61.4% balanced accuracy (95% CI 57.4--65.6) and was above 50% in 18 of 20 participants, providing evidence of left/right discriminability under this protocol. CSP + LDA with all 64 channels reached 55.6% (51.6--59.9). Restricting CSP + LDA to the 15 sensorimotor channels increased balanced accuracy to 59.8% (54.2--65.7), with seven of 20 participants achieving at least 65%. The CNN did not demonstrate a clear performance advantage over sensorimotor-channel CSP + LDA ($+1.7$ percentage points, 95% CI $-4.4$ to $7.8$). The LSTM reached 51.8% (49.3--54.8) and performed near chance under this small-sample protocol.

In the participant-held-out evaluation, sensorimotor-channel CSP + LDA achieved 59.5% balanced accuracy (54.7--64.4), numerically similar to its within-participant performance (#ref(<fig-protocols>)). The LSTM reached 55.2% (52.4--58.3), whereas the CNN was not clearly above chance at 51.7% (47.8--56.4), 7.8 points below sensorimotor-channel CSP + LDA (95% CI $-14.9$ to $-1.0$). With all 64 channels, CSP + LDA was not clearly above chance (51.2%, 49.4--53.3). These results highlight the importance of sensorimotor-channel selection for CSP + LDA. The CNN achieved higher balanced accuracy in the within-participant evaluation than in the participant-held-out evaluation, motivating further investigation under matched channel configurations and recording-run protocols.

These analyses used a single random seed for the neural networks. The within-participant evaluation included R11, which was reserved for held-out execution evaluation in #ref(<sec-res-transfer>). When the analysis was restricted to R03 and R07, all models achieved balanced accuracies within five percentage points of chance. In the participant-held-out evaluation, CSP + LDA was fitted using 16 participants, whereas the neural networks used 12 participants for weight optimization and four for early stopping. Differences in recording-run composition and training-data allocation therefore limit direct conclusions about participant generalization and architecture-specific effects.
#ref(<sec-res-matched>) repeats the held-out-participant comparison with matched training participants, runs, and channels.

#figure(
  image("figures/cross_subject_accuracy_bw.png", width: 85%),
  caption: [Left/right decoding on held-out participants. Participant-mean balanced accuracy with 95% confidence intervals (5-fold over S001--S020, execution R03 and R07). Dashed line indicates 50% balanced accuracy.],
) <fig-protocols>

#note[
  - Optional: replace this figure with figures/fig_M5_left_right_protocols.png, which shows the within-participant and held-out-participant results side by side for all four decoders, and rewrite the caption to match.
  - The last paragraph above says the unequal training data limits conclusions. Add a sentence pointing to the matched comparison in the next section.
]

== Matched Left/Right Comparison on Held-Out Participants <sec-res-matched>

#note[
  - 64 channels: CSP + LDA 50.2% (95% CI 47.8–52.7), CNN 51.8% (47.9–56.4), LSTM 55.1% (52.4–58.3). None generalizes well.
  - 15 sensorimotor channels: CSP + LDA 60.9% (55.6–66.4), CNN 54.7% (52.1–57.9), LSTM 52.5% (49.0–55.4).
  - Paired differences on 15 channels: CSP + LDA minus CNN +6.2 pp (0.7 to 12.0); CSP + LDA minus LSTM +8.4 pp (3.0 to 13.7). Both intervals exclude zero.
  - Points to make: the CSP + LDA advantage was not due to its extra training participants (60.9% with 12 participants versus 59.5% with 16); channel selection matters a lot for CSP + LDA (50.2% to 60.9%) and little for the networks.
  - Explain why you think this happens, in your own words, and note the networks used one seed.
  - Numbers: results/final_presentation/left_right_matched/summary.csv.
]

#figure(
  image("figures/fig_M6_left_right_matched.png", width: 85%),
  caption: [#todo[Write the caption: what the two panels show, the participants and runs, what the error bars are, and the main takeaway.]],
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

We also compared results across the seven validation participants (#ref(<fig-seeds>)B). Performance varied between individuals, and the relative performance of the CNN and spectral baseline differed across participants. This comparison provides two complementary perspectives on model robustness: random-seed experiments characterize variation across training runs, while participant-level analyses show how performance differs across individuals.

#figure(
  placeholder[Interim report Figure 4: put the image file in report/figures/ and replace this box with an image(...) call],
  caption: [CNN robustness across random seeds and validation participants. (A) Balanced accuracy of ordinary and RMS-normalized CNNs across three seeds. (B) Participant-level balanced accuracy of both CNNs and the absolute mu/beta power classifier on S036--S042.],
) <fig-seeds>

== Paired Comparison of Execution-versus-Imagery Classifiers

#note[
  - Motivation: the RMS-normalized CNN is higher for every seed, but all seeds share the same seven validation participants, so that does not show the gap would hold for other people.
  - Seed 42: RMS CNN minus ordinary CNN +5.2 pp (95% CI −0.6 to +10.3); RMS CNN minus mu/beta baseline +3.2 (−1.6 to +8.6); ordinary CNN minus baseline −2.1 (−7.5 to +3.3).
  - Three-seed mean: +4.0 (−2.5 to +9.9); +2.9 (−0.8 to +7.2); −1.1 (−6.7 to +4.1).
  - Conclusion to state: every interval includes zero, so a trend but no established advantage for any classifier.
  - Numbers: results/final_presentation/statistics/paired_bootstrap_ci.csv.
]

#figure(
  image("figures/fig_M3_paired_model_differences.png", width: 85%),
  caption: [#todo[Write the caption: what the points and lines are, the two marker types (seed 42 and three-seed mean), the participants, and that all intervals include zero.]],
) <fig-paired>

== Generalization to an Excluded Recording-Run Pair

We conducted an additional experiment to examine how execution-versus-imagery classification changes across participant groups and recording-run pairs. Under this protocol, we trained the models on execution R03/R07 and imagery R04/R08 from S001--S028 and selected checkpoints with S029--S035. We then evaluated the models on execution R11 and imagery R12 from S036--S042.

The RMS-normalized CNN achieved 59.05% balanced accuracy during development validation and 50.48% on the excluded-run evaluation. The ordinary CNN achieved 54.52% and 51.43%, respectively. The absolute spectral-power baseline achieved 50.95% during development validation and 54.76% on the excluded-run evaluation (#ref(<fig-excluded>)). The RMS-normalized CNN exhibited an 8.57-percentage-point reduction in balanced accuracy, whereas the spectral-power baseline showed a modest increase. This contrasting behavior motivated the run-decoding control in #ref(<sec-res-rundecoding>).

Because both participant identity and recording-run pair changed between evaluations, this analysis reflects their combined influence. We therefore interpret it as an additional generalization control rather than a direct estimate of either factor individually.

#figure(
  placeholder[Interim report Figure 5: put the image file in report/figures/ and replace this box with an image(...) call],
  caption: [Development validation and excluded-run evaluation of execution-versus-imagery classifiers. Balanced accuracy of ordinary CNN, RMS-normalized CNN, and absolute spectral-power models under the additional run-pair protocol. Development validation used S029--S035 with execution R03/R07 and imagery R04/R08; excluded-run evaluation used S036--S042 with execution R11 and imagery R12. Dashed line indicates 50% balanced accuracy.],
) <fig-excluded>

== Run-Decoding Control <sec-res-rundecoding>

We investigated whether recording-run characteristics could contribute to execution-versus-imagery classification by evaluating the CNNs on pairwise recording-run discrimination tasks (#ref(<fig-rundecoding>)). In the selected dataset runs, each imagery run follows its corresponding execution run, creating a potential confound between task condition and recording order. We first verified the original six-run classification results, reproducing balanced accuracies of 53.81% and 59.05% for the ordinary and RMS-normalized CNNs, respectively, using seed 42.

With the RMS-normalized CNN, R03 versus R07 (both execution) reached 57.1% (95% CI 53.7--60.0) and R04 versus R08 (both imagery) reached 57.0% (50.5--66.5), close to the 58.7% (53.6--64.1) for execution versus imagery. Across all run pairs, same-condition pairs averaged 54.3% (51.6--57.3) and different-condition pairs 56.3% (54.6--58.1), a difference of 2.0 percentage points ($-0.4$ to $4.5$). For the ordinary CNN, the corresponding difference was 1.6 percentage points (95% CI 0.7--2.7). Run pairs involving the first recording run of a condition generally showed greater discriminability, whereas discrimination between later execution runs approached chance level (R07 versus R11, 51.0%).

Selected same-condition run pairs were distinguishable at accuracies approaching those observed for execution-versus-imagery classification. Across all run pairs, the RMS-normalized CNN showed a modest difference between same-condition and different-condition classification, with the paired confidence interval spanning zero. Together with the reduced performance on the excluded-run evaluation, these findings suggest that recording-related variability may contribute to condition-classification performance. However, the fixed association between motor condition and recording run, differences in training-data availability between the six-run and pairwise tasks, and the limited validation cohort prevent a direct quantification of the respective contributions of recording-related variability and task-specific neural activity.

#figure(
  placeholder[Interim report Figure 6: put the image file in report/figures/ and replace this box with an image(...) call],
  caption: [Run-decoding control. Validation balanced accuracy (mean and 95% CI over seven participants, three seeds) for the six-run execution-versus-imagery task, same-condition run pairs, and different-condition run pairs. Dashed lines indicate 50% balanced accuracy.],
) <fig-rundecoding>

== Rest-Period Control <sec-res-rest>

#note[
  - State the logic: if the CNN used task-related activity, it should be at chance on rest epochs.
  - Main result (RMS-normalized CNN, three seeds): execution runs vs. imagery runs from rest epochs 57.6% (95% CI 53.3–62.1); from task epochs of the same four runs 57.0% (53.3–61.3); task minus rest −0.6 pp (−5.9 to +5.4).
  - Same-condition pairs: R03 vs. R07 rest 61.6% (56.2–66.0), task 57.1% (53.5–60.0), difference −4.4 pp (−10.8 to +2.4). R04 vs. R08 rest 52.4% (44.4–60.0), task 57.0% (50.5–66.2), difference +4.6 pp (−2.9 to +12.2). All three intervals include zero.
  - Detail worth mentioning: rest pairs with R03, the first run, are the most separable (R03 vs. R04 62.7%, R03 vs. R08 64.3%); R07 vs. R08 is at chance (50.5%). This matches the earlier run-decoding observation.
  - Ordinary CNN: rest 57.9% versus task 53.7% for execution runs vs. imagery runs.
  - Interpretation to write carefully: recording-run differences are enough to explain the accuracy; this does not prove task information is absent.
  - Numbers: results/final_presentation/rest_run_control/. Figure M2 (task minus rest differences) is available in report/figures/ if you want a second figure.
]

#figure(
  image("figures/fig_M1_rest_run_decoding.png", width: 85%),
  caption: [#todo[Write the caption: what the solid and hatched bars are, the three comparisons, how rest epochs were defined, the participants and seeds, the error bars, and the takeaway.]],
) <fig-rest>

== Rest-Referenced Spectral Analysis

#note[
  - Ozgur: results of the rest-referenced mu/beta normalization and the rest-referenced run-decoding controls, with a figure and caption.
]

= Discussion and Conclusion

== Main Findings

Our experiments expanded the project from an initial CNN--LSTM comparison to a systematic investigation of execution-versus-imagery EEG classification. We increased the participant cohort, established classical and spectral baselines, compared normalization strategies, and assessed performance across participants, recording runs, and signal perturbations. The RMS-normalized CNN achieved the highest participant-held-out validation balanced accuracy among the tested execution-versus-imagery classifiers and consistently outperformed the ordinary CNN across three random seeds.
However, paired participant-level comparisons did not establish an advantage for any of the three classifiers, and the rest-period control showed that recording-run differences are sufficient to account for this accuracy.

The additional left/right decoding experiments highlighted the benefits of sensorimotor-channel selection for CSP + LDA and revealed differences in model performance across evaluation protocols.
Sensorimotor-channel CSP + LDA achieved competitive performance in both within-participant and participant-held-out evaluations, and it exceeded both neural networks when training participants, runs, and channels were matched.

The excluded-run evaluation and run-decoding control identified recording-related variability as an important consideration for interpreting execution-versus-imagery classification. Selected same-condition recording runs were distinguishable at accuracies approaching those observed for execution-versus-imagery classification. Our spatial and spectral analyses also identified modest regional differences in mu- and beta-band power, while input-perturbation experiments highlighted electrodes and frequency ranges associated with CNN prediction sensitivity. Together, these findings motivate further investigation of the contributions of task-related EEG modulation and recording-related variability.

#note[
  - Recording-run confounds: bring together the three lines of evidence (same-condition run decoding, the excluded-run drop, and rest epochs decoding as well as task epochs) and say what they mean for interpreting above-chance accuracy. Li et al. 2021 (li2021) describe the same issue for block designs.
  - Left/right generalization: the CNN is best within participants and near chance on new ones; with matched training data, CSP + LDA on 15 channels is ahead of both networks. Say why you think so. Huang et al. 2023 (huang2023) is relevant.
  - Ozgur: what the rest-referenced analysis adds.
]

== Limitations

#note[
  - Seven validation participants for execution versus imagery, so intervals are wide and no detected difference is not proof of no difference.
  - Rest is not a perfect control: rest periods are about 4 s and the beta rebound can last 4–5 s (bailey2025), so rest epochs from execution runs may retain movement-related activity.
  - Condition and recording run cannot be separated in this dataset.
  - The matched left/right networks used one seed.
  - The accuracy of the spectral baseline depends on its spectral-estimation settings.
  - Say whether the reserved participants S043–S050 were evaluated. If not, say so plainly.
]

== Conclusion

#note[
  - Two or three sentences stating the main conclusions of the report.
  - Optional: one sentence on what you would do next.
]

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
