\# Experimental Configurations



This document summarizes the principal experimental

configurations used in the final NEURO 240 research report.



\## EEG dataset and preprocessing



| Parameter | Configuration |

|---|---|

| Dataset | PhysioNet EEG Motor Movement/Imagery |

| Available participants | 109 |

| Sampling frequency | 160 Hz |

| Full EEG montage | 64 channels |

| Reduced montage | 15 sensorimotor channels |

| Bandpass filter | 8–30 Hz |

| Epoch window | 0.5–3.5 s after cue onset |

| Epoch duration | 3 s |

| Samples per epoch | 480 |

| Motor execution runs | R03, R07, R11 |

| Motor imagery runs | R04, R08, R12 |

| Mu frequency band | 8–13 Hz |

| Beta frequency band | 13–30 Hz |



\## Sensorimotor electrodes



FC3, FC1, FCz, FC2, FC4,

C3, C1, Cz, C2, C4,

CP3, CP1, CPz, CP2, CP4.



\## Participant allocations



\### Movement-direction decoding and transfer



Participants S001–S020.



For zero-shot execution-to-imagery transfer:



| Partition | Recording runs |

|---|---|

| Training | R03 |

| Validation | R07 |

| Held-out execution | R11 |

| Zero-shot imagery | R04, R08, R12 |



\### Motor-condition classification



| Partition | Participants |

|---|---|

| Training | S001–S035 |

| Development validation | S036–S042 |

| Reserved, not evaluated | S043–S050 |



\### Joint participant- and run-held-out evaluation



| Partition | Participants | Runs |

|---|---|---|

| Training | S001–S028 | R03, R04, R07, R08 |

| Checkpoint selection | S029–S035 | R03, R04, R07, R08 |

| Evaluation | S036–S042 | R11, R12 |



\## Model architectures



| Parameter | TemporalCNN | CompactCNN | LSTM |

|---|---|---|---|

| Hidden channels or units | 32, 64, 64 | 16, 32, 32 | 32 |

| Convolution kernels | 15, 7, 5 | 15, 7, 5 | N/A |

| Pooling factors | 2, 2 | 4, 4 | N/A |

| Dropout | 0.5 | 0.4 | 0.5 |



Neural networks use Adam optimization, a learning rate of

0.001, and cross-entropy loss.



\## Matched rest-referenced spectral analysis



| Parameter | Configuration |

|---|---|

| Welch segment length | 160 samples |

| Welch overlap | 80 samples |

| FFT length | 256 |

| Rest reference duration | 1.5 s |

| Rest-window offset from interval end | 0.2 s |

| Spectral features | 30 |

| Classifier | Logistic regression |

| Regularization parameter C | 1 |

| Solver | L-BFGS |

| Maximum iterations | 2000 |



\## Evaluation and uncertainty



\- Primary metric: balanced accuracy.

\- Binary chance-level reference: 50%.

\- Participant-level bootstrap: 10,000 resamples.

\- Confidence interval: 95%.

\- Multi-seed evaluation: 42, 123, and 2026.



\## Interpretation



These configurations correspond to the principal experiments

described in the final report. Earlier pilot experiments may

use different parameters.



Participant-held-out evaluation alone does not establish

recording invariance. The eight reserved participants were

not evaluated in the reported experiments.



For methodological details and scientific limitations,

consult the \[final research report](report/NEURO240\_Final\_Report.pdf).

