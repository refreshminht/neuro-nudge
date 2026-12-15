\# Reproducibility Guide



This document summarizes the requirements and procedures for

reproducing the experiments reported in:



\*\*Motor Execution and Imagery: EEG Decoding with CNNs,

LSTMs, and Spectral Features\*\*



Harvard University — NEURO 240, Fall 2026.



\## 1. Software environment



\- Python 3.10

\- MNE-Python

\- NumPy

\- SciPy

\- pandas

\- scikit-learn

\- PyTorch

\- Matplotlib

\- pytest



The installation dependencies are specified in:



\- `requirements.txt`

\- `requirements-preprocessing.txt`



The recorded local Windows environment is available in

`requirements-environment.txt`. This snapshot includes a

CUDA 12.8 PyTorch build and may require platform-specific

installation adjustments.



\## 2. Dataset



Download the publicly available PhysioNet EEG Motor

Movement/Imagery Dataset:



https://physionet.org/content/eegmmidb/1.0.0/



Place the original EDF recordings under `data/files/`,

preserving the participant directory structure.



Raw EEG recordings and large generated EEG arrays are not

included in this repository.



\## 3. Experimental reproducibility



Follow the step-by-step commands in \[README.md](README.md)

to regenerate the datasets, train the models, evaluate

classification performance, and generate the figures.



Additional preprocessing documentation:



\- \[Preprocessing guide](README-PREPROCESSING.md)

\- \[Supplementary preprocessing guide](README-ADDON.md)



\## 4. Random seeds and statistical analysis



\- Primary model seed: 42

\- Multi-seed experiments: 42, 123, and 2026

\- Participant-level bootstrap: 10,000 resamples

\- Primary bootstrap seed: 0

\- Rest-referenced spectral audit bootstrap seed: 42



Exact numerical agreement may depend on the software

environment, hardware, and stochastic training operations.



\## 5. Verification



Run the automated unit tests from the repository root:



```bash

python -m pytest -q

```



The tests cover:



\- EEG preprocessing and recording-run mappings

\- Epoch sample counts and signal-quality checks

\- Mu and beta spectral power extraction

\- RMS normalization and training-only standardization

\- Balanced accuracy and participant-level evaluation metrics

\- Participant allocation and separation

\- Recording-run separation and dataset-loading safeguards



GitHub Actions also executes the test suite for pull

requests targeting the main branch and pushes to main.



Passing unit tests does not establish end-to-end

computational reproducibility.



\## 6. Reproducibility checklist



\- \[ ] Install the required Python dependencies.

\- \[ ] Obtain the original PhysioNet EEG recordings.

\- \[ ] Run the unit tests.

\- \[ ] Regenerate the required preprocessed EEG arrays.

\- \[ ] Verify participant and recording-run allocations.

\- \[ ] Train and evaluate the selected models.

\- \[ ] Compare regenerated results with committed results.

\- \[ ] Regenerate the corresponding figures.

\- \[ ] Interpret results using the limitations in the final report.



\## 7. Reference results



The `results/` directory contains saved experimental metrics,

predictions, statistical summaries, and selected checkpoints.



The `figures/` directory contains generated visualizations

and figure-generation scripts.



The final research report is available at:



\[NEURO240\_Final\_Report.pdf](report/NEURO240\_Final\_Report.pdf)

