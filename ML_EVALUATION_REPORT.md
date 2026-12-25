# Respiratory model evaluation

Run `run-20261225-201004-67ff9e28` completed locally on 25 December 2026. The selected RBF support vector machine reached **47.86% accuracy, 33.92% macro F1 and 46.71% ICBHI score** on 2,873 held-out cycles.

## Training and validation

`artifacts/respiratory_features.csv` contains 6,898 cycles with 670 numeric acoustic descriptors each. The pipeline removes recording DC, resamples to 16 kHz, crops each annotation and applies a fourth-order zero-phase 100–2,000 Hz Butterworth band-pass. It extracts waveform, FFT, STFT band energy and spectral statistics, 64 Mel band summaries, 20 MFCCs and their first and second derivatives. The FFT window is 1,024 samples for the time-frequency features, with a 256-sample hop. The cycle FFT uses a full-length Hann window. Training excluded patient identifiers, diagnoses, split indicators, annotation flags, target labels and file metadata.

All patients on the official test list were held out in full. The two overlapping patients contribute an additional 117 test cycles. This prevents patient leakage and changes the evaluation population relative to the published split.

| Stage | Patients | Cycles |
| --- | ---: | ---: |
| Training | 61 | 3,308 |
| Validation | 16 | 717 |
| Test | 49 | 2,873 |

Three-fold grouped cross-validation on training patients selected hyperparameters. Seed 43 selected validation patients within the development pool. The selection criterion was validation macro F1. The final model was refit on 77 patients and 4,025 cycles. All pairwise patient intersections were empty.

| Candidate | CV macro F1 | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: |
| Majority prior | — | 72.11% | 20.95% |
| Balanced logistic regression | 37.63% | 45.61% | 34.56% |
| Balanced RBF SVM | 42.44% | 52.86% | 35.80% |
| XGBoost | 35.68% | 59.41% | 34.51% |

The SVM used standardization fit on development data, C = 2 and gamma = scale. The saved model is 17,661,989 bytes. The run took 117.00 seconds using precomputed features. Batch evaluation including probability and metric calculations took 2.28 ms per cycle.

## Independent test results

| Metric | Result |
| --- | ---: |
| Accuracy | 47.86% |
| Balanced accuracy | 34.75% |
| Macro precision | 34.01% |
| Macro recall | 34.75% |
| Macro F1 | 33.92% |
| ICBHI abnormal sensitivity | 35.90% |
| ICBHI normal specificity | 57.52% |
| ICBHI score | 46.71% |
| Macro one-vs-rest ROC AUC | 0.6326 |

Rows are actual labels and columns are predictions.

| Actual | Normal | Crackles | Wheeze | Both |
| --- | ---: | ---: | ---: | ---: |
| Normal | 914 | 448 | 170 | 57 |
| Crackles | 221 | 373 | 32 | 52 |
| Wheeze | 216 | 77 | 69 | 38 |
| Both | 96 | 49 | 42 | 19 |

The score averages correctly classified abnormal cycles (461 of 1,284) and correctly classified normal cycles (914 of 1,589). A correct abnormal prediction requires the exact abnormal class. The selected model's accuracy is below the 55.31% fraction of normal cycles. It identified only 69 of 400 wheeze cycles and 19 of 206 cycles with both findings. This model is unsuitable for clinical decisions.

## Reproducibility

The run directory under `artifacts/` contains the refitted `model.joblib`, four validation models, a split manifest, test predictions, CSV and JSON metrics, model metadata and a registered bundle. The integration audit reloaded the saved model, reproduced all 2,873 predictions and recomputed the metrics. The audio-fault task is evaluated separately in [FAULT_DETECTION_REPORT.md](FAULT_DETECTION_REPORT.md).
