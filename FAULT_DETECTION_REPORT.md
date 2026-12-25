# Controlled audio fault evaluation

The independent XGBoost classifier reached **96.24% accuracy and 96.20% macro F1** on 13,624 held-out examples. These measurements apply to the specific controlled transformations described here. They do not establish performance on field failures or medical conditions.

## Dataset

The generator processed all 6,898 real annotated cycles, yielding 6,898 controls and 48,286 modified examples. The 55,184 FLACs cover 126 patients, with 6,898 examples per class. Every file was read back to check its sample rate and length and to compute the 14 raw-signal descriptors from the saved PCM16 audio. No respiratory audio was synthesized for the respiratory task. Original WAVs remain unchanged.

| Code | Label | Operation |
| --- | --- | --- |
| A | NO_INJECTED_FAULT | Original mono cycle at native rate, stored as PCM16 |
| B | AUDIO_NOISE | Add seeded Gaussian noise scaled to RMS with a 0.002 floor |
| C | AUDIO_CLIPPING | Amplify and clip to a fixed threshold with gain adapted to the 95th amplitude percentile |
| D | SIGNAL_LOSS | Set all samples to zero |
| E | STUCK_SIGNAL | Hold the sample with the largest absolute amplitude |
| F | AUDIO_DROPOUT | Zero an 80 ms block every 320 ms |
| G | WEAK_SIGNAL | Multiply amplitude by 0.03 |
| H | SAMPLING_ERROR | Decimate by two, then interpolate to the original length |

All injected variants use moderate severity. The per-example seed, parameters, original and output paths, cycle, patient, recording, respiratory label and fault target are recorded in `artifacts/fault_runs/icbhi-2017/fault_dataset.csv`. The separate `fault_features.csv` excludes paths and transformation parameters. Only numeric fault measurements are used as predictors. Spectrum features use the opening window of up to 2,048 samples. Amplitude and discontinuity measurements use the whole cycle.

## Patient-disjoint training

| Stage | Patients | Examples |
| --- | ---: | ---: |
| Training | 75 | 28,712 |
| Validation | 25 | 12,848 |
| Test | 26 | 13,624 |

Independent patient-group shuffles used seeds 42 and 43. Every variant from each source patient stayed together. Three-fold patient-grouped cross-validation tuned each candidate. Validation macro F1 determined the winner before refitting on 100 development patients.

| Model | CV macro F1 | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: |
| Logistic regression | 87.08% | 87.23% | 86.92% |
| XGBoost | 97.59% | 98.04% | 98.04% |

The refitted XGBoost model uses 80 boosting rounds, depth 5 and learning rate 0.12. Training and evaluation took 10.47 seconds excluding dataset generation. `fault_model.joblib` is 247,862 bytes.

## Held-out measurements

| Metric | Result |
| --- | ---: |
| Accuracy | 96.24% |
| Balanced accuracy | 96.24% |
| Macro precision | 96.23% |
| Macro recall | 96.24% |
| Macro F1 | 96.20% |

The ICBHI score applies only to the respiratory task. Rows are actual labels, columns are predicted labels, and A–H follow the table above.

| Actual | A | B | C | D | E | F | G | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1495 | 1 | 0 | 0 | 0 | 0 | 54 | 153 |
| B | 4 | 1699 | 0 | 0 | 0 | 0 | 0 | 0 |
| C | 0 | 0 | 1703 | 0 | 0 | 0 | 0 | 0 |
| D | 0 | 0 | 0 | 1703 | 0 | 0 | 0 | 0 |
| E | 0 | 0 | 0 | 0 | 1703 | 0 | 0 | 0 |
| F | 0 | 0 | 0 | 0 | 0 | 1703 | 0 | 0 |
| G | 2 | 0 | 0 | 0 | 0 | 0 | 1700 | 1 |
| H | 242 | 0 | 0 | 0 | 0 | 0 | 55 | 1406 |

The model labelled 208 of 1,703 controls as faulty. It confused 242 sampling errors with controls. The simple deterministic signal-loss and stuck-signal classes are especially easy to separate. The audit reproduced every held-out prediction and confirmed zero overlap between patient partitions.

The run directory contains both validation models, `fault_metrics.json`, `fault_metrics.csv`, `split_manifest.csv` and `test_predictions.csv`. Windows Application Control prevented the optional decision tree, random forest and Isolation Forest fits. Anomaly output is unavailable for this run.
