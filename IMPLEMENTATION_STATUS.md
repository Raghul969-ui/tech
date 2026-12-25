# PulmoScope implementation status

Local run and verification on 25 December 2026 in the existing Streamlit and FastAPI application.

## Measured outcomes

| Task | Winner | Held-out rows | Accuracy | Macro precision | Macro recall | Macro F1 | ICBHI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Respiratory sounds | RBF SVM | 2,873 | 47.86% | 34.01% | 34.75% | 33.92% | 46.71% |
| Controlled audio faults | XGBoost | 13,624 | 96.24% | 96.23% | 96.24% | 96.20% | N/A |

The respiratory model's main weakness is low recall for wheeze and combined findings. Its accuracy is below the fraction of normal cycles. The fault task measures deliberately injected signal changes. Neither result supports clinical decisions.

- [Dataset validation](DATASET_VALIDATION_REPORT.md) covers the 1,978,998,275-byte ZIP, 920 original recording pairs, 126 patients, 6,898 labelled cycles, metadata join and certificate limitation.
- [Respiratory evaluation](ML_EVALUATION_REPORT.md) covers the four candidates, corrected patient split, confusion matrix, score and limitations.
- [Fault evaluation](FAULT_DETECTION_REPORT.md) covers 55,184 checked FLACs, independent models and the eight-class confusion matrix.

## Local execution and storage

The ZIP and original WAV/TXT files are under `data/`. The two feature tables are `artifacts/respiratory_features.csv` and `artifacts/fault_runs/icbhi-2017/fault_features.csv`. All 920 signal previews are under `artifacts/signals/`. The 55,184 FLAC files are accessible through the `transformed_audio` directory junction under the fault run. Its storage is on drive D under `PulmoScope-ICBHI/transformed_audio` because of limited C drive space. Both final models and all fitted validation candidates are stored separately from the raw inputs.

The official list assigns two patients to both groups. All recordings for those patients were held out for respiratory evaluation. The independent fault run used a separate patient-group split. No patient appeared in more than one partition within either task.

## Windows native-library findings

The project environment uses Python 3.14.4, scikit-learn 1.10.0 and XGBoost 3.5.0. Windows Code Integrity event 3077 recorded earlier blocks on `_weight_vector` and `xgboost.dll`. During this run the logistic, SVM and XGBoost estimators loaded and fitted real data. The ensemble import still failed at `sklearn.decomposition._online_lda_fast`. The Windows event reported a signing level or policy violation. No changes were made to Windows policy, DLLs or trust stores.

The worker records unavailable estimators and continues with those it can load. The local runs omitted Random Forest, Decision Tree and Isolation Forest where applicable. Anomaly detection consequently returns null. `PulmoScope_Colab.ipynb` trains independent random forests and exports NumPy arrays plus JSON for the local registry. Its Python cells compiled. A hosted Colab execution was not performed and no forest metrics are claimed.

## Verification

- Five focused pytest checks passed for label mapping, annotation and filename parsing, challenge scoring and ZIP safeguards.
- `tests/verify_models.py` checked every signal archive and every FLAC path, recomputed the dataset fingerprint, confirmed patient isolation and reproduced all 16,497 held-out predictions from saved models. It independently checked the confusion matrices, accuracy, macro precision, recall, F1 and respiratory ICBHI score. Results are in `artifacts/audit.json`.
- FastAPI health reported 920 recordings, 6,898 cycles and two registered models. Streamlit AppTest exercised the ten pages below against that running service. Results are in `artifacts/dashboard_verification.json`. All 670 respiratory feature values matched the offline table for one cycle at each original sample rate. Both API downloads matched the corresponding persisted model byte for byte. These were programmatic checks. Browser audio playback and seek synchronization were not manually tested.

| Page | Checked with the imported dataset |
| --- | --- |
| Analyzer | Six plots, source WAV, filtered audio and annotations |
| ICBHI Dataset | Recording, patient and cycle totals, class chart and metadata |
| Data Preprocessing | Processed an imported WAV and rendered audio and traces |
| Feature Engineering | Extracted respiratory and raw fault feature tables |
| ML Pipeline | Loaded dataset status, training controls and persisted job history |
| Respiratory Classification | Executed the registered SVM and displayed its output |
| Audio Fault Classification | Executed the registered fault model on an original cycle |
| Model Comparison | Displayed both held-out metric tables and labelled confusion matrices |
| Asthma-related Respiratory Analysis | Displayed annotated cycles and measured frequency descriptors |
| Reports | Generated a JSON snapshot from the live dataset, models and session history |

The application stays within the existing respiratory acoustics and controlled audio-corruption scope. No hardware or device communication was added.
