# PulmoScope ICBHI Research Platform

This Streamlit and FastAPI application analyzes annotated respiratory cycles and separately classifies controlled audio corruptions. It uses the [ICBHI 2017 respiratory sound database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge). See [implementation status](IMPLEMENTATION_STATUS.md) for measured results and limitations.

## Run locally

From the project root in PowerShell, use the existing Python environment. On a fresh checkout install the pinned dependencies first.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn pulmoscope.api:app --host 127.0.0.1 --port 8000
```

Start Streamlit in a second terminal.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open the [dashboard](http://127.0.0.1:8501) or [API documentation](http://127.0.0.1:8000/docs). Set `PULMOSCOPE_API_URL` if using a different API address. Model Comparison shows held-out metrics and confusion matrices for both tasks. Reports generates a local snapshot and displays the implementation reports.

## Data and feature exports

The completed local run already contains the original archive, imported dataset, features and trained models. The source distribution omits data, patient-level outputs, environments, state and trained artifacts.

For a fresh checkout, obtain the [official ZIP](https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip) or its [published Harvard mirror](https://doi.org/10.7910/DVN/HT6PKI). Place it under `data/ICBHI_final_database.zip`. Place `ICBHI_Challenge_diagnosis.txt` and `ICBHI_challenge_train_test.txt` from the challenge site in `data/icbhi/metadata/`. Import the ZIP once from ICBHI Dataset. Check the recorded hash and counts in [dataset validation](DATASET_VALIDATION_REPORT.md).

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m pulmoscope.core.export --workers 3
```

This writes `artifacts/respiratory_features.csv`, manifests and signal previews. In ML Pipeline start the respiratory job. For a new fault run, Audio Fault Classification can generate the separate transformed dataset and fit the independent classifiers. The fault feature CSV and model live in the corresponding `artifacts/fault_runs/` subdirectory. Ensure there is enough disk space for the separate FLAC files.

Respiratory training excludes diagnosis and identifiers. The published test patients stay together, including anyone also present in training. The controlled fault task uses a separate patient split. Both tasks select candidates using validation macro F1 and report held-out results. The model registry loads local artifacts only. Load joblib files only from trusted training runs.

## Verification and Colab

Run the integration checks from the root after both training jobs finish and the API is running. The model audit targets the recorded local run.

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe tests\verify_models.py
.\.venv\Scripts\python.exe tests\verify_dashboard.py
```

If local tree estimators are blocked, open [PulmoScope_Colab.ipynb](PulmoScope_Colab.ipynb) in an authorized Colab runtime. Supply the two feature CSVs when prompted. They include patient codes. The notebook checks model export parity and produces a ZIP with new run directories. Extract your own generated archive at the project root and select the new models in Model Comparison. The NumPy inference adapter does not require the scikit-learn tree extensions.

The [respiratory report](ML_EVALUATION_REPORT.md) and [audio fault report](FAULT_DETECTION_REPORT.md) explain the limits of these research results. Respiratory sound labels cannot establish an asthma diagnosis or clinical severity.
