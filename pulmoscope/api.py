from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .core.audio import assess_quality, bandpass_filter, process_audio, read_audio
from .core.dataset import dataset_fingerprint, import_zip, inspect_recording, validate_dataset, write_manifest
from .core.features import cached_features, extract_fault_features, extract_features
from .core.jobs import JobStore, start_training_process
from .core.training import load_registered_model

ROOT = Path(os.getenv("PULMOSCOPE_ROOT", Path(__file__).resolve().parents[1])).resolve()
DATA_ROOT = Path(os.getenv("PULMOSCOPE_DATA", ROOT / "data" / "icbhi")).resolve()
ARTIFACT_ROOT = Path(os.getenv("PULMOSCOPE_ARTIFACTS", ROOT / "artifacts")).resolve()
STATE_ROOT = Path(os.getenv("PULMOSCOPE_STATE", ROOT / "state")).resolve()
UPLOAD_LIMIT_BYTES = 12 * 1024**3
DB = JobStore(STATE_ROOT / "icbhi_research.sqlite3")
app = FastAPI(title="PulmoScope ICBHI Research", version="0.2.0",
              description="Offline respiratory sound and controlled audio-fault research using imported ICBHI ZIP data")
PROCESS_HANDLES: dict[str, Any] = {}
_DATASET_CACHE: dict[str, Any] = {"signature": None, "report": None}


def _dataset_signature() -> str:
    digest = hashlib.sha256(b"ICBHI-metadata-v2")
    if DATA_ROOT.exists():
        for path in sorted((p for p in DATA_ROOT.rglob("*") if p.is_file() and p.suffix.casefold() in {".wav", ".txt"}),
                           key=lambda p: p.as_posix().casefold()):
            stat_result = path.stat()
            digest.update(path.relative_to(DATA_ROOT).as_posix().encode())
            digest.update(f"{stat_result.st_size}:{stat_result.st_mtime_ns}".encode())
    return digest.hexdigest()


def _dataset_report(refresh: bool = False) -> dict:
    signature = _dataset_signature()
    if not refresh and _DATASET_CACHE["signature"] == signature and _DATASET_CACHE["report"] is not None:
        return _DATASET_CACHE["report"]
    cache_file = STATE_ROOT / "dataset_validation_cache.json"
    if not refresh and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("signature") == signature and isinstance(cached.get("report"), dict):
                _DATASET_CACHE.update({"signature": signature, "report": cached["report"]})
                return cached["report"]
        except (OSError, ValueError):
            pass
    report = validate_dataset(DATA_ROOT) if DATA_ROOT.exists() else {"recordings": 0, "cycles": 0, "errors": []}
    report["dataset_fingerprint"] = dataset_fingerprint(DATA_ROOT) if DATA_ROOT.exists() else None
    _DATASET_CACHE.update({"signature": signature, "report": report})
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({"signature": signature, "report": report}), encoding="utf-8")
    return _DATASET_CACHE["report"]


def _find_local_archives() -> list[Path]:
    """Search likely project data directories without traversing environments or generated outputs."""
    candidates: set[Path] = set()
    roots = [ROOT / "data", ROOT / "datasets", ROOT / "dataset"]
    for search_root in roots:
        if search_root.exists():
            candidates.update(path.resolve() for path in search_root.rglob("*.zip") if path.is_file())
    if ROOT.exists():
        candidates.update(path.resolve() for path in ROOT.glob("*.zip") if path.is_file())
    return sorted(candidates, key=lambda path: path.as_posix().casefold())


def _archive_records() -> list[dict[str, str]]:
    result = []
    for path in _find_local_archives():
        try:
            relative = path.relative_to(ROOT).as_posix()
        except ValueError:
            continue
        result.append({"archive_id": __import__("hashlib").sha256(relative.encode()).hexdigest()[:20],
                       "name": path.name, "relative_path": relative,
                       "size_bytes": path.stat().st_size})
    return result


def _get_local_archive(archive_id: str) -> Path:
    match = next((item for item in _archive_records() if item["archive_id"] == archive_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Local dataset ZIP not found; upload the authorized ICBHI archive")
    path = (ROOT / match["relative_path"]).resolve()
    if ROOT not in path.parents:
        raise HTTPException(status_code=400, detail="Archive path is outside the project")
    return path


def _recording_map() -> dict[str, dict]:
    report = _dataset_report()
    return {entry["recording_id"]: entry for entry in report["recording_manifest"]}


def _selected_recording(recording_id: str) -> dict:
    record = _recording_map().get(recording_id)
    if not record:
        raise HTTPException(status_code=404, detail="Recording ID is not in the imported dataset")
    path = Path(record["path"]).resolve()
    if DATA_ROOT not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="Recording path is unavailable")
    return record


def _respiratory_models() -> list[dict]:
    records = []
    if ARTIFACT_ROOT.exists():
        for meta_path in ARTIFACT_ROOT.glob("run-*/metadata.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                artifact = meta_path.with_name("model.npz" if meta.get("format") == "numpy-forest-v1" else "model.joblib")
                if not artifact.is_file():
                    continue
                records.append({"pipeline": "respiratory", "run_id": meta["run_id"],
                    "model": meta["selected_model"], "artifact": str(artifact.resolve()),
                    "created_at": meta["created_at"], "test_metrics": meta.get("test_metrics", {}),
                    "validation_results": meta.get("validation_results", []),
                    "unavailable_models": meta.get("unavailable_models", {}),
                    "model_size_bytes": meta.get("model_size_bytes"),
                    "training_duration_seconds": meta.get("training_duration_seconds"),
                    "split_source": meta.get("split_source")})
            except (OSError, ValueError, KeyError):
                continue
    return sorted(records, key=lambda item: item["created_at"], reverse=True)


def _fault_models() -> list[dict]:
    records = []
    if ARTIFACT_ROOT.exists():
        for metrics_path in ARTIFACT_ROOT.glob("fault_runs/*/fault_metrics.json"):
            try:
                meta = json.loads(metrics_path.read_text(encoding="utf-8"))
                model_path = metrics_path.with_name("fault_model.npz" if meta.get("format") == "numpy-forest-v1" else "fault_model.joblib")
                if not model_path.is_file():
                    continue
                records.append({"pipeline": "audio_fault", "run_id": metrics_path.parent.name,
                    "model": meta["selected_model"], "artifact": str(model_path.resolve()),
                    "created_at": str(meta.get("created_at", "")), "test_metrics": meta.get("test_metrics", {}),
                    "validation_results": meta.get("validation_results", []),
                    "unavailable_models": meta.get("unavailable_models", {}),
                    "training_duration_seconds": meta.get("training_seconds"),
                    "model_size_bytes": model_path.stat().st_size if model_path.exists() else None,
                    "notice": meta.get("notice", "Controlled audio transformations are simulated faults.")})
            except (OSError, ValueError, KeyError):
                continue
    return sorted(records, key=lambda item: item["created_at"], reverse=True)


def _all_models() -> list[dict]:
    return sorted(_respiratory_models() + _fault_models(), key=lambda item: item["created_at"], reverse=True)


def _extract_cycle(record: dict, cycle_index: int | None) -> tuple[np.ndarray, int, dict | None]:
    audio, sample_rate = sf.read(record["path"], dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float64).astype(np.float32)
    cycle = None
    if cycle_index is not None:
        cycles = record.get("cycles", [])
        if not 0 <= cycle_index < len(cycles):
            raise HTTPException(status_code=422, detail="cycle_index is outside this recording's annotations")
        cycle = cycles[cycle_index]
        start = max(0, int(cycle["start_s"] * sample_rate))
        end = min(len(mono), int(cycle["end_s"] * sample_rate))
        if end <= start:
            raise HTTPException(status_code=422, detail="Annotation cycle has invalid audio boundaries")
        mono = mono[start:end]
    return mono, int(sample_rate), cycle


@app.get("/health")
async def health() -> dict:
    report = await run_in_threadpool(_dataset_report)
    return {"status": "ok", "dataset_available": bool(report.get("recordings")),
            "dataset_recordings": report.get("recordings", 0), "annotated_cycles": report.get("cycles", 0),
            "registered_models": len(_all_models()), "service_time": time.time()}


@app.get("/api/dataset/archives")
async def local_dataset_archives() -> list[dict[str, Any]]:
    return _archive_records()


@app.get("/api/dataset")
async def dataset_exploration() -> dict:
    report = await run_in_threadpool(_dataset_report)
    if not report["recordings"]:
        return {**report, "available": False, "message": "No valid ICBHI WAV recordings have been imported. Upload the authorized ICBHI ZIP."}
    return {**report, "available": True}


@app.post("/api/dataset/validate")
async def revalidate_dataset() -> dict:
    report = await run_in_threadpool(_dataset_report, True)
    return {**report, "available": bool(report.get("recordings"))}


async def _save_upload(upload: UploadFile) -> Path:
    if not (upload.filename or "").lower().endswith(".zip"):
        raise HTTPException(status_code=415, detail="Upload an ICBHI dataset ZIP archive")
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix="pulmoscope-", suffix=".zip", dir=STATE_ROOT)
    target = Path(name)
    total = 0
    try:
        with os.fdopen(descriptor, "wb") as output:
            while chunk := await upload.read(8 * 1024 * 1024):
                total += len(chunk)
                if total > UPLOAD_LIMIT_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded ZIP exceeds 12 GiB request limit")
                output.write(chunk)
        if total == 0:
            raise HTTPException(status_code=422, detail="Uploaded ZIP is empty")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return target


async def _import_archive(zip_path: Path) -> dict:
    try:
        result = await run_in_threadpool(import_zip, zip_path, DATA_ROOT)
        signature = _dataset_signature()
        _DATASET_CACHE.update({"signature": signature, "report": result})
        STATE_ROOT.mkdir(parents=True, exist_ok=True)
        (STATE_ROOT / "dataset_validation_cache.json").write_text(
            json.dumps({"signature": signature, "report": result}), encoding="utf-8")
        return result
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"ICBHI ZIP validation/import failed: {exc}") from exc


@app.post("/api/dataset/import")
async def dataset_import(file: UploadFile = File(...)) -> dict:
    path = await _save_upload(file)
    try:
        return await _import_archive(path)
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/dataset/import-local")
async def import_local_archive(payload: dict) -> dict:
    archive_id = payload.get("archive_id")
    if not isinstance(archive_id, str):
        raise HTTPException(status_code=422, detail="archive_id is required")
    return await _import_archive(_get_local_archive(archive_id))


@app.post("/api/dataset/manifest")
async def dataset_manifest() -> dict:
    if not DATA_ROOT.exists():
        raise HTTPException(status_code=404, detail="Import the ICBHI ZIP first")
    target = STATE_ROOT / "manifests" / f"dataset-{int(time.time())}.json"
    return await run_in_threadpool(write_manifest, DATA_ROOT, target)


@app.get("/api/dataset/recordings")
async def list_recordings(annotated_only: bool = False) -> list[dict]:
    records = list(_recording_map().values())
    if annotated_only:
        records = [record for record in records if record["cycles"]]
    return [{key: record[key] for key in ("recording_id", "path", "patient_id", "recording_location",
             "acquisition_mode", "equipment_type", "sample_rate", "channels", "duration_s")}
            | {"cycle_count": len(record["cycles"]), "annotated": bool(record["cycles"])}
            for record in records]


@app.get("/api/dataset/recordings/{recording_id}")
async def recording_details(recording_id: str) -> dict:
    return _selected_recording(recording_id)


@app.get("/api/dataset/recordings/{recording_id}/audio")
async def recording_audio(recording_id: str) -> FileResponse:
    record = _selected_recording(recording_id)
    return FileResponse(record["path"], filename=Path(record["path"]).name, media_type="audio/wav")


@app.post("/api/preprocessing/run")
async def preprocess_recording(payload: dict) -> dict:
    record = _selected_recording(str(payload.get("recording_id", "")))
    low = float(payload.get("low_hz", 100)); high = float(payload.get("high_hz", 2000))
    target_sr = int(payload.get("target_sample_rate", 16000))
    cycle = None
    if payload.get("cycle_index") is not None:
        try:
            cycle = record["cycles"][int(payload["cycle_index"])]
        except (IndexError, ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="cycle_index is outside this recording's annotations") from exc
    try:
        raw, original_sr = await run_in_threadpool(read_audio, Path(record["path"]))
        original_mono = raw
        if cycle is not None:
            original_mono = raw[int(cycle["start_s"] * original_sr):int(cycle["end_s"] * original_sr)]
        processed_audio = await run_in_threadpool(read_audio, Path(record["path"]), target_sr)
        signal = processed_audio[0]
        if cycle is not None:
            start = int(cycle["start_s"] * processed_audio[1]); stop = int(cycle["end_s"] * processed_audio[1])
            signal = signal[start:stop]
        filtered = await run_in_threadpool(bandpass_filter, signal, processed_audio[1], low, high)
        quality = assess_quality(signal, processed_audio[1], source_sample_rate=original_sr)
        waveform = signal[::max(1, len(signal) // 3000)].astype(float).tolist()
        filtered_waveform = filtered[::max(1, len(filtered) // 3000)].astype(float).tolist()
        return {"recording_id": record["recording_id"], "patient_id": record["patient_id"],
            "cycle": cycle, "source_sample_rate": original_sr, "analysis_sample_rate": processed_audio[1],
            "duration_s": len(signal) / processed_audio[1], "peak_amplitude": float(np.max(np.abs(signal))) if len(signal) else 0.0,
            "rms_amplitude": float(np.sqrt(np.mean(signal.astype(np.float64) ** 2))) if len(signal) else 0.0,
            "quality": quality.to_dict(), "waveform": waveform, "filtered_waveform": filtered_waveform,
            "filtered_audio_wav_base64": base64.b64encode(_wav_bytes(filtered, processed_audio[1])).decode("ascii"),
            "original_audio_wav_base64": base64.b64encode(_wav_bytes(original_mono, original_sr)).decode("ascii")}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Preprocessing failed: {exc}") from exc


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(audio, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@app.post("/api/audio/analysis")
async def analyze_recording(payload: dict) -> dict:
    record = _selected_recording(str(payload.get("recording_id", "")))
    low = float(payload.get("low_hz", 100)); high = float(payload.get("high_hz", 2000))
    try:
        result = await run_in_threadpool(process_audio, Path(record["path"]), low, high)
        waveform = result["audio"][::max(1, len(result["audio"]) // 3000)]
        filtered = result["filtered"][::max(1, len(result["filtered"]) // 3000)]
        fft_stride = max(1, len(result["fft_frequencies"]) // 2500)
        stft = result["spectrogram_db"]
        time_stride = max(1, stft.shape[1] // 400)
        freq_stride = max(1, stft.shape[0] // 256)
        frequencies = result["frequencies"][::freq_stride]
        times = result["times"][::time_stride]
        stft_small = stft[::freq_stride, ::time_stride]
        import librosa
        audio = result["filtered"]
        mel = librosa.feature.melspectrogram(y=audio, sr=result["sample_rate"], n_fft=1024,
                                             hop_length=256, n_mels=64, fmin=50, fmax=2500)
        mfcc = librosa.feature.mfcc(y=audio, sr=result["sample_rate"], n_mfcc=20, n_mels=64,
                                   n_fft=1024, hop_length=256)
        return {"recording_id": record["recording_id"], "patient_id": record["patient_id"],
            "filename": Path(record["path"]).name, "source_sample_rate": result["original_sr"],
            "sample_rate": result["sample_rate"], "duration_s": result["duration_s"],
            "peak_amplitude": float(np.max(np.abs(result["original"]))) if result["original"].size else 0.0,
            "rms_amplitude": float(np.sqrt(np.mean(result["original"].astype(np.float64) ** 2))) if result["original"].size else 0.0,
            "quality": result["quality"], "waveform": waveform.astype(float).tolist(),
            "filtered_audio_wav_base64": base64.b64encode(_wav_bytes(audio, result["sample_rate"])).decode("ascii"),
            "filtered_waveform": filtered.astype(float).tolist(),
            "waveform_time_s": np.linspace(0, result["duration_s"], len(waveform)).tolist(),
            "fft_frequencies": result["fft_frequencies"][::fft_stride].astype(float).tolist(),
            "fft_amplitude": result["fft_amplitude"][::fft_stride].astype(float).tolist(),
            "spectrogram_times": times.astype(float).tolist(), "spectrogram_frequencies": frequencies.astype(float).tolist(),
            "spectrogram_db": stft_small.astype(float).tolist(),
            "mel_db": librosa.power_to_db(mel, ref=np.max)[:, ::max(1, mel.shape[1] // 400)].astype(float).tolist(),
            "mel_frequencies": librosa.mel_frequencies(n_mels=66, fmin=50, fmax=2500)[1:-1].astype(float).tolist(),
            "mfcc": mfcc[:, ::max(1, mfcc.shape[1] // 400)].astype(float).tolist(),
            "cycles": record["cycles"]}
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Audio analysis failed: {exc}") from exc


def _respiratory_input(record, cycle, target_sr=16000, band=(100, 2000)):
    # Match the training order, including resampling before the cycle crop.
    samples, rate = read_audio(record["path"], target_sr)
    if cycle is not None:
        samples = samples[int(cycle["start_s"] * rate):int(cycle["end_s"] * rate)]
    return bandpass_filter(samples, rate, *band), rate


@app.post("/api/features/extract")
async def feature_extraction(payload: dict) -> dict:
    record = _selected_recording(str(payload.get("recording_id", "")))
    audio, sample_rate, cycle = _extract_cycle(record, payload.get("cycle_index"))
    if len(audio) < 16:
        raise HTTPException(status_code=422, detail="Selected recording segment is too short for feature extraction")
    cache_dir = STATE_ROOT / "feature_cache"
    fault_features = await run_in_threadpool(extract_fault_features, audio, sample_rate)
    filtered, sr = await run_in_threadpool(_respiratory_input, record, cycle)
    respiratory_features = await run_in_threadpool(cached_features, filtered, sr, cache_dir)
    return {"recording_id": record["recording_id"], "patient_id": record["patient_id"],
            "respiratory_label": cycle["label"] if cycle else None,
            "fault_features_source": "raw audio before filtering or normalization",
            "respiratory_features": respiratory_features, "fault_features": fault_features}


@app.post("/api/respiratory/predict")
async def predict_respiratory(payload: dict) -> dict:
    record = _selected_recording(str(payload.get("recording_id", "")))
    if payload.get("cycle_index") is None:
        raise HTTPException(status_code=422, detail="Select an annotated respiratory cycle for classification")
    audio, sample_rate, cycle = _extract_cycle(record, int(payload["cycle_index"]))
    gate = assess_quality(audio, sample_rate)
    # Short cycles and original 4 kHz files are valid labelled inputs in this corpus.
    # Keep those flags visible. Block corrupt and unusable audio.
    advisory = {"sampling_rate_below_8000_hz", "duration_under_1_second"}
    if set(gate.reasons) - advisory:
        return {"status": "BLOCKED_ACQUISITION_QUALITY", "respiratory_prediction": None,
                "quality": gate.to_dict(), "recording_id": record["recording_id"], "cycle": cycle}
    selected_file = STATE_ROOT / "selected_models.json"
    selected_run = None
    if selected_file.is_file():
        try:
            selected_run = json.loads(selected_file.read_text(encoding="utf-8")).get("respiratory")
        except (OSError, ValueError):
            selected_run = None
    models = _respiratory_models()
    entry = next((item for item in models if item["run_id"] == selected_run), None) or (models[0] if models else None)
    if entry is None:
        return {"status": "NO_REGISTERED_MODEL", "respiratory_prediction": None,
                "quality": gate.to_dict(), "message": "No trained respiratory model is registered."}
    try:
        model, metadata = await run_in_threadpool(load_registered_model, entry["artifact"])
        target_sr = int(metadata.get("preprocessing_config", {}).get("target_sample_rate", 16000))
        band = metadata.get("preprocessing_config", {}).get("bandpass_hz", [100, 2000])
        filtered, sr = await run_in_threadpool(_respiratory_input, record, cycle, target_sr, band)
        config = metadata.get("feature_config", {})
        features = await run_in_threadpool(extract_features, filtered, sr, config)
        row = pd.DataFrame([{name: features[name] for name in metadata["feature_columns"]}])
        prediction = await run_in_threadpool(model.predict, row)
        probs = await run_in_threadpool(model.predict_proba, row) if hasattr(model, "predict_proba") else None
        result = {"status": "CLASSIFIED", "recording_id": record["recording_id"],
            "patient_id": record["patient_id"], "cycle": cycle, "respiratory_prediction": str(prediction[0]),
            "model_run_id": metadata["run_id"], "quality": gate.to_dict(),
            "class_probabilities": ({str(name): float(p) for name, p in zip(model.classes_, probs[0])}
                                     if probs is not None else None),
            "clinical_note": "Research output only; ICBHI acoustic labels do not diagnose asthma or severity."}
        DB.save_session(str(uuid.uuid4()), result)
        return result
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Prediction failed without substituting a normal label: {exc}") from exc


@app.post("/api/audio-fault/predict")
async def predict_audio_fault(payload: dict) -> dict:
    record = _selected_recording(str(payload.get("recording_id", "")))
    audio, sample_rate, cycle = _extract_cycle(record, payload.get("cycle_index"))
    selected_file = STATE_ROOT / "selected_models.json"
    selected_run = None
    if selected_file.is_file():
        try:
            selected_run = json.loads(selected_file.read_text(encoding="utf-8")).get("audio_fault")
        except (OSError, ValueError):
            selected_run = None
    models = _fault_models()
    entry = next((item for item in models if item["run_id"] == selected_run), None) or (models[0] if models else None)
    if entry is None:
        return {"status": "NO_REGISTERED_FAULT_MODEL", "fault_prediction": None}
    if Path(entry["artifact"]).suffix == ".npz":
        from .core.portable import PortableForest
        model = PortableForest(entry["artifact"])
        bundle = {"model": model, "feature_columns": model.feature_names_in_}
    else:
        bundle = joblib.load(entry["artifact"])
    features = extract_fault_features(audio, sample_rate)
    row = pd.DataFrame([{name: features[name] for name in bundle["feature_columns"]}])
    prediction = bundle["model"].predict(row)
    anomaly_path = Path(entry["artifact"]).with_name("isolation_forest.joblib")
    anomaly = joblib.load(anomaly_path) if anomaly_path.exists() else None
    unknown = None
    if anomaly:
        anomaly_features = pd.DataFrame([{name: features[name] for name in anomaly["feature_columns"]}])
        unknown = bool(anomaly["model"].predict(anomaly_features)[0] == -1)
    return {"status": "CLASSIFIED", "recording_id": record["recording_id"], "cycle": cycle,
            "respiratory_label": cycle["label"] if cycle else None,
            "model_run_id": entry["run_id"], "fault_prediction": str(prediction[0]), "unknown_audio_anomaly": unknown,
            "fault_source": "model trained on controlled transformations of ICBHI audio",
            "notice": "This is an audio-fault label, not a verified physical equipment fault."}


@app.post("/api/training/jobs")
async def submit_training(payload: dict) -> dict:
    if not DATA_ROOT.exists():
        raise HTTPException(status_code=400, detail="Import the complete ICBHI ZIP first")
    report = await run_in_threadpool(_dataset_report)
    if not report["recordings"] or not report["cycles"]:
        raise HTTPException(status_code=400, detail="Training requires imported WAV files with valid paired TXT cycles")
    pipeline = payload.get("pipeline", "respiratory")
    if pipeline not in {"respiratory", "audio_fault", "fault_generation"}:
        raise HTTPException(status_code=422, detail="pipeline must be respiratory, audio_fault, or fault_generation")
    annotated_patients = {record["patient_id"] for record in report["recording_manifest"] if record["cycles"]}
    if pipeline != "fault_generation" and len(annotated_patients) < 4:
        raise HTTPException(status_code=400, detail="At least four patients are required for patient-wise train/validation/test")
    if any(job["status"] in {"queued", "running"} for job in DB.list_jobs()):
        raise HTTPException(status_code=409, detail="A training job is already running")
    if pipeline == "respiratory":
        allowed = {"DummyClassifier", "LogisticRegression", "SVM_RBF", "RandomForest", "XGBoost", "CNN_Mel"}
        requested = payload.get("models", ["DummyClassifier", "LogisticRegression", "SVM_RBF", "RandomForest"])
        if not requested or not set(requested).issubset(allowed):
            raise HTTPException(status_code=422, detail="Select supported respiratory model names")
        options = {key: payload[key] for key in ("validation_fraction", "cv_folds", "models", "selected_features",
                   "selected_groups", "hyperparameters") if key in payload}
    elif pipeline == "audio_fault":
        options = {"cv_folds": int(payload.get("cv_folds", 3))}
    else:
        options = {}
    try:
        job_id, process = await run_in_threadpool(start_training_process, DB, str(DATA_ROOT),
                                                   str(ARTIFACT_ROOT), options, pipeline)
        PROCESS_HANDLES[job_id] = process
        return {"job_id": job_id, "pipeline": pipeline, "status": "queued"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not start training worker: {exc}") from exc


@app.get("/api/training/jobs")
async def list_training_jobs() -> list[dict]:
    jobs = DB.list_jobs()
    for job in jobs:
        job["payload"] = json.loads(job["payload"]) if job.get("payload") else {}
        job["result"] = json.loads(job["result"]) if job.get("result") else None
    return jobs


@app.get("/api/training/jobs/{job_id}")
async def training_job_status(job_id: str) -> dict:
    job = DB.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")
    job["payload"] = json.loads(job["payload"]) if job.get("payload") else {}
    job["result"] = json.loads(job["result"]) if job.get("result") else None
    log_path = ARTIFACT_ROOT / "jobs" / f"{job_id}.log"
    job["logs"] = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    return job


@app.get("/api/models")
async def list_models(pipeline: str | None = None) -> list[dict]:
    models = _all_models()
    return [item for item in models if pipeline is None or item["pipeline"] == pipeline]


@app.get("/api/models/metrics")
async def model_metrics(pipeline: str | None = None) -> list[dict]:
    return await list_models(pipeline)


@app.post("/api/models/select")
async def select_model(payload: dict) -> dict:
    pipeline = payload.get("pipeline", "respiratory")
    run_id = payload.get("run_id")
    if pipeline not in {"respiratory", "audio_fault"}:
        raise HTTPException(status_code=422, detail="Unknown model pipeline")
    match = next((item for item in _all_models() if item["pipeline"] == pipeline and item["run_id"] == run_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Trained model not found")
    target = STATE_ROOT / "selected_models.json"
    current = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    current[pipeline] = run_id
    target.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return {"selected": match}


@app.get("/api/models/{run_id}/download")
async def download_model(run_id: str):
    match = next((item for item in _all_models() if item["run_id"] == run_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Model run not found")
    artifact = Path(match["artifact"]).resolve()
    if ARTIFACT_ROOT not in artifact.parents or not artifact.is_file():
        raise HTTPException(status_code=404, detail="Model artifact unavailable")
    return FileResponse(artifact, filename=f"{run_id}-{match['pipeline']}{artifact.suffix}",
                        media_type="application/octet-stream")


@app.get("/api/sessions")
async def session_history() -> list[dict]:
    result = DB.sessions()
    for row in result:
        row["payload"] = json.loads(row["payload"])
    return result


@app.post("/api/reports")
async def generate_report(payload: dict | None = None) -> JSONResponse:
    data_report = await dataset_exploration()
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "scope": "ICBHI respiratory/audio-fault research", "dataset": data_report,
              "respiratory_models": _respiratory_models(), "audio_fault_models": _fault_models(),
              "sessions": await session_history(),
              "limitations": ["Not a clinical diagnosis", "Fault transformations are simulated audio faults"]}
    report_dir = STATE_ROOT / "reports"; report_dir.mkdir(parents=True, exist_ok=True)
    target = report_dir / f"report-{uuid.uuid4().hex[:10]}.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return JSONResponse({"path": str(target), "report": report})
