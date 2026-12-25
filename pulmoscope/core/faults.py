from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import soundfile as sf

from .dataset import dataset_fingerprint, inspect_recording
from .features import extract_fault_features

FAULT_NAMES = ("NO_INJECTED_FAULT", "AUDIO_NOISE", "AUDIO_CLIPPING", "SIGNAL_LOSS",
               "STUCK_SIGNAL", "AUDIO_DROPOUT", "WEAK_SIGNAL", "SAMPLING_ERROR")


def _seed(patient_id: str, recording_id: str, cycle_index: int, fault: str) -> int:
    data = f"{patient_id}|{recording_id}|{cycle_index}|{fault}|42".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "little")


def inject_audio_fault(audio: np.ndarray, sample_rate: int, fault: str,
                       seed: int = 42, severity: str = "moderate") -> tuple[np.ndarray, dict[str, Any]]:
    """Create a controlled audio acquisition corruption, not a physical-device fault."""
    x = np.asarray(audio, dtype=np.float32).copy()
    if x.ndim != 1 or x.size < 1 or sample_rate <= 0:
        raise ValueError("Expected non-empty mono samples and a positive sample rate")
    levels = {"mild": 0.5, "moderate": 1.0, "severe": 1.5}
    if severity not in levels:
        raise ValueError(f"Unknown fault severity: {severity}")
    level = levels[severity]
    rng = np.random.default_rng(seed)
    params: dict[str, Any] = {"severity": severity, "seed": seed}
    if fault == "NO_INJECTED_FAULT":
        result = x
    elif fault == "AUDIO_NOISE":
        base_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        std = max(base_rms * 0.35 * level, 0.002 * level)
        params["noise_std"] = std
        result = x + rng.normal(0, std, x.size).astype(np.float32)
    elif fault == "AUDIO_CLIPPING":
        threshold = max(0.01, 0.8 / (1.0 + 0.75 * level))
        params["clip_threshold"] = threshold
        gain = max(2.0 + 4.0 * level, threshold / max(float(np.quantile(np.abs(x), .95)), 1e-7))
        params["gain"] = gain
        result = np.clip(x * gain, -threshold, threshold).astype(np.float32)
    elif fault == "SIGNAL_LOSS":
        params["loss_fraction"] = 1.0
        result = np.zeros_like(x)
    elif fault == "STUCK_SIGNAL":
        # Freeze a non-zero source value so the label differs from total signal loss.
        params["stuck_value"] = float(x[np.argmax(np.abs(x))])
        result = np.full_like(x, params["stuck_value"])
    elif fault == "AUDIO_DROPOUT":
        result = x.copy()
        block = max(1, int(round(sample_rate * 0.08 * level)))
        interval = block * 4
        for start in range(block, len(result), interval):
            result[start:min(start + block, len(result))] = 0
        params.update({"dropout_block_samples": block, "dropout_interval_samples": interval})
    elif fault == "WEAK_SIGNAL":
        gain = 0.03 / level
        params["gain"] = gain
        result = (x * gain).astype(np.float32)
    elif fault == "SAMPLING_ERROR":
        if len(x) < 4:
            result = x
            params["note"] = "too_short_to_resample"
        else:
            down_factor = 2 if level < 1.25 else 4
            downsampled = x[::down_factor]
            result = np.interp(np.linspace(0, len(downsampled) - 1, len(x)),
                               np.arange(len(downsampled)), downsampled).astype(np.float32)
            params["downsample_factor"] = down_factor
    else:
        raise ValueError(f"Unknown audio fault label: {fault}")
    return result.astype(np.float32, copy=False), params


def _transform_recording(item, *, destination: Path):
    recording, limit = item
    audio, sr = sf.read(recording.path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
    directory = destination / recording.patient_id / recording.recording_id
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, cycle in enumerate(recording.cycles[:limit]):
        original = mono[int(cycle.start_s * sr):int(cycle.end_s * sr)]
        for name in FAULT_NAMES:
            seed = _seed(recording.patient_id, recording.recording_id, index, name)
            samples, params = inject_audio_fault(original, sr, name, seed)
            path = directory / f"cycle-{index:04d}_{name}.flac"
            # Features must reproduce from the quantized file, even for very weak signals.
            sf.write(path, samples, sr, format="FLAC", subtype="PCM_16", compression_level=0.15)
            saved, rate = sf.read(path, dtype="float32")
            if len(saved) != len(original) or rate != sr:
                raise ValueError(f"Invalid FLAC round trip for {path}")
            rows.append({**extract_fault_features(saved, sr), "patient_id": recording.patient_id,
                "recording_id": recording.recording_id, "respiratory_label": cycle.label,
                "fault_label": name, "fault_severity": "none" if name == FAULT_NAMES[0] else "moderate",
                "transformation_parameters": json.dumps(params, sort_keys=True),
                "is_synthetic": name != FAULT_NAMES[0], "original_audio_path": recording.path,
                "transformed_audio_path": str(path), "cycle_index": index, "start_s": cycle.start_s,
                "end_s": cycle.end_s, "sample_rate": sr})
    return rows


def generate_fault_dataset(dataset_root: str | Path, output_root: str | Path,
                           progress: Callable[[int, int, str], None] | None = None,
                           max_cycles: int | None = None, *, workers: int = 1) -> dict[str, Any]:
    """Export one control and seven controlled transformations per real annotated cycle."""
    source, output = Path(dataset_root).resolve(), Path(output_root).resolve()
    audio_root = output / "transformed_audio"
    audio_root.mkdir(parents=True, exist_ok=True)
    tasks, total = [], 0
    for wav in sorted(source.rglob("*.wav")):
        record = inspect_recording(wav, source)
        count = len(record.cycles)
        if max_cycles is not None:
            count = min(count, max_cycles - total)
        if count:
            tasks.append((record, count))
            total += count
        if total == max_cycles:
            break
    if not total:
        raise ValueError("No valid annotated respiratory cycles found in the imported ICBHI ZIP")
    transform = partial(_transform_recording, destination=audio_root)
    rows = []
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        for batch in (pool.map if pool else map)(transform, tasks):
            rows.extend(batch)
            if progress:
                done = len(rows) // len(FAULT_NAMES)
                progress(done, total, f"Generated fault samples from {done}/{total} annotated cycles")
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    frame = pd.DataFrame(rows)
    if len(frame) != total * len(FAULT_NAMES):
        raise RuntimeError("Incomplete controlled dataset")
    data_path = output / "fault_dataset.csv"
    frame.to_csv(data_path, index=False)
    frame.drop(columns=["original_audio_path", "transformed_audio_path", "transformation_parameters"]).to_csv(
        output / "fault_features.csv", index=False)
    metadata = {"source_dataset": str(source), "annotated_cycles_requested": total,
                "annotated_cycles_processed": total, "fault_samples": len(frame),
                "dataset_fingerprint": dataset_fingerprint(source),
                "fault_labels": frame["fault_label"].value_counts().to_dict(),
                "patients": sorted(frame["patient_id"].unique().tolist()),
                "dataset_csv": str(data_path), "transformed_audio_directory": str(audio_root),
                "feature_source": "decoded raw PCM16 FLAC at original sample rate",
                "notice": "Controlled audio corruption cannot establish equipment faults."}
    (output / "fault_dataset_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _classification_metrics(model: Any, x: pd.DataFrame, y: pd.Series, labels: list[str]) -> dict[str, Any]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_score, recall_score)
    prediction = model.predict(x)
    matrix = confusion_matrix(y, prediction, labels=labels)
    class_stats = {}
    for i, label in enumerate(labels):
        tp = int(matrix[i, i]); fn = int(matrix[i].sum() - tp)
        fp = int(matrix[:, i].sum() - tp); tn = int(matrix.sum() - tp - fn - fp)
        class_stats[label] = {"sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                              "specificity": tn / (tn + fp) if tn + fp else 0.0}
    return {"accuracy": float(accuracy_score(y, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
            "macro_precision": float(precision_score(y, prediction, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, prediction, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
            "confusion_matrix": matrix.tolist(), "classes": labels, "per_class": class_stats}


def train_fault_models(dataset_csv: str | Path, output_dir: str | Path, *, random_state: int = 42,
                       cv_folds: int = 3,
                       progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score
    from sklearn.model_selection import GroupKFold, GridSearchCV, GroupShuffleSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    frame = pd.read_csv(dataset_csv)
    required = {"fault_label", "patient_id", "respiratory_label", "is_synthetic"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Fault dataset is missing columns: {sorted(required - set(frame.columns))}")
    frame = frame[frame["fault_label"].isin(FAULT_NAMES)].copy()
    if frame["patient_id"].nunique() < 4:
        raise ValueError("At least four distinct patients are required for grouped train/validation/test")
    labels = list(FAULT_NAMES)
    feature_columns = [column for column in frame if column.startswith("fault_") and
                       column not in {"fault_label", "fault_severity"} and pd.api.types.is_numeric_dtype(frame[column])]
    if not feature_columns:
        raise ValueError("No numeric raw-audio fault features in generated dataset")
    x = frame[feature_columns]
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Invalid fault descriptors")
    y = frame["fault_label"].astype(str)
    groups = frame["patient_id"].astype(str)
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_validation, test = next(outer.split(x, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=random_state + 1)
    train_local, validation_local = next(inner.split(x.iloc[train_validation], y.iloc[train_validation],
                                                    groups.iloc[train_validation]))
    train = train_validation[train_local]
    validation = train_validation[validation_local]
    group_count = len(groups.iloc[train].unique())
    folds = min(max(2, cv_folds), group_count)
    cv = GroupKFold(n_splits=folds)
    candidates = {
        "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=random_state),
                               {"classifier__C": [0.5, 4.0]}),
    }
    unavailable_models = {}
    try:
        from sklearn.ensemble import IsolationForest, RandomForestClassifier
        from sklearn.tree import DecisionTreeClassifier
        candidates["DecisionTree"] = (DecisionTreeClassifier(random_state=random_state),
                                      {"classifier__max_depth": [8, 16]})
        candidates["RandomForest"] = (RandomForestClassifier(n_estimators=120, n_jobs=2,
            random_state=random_state), {"classifier__max_depth": [12, 24]})
    except (ImportError, OSError) as exc:
        IsolationForest = None
        for name in ("DecisionTree", "RandomForest", "IsolationForest"):
            unavailable_models[name] = str(exc)
    try:
        from xgboost import XGBClassifier
        candidates["XGBoost"] = (XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.12, tree_method="hist",
            objective="multi:softprob", eval_metric="mlogloss", n_jobs=3, random_state=random_state),
            {"classifier__max_depth": [3, 5]})
    except Exception as exc:
        unavailable_models["XGBoost"] = f"XGBoost cannot be loaded in this environment: {exc}"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    validation_results: list[dict[str, Any]] = []
    fitted: dict[str, tuple[Pipeline, dict[str, Any]]] = {}
    started = time.perf_counter()
    train_groups = groups.iloc[train]
    for index, (name, (estimator, parameters)) in enumerate(candidates.items(), 1):
        if progress:
            progress(index - 1, len(candidates) + 1, f"Grouped CV for fault model {name}")
        pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])
        search = GridSearchCV(pipeline, parameters, scoring="f1_macro", cv=cv, n_jobs=1, refit=True,
                              error_score="raise")
        model_started = time.perf_counter()
        validation_y = y.iloc[train]
        encoder = None
        if name == "XGBoost":
            from sklearn.preprocessing import LabelEncoder
            encoder = LabelEncoder().fit(validation_y)
            validation_y = encoder.transform(validation_y)
        search.fit(x.iloc[train], validation_y, groups=train_groups)
        fit_seconds = time.perf_counter() - model_started
        validation_model = search.best_estimator_
        if encoder is not None:
            from .xgb_wrapper import DecodedLabelModel
            validation_model = DecodedLabelModel(validation_model, encoder)
        joblib.dump(validation_model, output / f"validation-{name}.joblib", compress=3)
        validation_metrics = _classification_metrics(validation_model, x.iloc[validation], y.iloc[validation], labels)
        validation_results.append({"model": name, "validation": validation_metrics,
                                   "grouped_cv_macro_f1": float(search.best_score_),
                                   "best_parameters": search.best_params_, "fit_seconds": fit_seconds})
        fitted[name] = (search.best_estimator_, search.best_params_)
    selected = max(validation_results, key=lambda result: result["validation"]["macro_f1"])["model"]
    combined = np.concatenate([train, validation])
    estimator, parameters = candidates[selected]
    final_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", estimator)])
    best_parameters = fitted[selected][1]
    final_model: Any = final_pipeline.set_params(**best_parameters)
    train_and_validation_y = y.iloc[combined]
    if selected == "XGBoost":
        from sklearn.preprocessing import LabelEncoder
        from .xgb_wrapper import DecodedLabelModel
        final_encoder = LabelEncoder().fit(train_and_validation_y)
        final_model.fit(x.iloc[combined], final_encoder.transform(train_and_validation_y))
        model = DecodedLabelModel(final_model, final_encoder)
    else:
        model = final_model.fit(x.iloc[combined], train_and_validation_y)
    inference_start = time.perf_counter()
    test_metrics = _classification_metrics(model, x.iloc[test], y.iloc[test], labels)
    inference_seconds = time.perf_counter() - inference_start
    frame.iloc[test][["recording_id", "patient_id", "cycle_index", "fault_label"]].assign(
        prediction=model.predict(x.iloc[test])).to_csv(output / "test_predictions.csv", index=False)
    partitions = np.full(len(frame), "test", dtype=object)
    partitions[train], partitions[validation] = "train", "validation"
    frame[["patient_id", "recording_id", "cycle_index", "fault_label"]].assign(
        partition=partitions).to_csv(output / "split_manifest.csv", index=False)
    joblib.dump({"model": model, "feature_columns": feature_columns, "labels": labels,
                 "domain": "audio_fault", "training_data_is_synthetic": bool(frame["is_synthetic"].any())},
                output / "fault_model.joblib", compress=3)
    isolation_metrics = None
    if IsolationForest is not None:
        anomaly = Pipeline([("scaler", StandardScaler()),
                            ("isolation_forest", IsolationForest(contamination="auto", random_state=random_state))])
        anomaly.fit(x.iloc[combined][y.iloc[combined] == "NO_INJECTED_FAULT"])
        joblib.dump({"model": anomaly, "feature_columns": feature_columns}, output / "isolation_forest.joblib", compress=3)
        anomaly_prediction = anomaly.predict(x.iloc[test]) == -1
        anomaly_truth = y.iloc[test].to_numpy() != "NO_INJECTED_FAULT"
        anomaly_matrix = confusion_matrix(anomaly_truth, anomaly_prediction, labels=[False, True])
        isolation_metrics = {"accuracy": float(accuracy_score(anomaly_truth, anomaly_prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(anomaly_truth, anomaly_prediction)),
            "precision": float(precision_score(anomaly_truth, anomaly_prediction, zero_division=0)),
            "recall": float(recall_score(anomaly_truth, anomaly_prediction, zero_division=0)),
            "confusion_matrix_labels": ["NO_INJECTED_FAULT", "INJECTED_AUDIO_FAULT"],
            "confusion_matrix": anomaly_matrix.tolist()}
    report = {"pipeline": "audio_fault", "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_model": selected, "validation_results": validation_results,
        "test_metrics": test_metrics, "training_seconds": time.perf_counter() - started,
        "isolation_forest_test_metrics": isolation_metrics,
        "unavailable_models": unavailable_models,
        "inference_seconds_test_batch": inference_seconds,
        "inference_ms_per_sample": inference_seconds * 1000 / max(len(test), 1),
        "patient_partitions": {"train": sorted(groups.iloc[train].unique()),
                               "validation": sorted(groups.iloc[validation].unique()),
                               "test": sorted(groups.iloc[test].unique())},
        "feature_columns": feature_columns, "dataset_rows": len(frame), "test_rows": len(test),
        "training_rows": len(train), "validation_rows": len(validation), "random_state": random_state,
        "is_synthetic_data": True,
        "notice": "Controlled audio transformations simulate recording/acquisition faults; they do not verify physical equipment faults."}
    (output / "fault_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.json_normalize(report, sep="_").to_csv(output / "fault_metrics.csv", index=False)
    if progress:
        progress(len(candidates) + 1, len(candidates) + 1, "Audio fault training and held-out evaluation complete")
    return report


