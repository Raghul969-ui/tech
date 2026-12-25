from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

from .audio import bandpass_filter, read_audio
from .dataset import CLASS_NAMES, inspect_recording
from .features import cached_features

LOGGER = logging.getLogger("pulmoscope.training")
RANDOM_STATE = 42


def collect_cycles(dataset_root: str | Path, *, cache_dir: str | Path,
                   selected_features: list[str] | None = None,
                   selected_groups: list[str] | None = None,
                   target_sample_rate: int = 16_000,
                   bandpass_hz: tuple[float, float] = (100, 2000),
                   feature_config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[dict]]:
    rows, labels, groups, manifest = [], [], [], []
    for wav in sorted(Path(dataset_root).rglob("*.wav")):
        recording = inspect_recording(wav)
        if not recording.cycles:
            continue
        audio, sr = read_audio(wav, target_sr=target_sample_rate)
        for index, cycle in enumerate(recording.cycles):
            start = max(0, int(cycle.start_s * sr))
            stop = min(len(audio), int(cycle.end_s * sr))
            segment = audio[start:stop]
            if stop <= start or len(segment) < 16:
                LOGGER.warning("Skipping invalid short cycle %s #%d", wav, index)
                continue
            segment = bandpass_filter(segment, sr, bandpass_hz[0], bandpass_hz[1], zero_phase=True)
            features = cached_features(segment, sr, cache_dir, feature_config)
            rows.append(features)
            labels.append(cycle.label)
            groups.append(recording.patient_id)
            manifest.append({"recording_path": str(wav.resolve()), "patient_id": recording.patient_id,
                             "cycle_index": index, "start_s": cycle.start_s, "end_s": cycle.end_s,
                             "crackles": cycle.crackles, "wheezes": cycle.wheezes,
                             "respiratory_label": cycle.label})
    if not rows:
        raise ValueError("No valid annotated respiratory cycles found in the selected dataset")
    frame = pd.DataFrame(rows)
    if selected_features:
        missing = sorted(set(selected_features) - set(frame.columns))
        if missing:
            raise ValueError(f"Requested features not available: {missing}")
        frame = frame[selected_features]
    if selected_groups:
        prefixes = {
            "MFCC": ("mfcc_",), "Delta MFCC": ("delta_mfcc_", "delta2_mfcc_"),
            "Acoustic summaries": ("rms_", "zcr_", "waveform_", "fft_", "spectral_centroid_", "spectral_bandwidth_",
                                   "spectral_rolloff_", "spectral_flatness_", "spectral_entropy_"),
            "Frequency-band energy": ("band_energy_",), "Mel summary": ("mel_",),
            "Duration": ("duration_s",),
        }
        unknown = sorted(set(selected_groups) - set(prefixes))
        if unknown:
            raise ValueError(f"Unknown feature groups: {unknown}")
        selected = [name for name in frame.columns if any(name.startswith(prefix)
                    for group in selected_groups for prefix in prefixes[group])]
        if not selected:
            raise ValueError("Selected feature groups produced no features")
        frame = frame[selected]
    return frame, np.asarray(labels), np.asarray(groups), manifest


def _official_patient_split(dataset_root: str | Path, patient_ids: np.ndarray) -> tuple[set[str], set[str]] | None:
    """Read common ICBHI train/test manifest text formats when shipped with the dataset."""
    from .dataset import parse_filename
    root = Path(dataset_root)
    manifests = [path for path in root.rglob("*.txt")
                 if "train" in path.stem.lower() and "test" in path.stem.lower()]
    for path in manifests:
        train_patients: set[str] = set()
        test_patients: set[str] = set()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        for line in lines:
            fields = line.strip().replace(",", " ").split()
            if len(fields) < 2:
                continue
            split = next((field.lower() for field in fields if field.lower() in
                          {"train", "training", "test", "testing"}), None)
            if split is None:
                continue
            recording_field = next((field for field in fields if "_" in Path(field).stem), None)
            try:
                patient = parse_filename(recording_field)[0] if recording_field else next(
                    field for field in fields if field.isdigit())
            except (ValueError, StopIteration):
                continue
            (test_patients if split.startswith("test") else train_patients).add(patient)
        if train_patients and test_patients:
            known = set(patient_ids.tolist())
            if known <= (train_patients | test_patients):
                # All recordings of a person with ANY official test entry stay held out.
                return known - test_patients, test_patients & known
    return None


def _icbhi_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """ICBHI challenge sensitivity over correctly classified abnormal cycles and normal specificity."""
    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    abnormal = truth != "NORMAL"
    normal = ~abnormal
    sensitivity = float(np.mean(prediction[abnormal] == truth[abnormal])) if np.any(abnormal) else 0.0
    specificity = float(np.mean(prediction[normal] == "NORMAL")) if np.any(normal) else 0.0
    return sensitivity, specificity, (sensitivity + specificity) / 2


def evaluate_model(model: Pipeline, x: pd.DataFrame, y: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_score, recall_score, roc_auc_score)
    prediction = model.predict(x)
    classes = list(CLASS_NAMES)
    cm = confusion_matrix(y, prediction, labels=classes)
    per_class: dict[str, dict[str, float]] = {}
    for i, label in enumerate(classes):
        tp = int(cm[i, i]); fn = int(cm[i, :].sum() - tp); fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_class[str(label)] = {"sensitivity": tp / (tp + fn) if tp + fn else 0.0,
                                 "specificity": tn / (tn + fp) if tn + fp else 0.0}
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "macro_precision": float(precision_score(y, prediction, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, prediction, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "classes": classes, "confusion_matrix": cm.tolist(), "per_class": per_class,
    }
    metrics["icbhi_sensitivity"], metrics["icbhi_specificity"], metrics["icbhi_score"] = _icbhi_metrics(y, prediction)
    if hasattr(model, "predict_proba") and len(classes) > 1:
        try:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y, classes=model.classes_)
            metrics["roc_auc_macro_ovr"] = float(roc_auc_score(y_bin, model.predict_proba(x),
                                                              average="macro", multi_class="ovr"))
        except ValueError:
            metrics["roc_auc_macro_ovr"] = None
    else:
        metrics["roc_auc_macro_ovr"] = None
    return metrics


def _pipeline(estimator: Any, scale: bool = True) -> Pipeline:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    steps: list[tuple[str, Any]] = []
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def train_respiratory(dataset_root: str | Path, artifact_root: str | Path,
                      cache_dir: str | Path | None = None, *,
                      validation_fraction: float | None = None, cv_folds: int | None = None,
                      models: list[str] | None = None, selected_features: list[str] | None = None,
                      selected_groups: list[str] | None = None,
                      hyperparameters: dict[str, Any] | None = None,
                      progress: Any = None) -> dict[str, Any]:
    """Patient-disjoint train/validation/test, CV/tuning on training patients only."""
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
    from sklearn.svm import SVC
    import yaml

    config_path = Path(__file__).resolve().parents[2] / "configs" / "training.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    config = config or {}
    split_config = config.get("split", {})
    preprocessing_config = config.get("preprocessing", {})
    feature_settings = config.get("features", {})
    seed = int(config.get("seed", RANDOM_STATE))
    validation_fraction = float(validation_fraction if validation_fraction is not None
                                else split_config.get("validation_fraction", 0.2))
    cv_folds = int(cv_folds if cv_folds is not None else split_config.get("cv_folds", 3))
    test_fraction = float(split_config.get("test_fraction", 0.2))
    target_sample_rate = int(preprocessing_config.get("target_sample_rate", 16_000))
    bandpass_hz = tuple(preprocessing_config.get("bandpass_hz", [100, 2000]))
    feature_config = {"sample_rate": target_sample_rate,
                      "n_mfcc": int(feature_settings.get("n_mfcc", 20)),
                      "n_mels": int(feature_settings.get("n_mels", 64))}
    started = time.perf_counter()
    run_id = f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    root = Path(artifact_root); run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir or (root / "feature_cache"))
    export_info = root / "feature_manifest.json"
    csv_path = root / "respiratory_features.csv"
    from .dataset import dataset_fingerprint
    fingerprint = dataset_fingerprint(dataset_root)
    info = json.loads(export_info.read_text()) if export_info.is_file() else {}
    if selected_groups and set(selected_groups) == {"MFCC", "Delta MFCC", "Acoustic summaries",
                                                     "Frequency-band energy", "Mel summary", "Duration"}:
        selected_groups = None
    if (csv_path.is_file() and info.get("dataset_fingerprint") == fingerprint
            and info.get("version") == "features-v2" and not selected_features
            and not selected_groups and feature_config == {"sample_rate": 16000, "n_mfcc": 20, "n_mels": 64}
            and bandpass_hz == (100, 2000)):
        data = pd.read_csv(csv_path, dtype={"patient_id": str, "recording_id": str})
        if len(data) != info["cycles"] or data.duplicated(["recording_id", "cycle_index"]).any():
            raise ValueError("Incomplete or duplicate cycle export")
        frame = data[info["feature_columns"]]
        labels, groups = data.respiratory_label.to_numpy(), data.patient_id.to_numpy()
        manifest = data.drop(columns=info["feature_columns"]).to_dict(orient="records")
    else:
        frame, labels, groups, manifest = collect_cycles(dataset_root, cache_dir=cache,
            selected_features=selected_features, selected_groups=selected_groups,
            target_sample_rate=target_sample_rate, bandpass_hz=bandpass_hz,
            feature_config=feature_config)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Invalid respiratory descriptors")
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError("At least three distinct patients are required for patient-wise train/validation/test")
    # Prefer an explicitly included official challenge split, otherwise create a deterministic group split.
    official = _official_patient_split(dataset_root, groups)
    if official:
        official_train, official_test = official
        train_val_idx = np.flatnonzero(np.isin(groups, list(official_train)))
        test_idx = np.flatnonzero(np.isin(groups, list(official_test)))
        split_source = "official_icbhi_test_patients_held_out_in_full"
        if len(np.unique(groups[train_val_idx])) < 2 or len(test_idx) == 0:
            raise ValueError("Official ICBHI split does not leave enough patients for grouped train/validation")
    else:
        outer = GroupShuffleSplit(n_splits=1, test_size=max(0.2, test_fraction), random_state=seed)
        train_val_idx, test_idx = next(outer.split(frame, labels, groups))
        split_source = "deterministic_patient_group_split"
    train_val_groups = groups[train_val_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed + 1)
    train_relative, val_relative = next(inner.split(frame.iloc[train_val_idx], labels[train_val_idx], train_val_groups))
    train_idx, val_idx = train_val_idx[train_relative], train_val_idx[val_relative]
    # Extremely small datasets can leave a class absent from train; report instead of silently relabeling.
    if len(np.unique(labels[train_idx])) < 2 or len(np.unique(groups[train_idx])) < 2:
        raise ValueError("Training partition needs at least two classes and two patients; add data or adjust split")
    candidates: dict[str, tuple[Pipeline, dict | None, bool]] = {
        "DummyClassifier": (_pipeline(DummyClassifier(strategy="prior"), scale=False), None, False),
        "LogisticRegression": (_pipeline(LogisticRegression(max_iter=1500, class_weight="balanced",
                                                              random_state=seed)),
                               {"classifier__C": [0.1, 1.0, 10.0]}, True),
        "SVM_RBF": (_pipeline(SVC(kernel="rbf", class_weight="balanced", probability=False,
                                   random_state=seed)),
                     {"classifier__C": [0.5, 2.0, 8.0], "classifier__gamma": ["scale", 0.01]}, True),
    }
    unavailable = {}
    try:
        from sklearn.ensemble import RandomForestClassifier
        candidates["RandomForest"] = (_pipeline(RandomForestClassifier(n_estimators=250, class_weight="balanced_subsample",
                                                            min_samples_leaf=2, n_jobs=1,
                                                            random_state=seed), scale=False),
                         {"classifier__max_depth": [None, 12]}, True)
    except (ImportError, OSError) as exc:
        unavailable["RandomForest"] = str(exc)
    hp = hyperparameters or {}
    if "logistic_c" in hp:
        value = float(hp["logistic_c"])
        candidates["LogisticRegression"] = (candidates["LogisticRegression"][0],
            {"classifier__C": sorted(set([value / 2, value, value * 2]))}, True)
    if "svm_c" in hp:
        value = float(hp["svm_c"])
        candidates["SVM_RBF"] = (candidates["SVM_RBF"][0],
            {"classifier__C": sorted(set([value / 2, value, value * 2])),
             "classifier__gamma": ["scale", 0.01]}, True)
    if "rf_max_depth" in hp and "RandomForest" in candidates:
        value = int(hp["rf_max_depth"])
        candidates["RandomForest"] = (candidates["RandomForest"][0],
            {"classifier__max_depth": [None, value]}, True)
    requested = models or list(candidates)
    # Optional XGBoost is included only when installed; absence is explicit in results.
    if "XGBoost" in requested:
        try:
            from xgboost import XGBClassifier
            candidates["XGBoost"] = (_pipeline(XGBClassifier(n_estimators=100, max_depth=4, tree_method="hist", max_bin=64, colsample_bytree=0.6,
                learning_rate=0.05, objective="multi:softprob", eval_metric="mlogloss",
                n_jobs=3, random_state=seed), scale=False),
                {"classifier__max_depth": [3, 5]}, True)
        except Exception as exc:
            unavailable["XGBoost"] = f"XGBoost cannot be loaded in this environment: {exc}"
    if "CNN_Mel" in requested:
        unavailable["CNN_Mel"] = "Optional CPU PyTorch 2D CNN trainer is not enabled in this compact runtime"
    selected = [name for name in requested if name in candidates]
    if not selected:
        raise ValueError(f"No available models selected. {unavailable}")
    results: list[dict[str, Any]] = []
    models_by_name: dict[str, Any] = {}
    groups_train = groups[train_idx]
    splits = min(max(2, cv_folds), len(np.unique(groups_train)))
    cv = GroupKFold(n_splits=splits) if splits >= 2 else None
    for number, name in enumerate(selected, 1):
        if progress:
            progress(number - 1, len(selected), f"Fitting {name}")
        base, grid, tune = candidates[name]
        fit_start = time.perf_counter()
        fit_labels = labels[train_idx]
        encoder = None
        if name == "XGBoost":
            from sklearn.preprocessing import LabelEncoder
            encoder = LabelEncoder().fit(fit_labels)
            fit_labels = encoder.transform(fit_labels)
        if tune and grid and cv is not None:
            search = GridSearchCV(base, grid, scoring="f1_macro", cv=cv, n_jobs=1,
                                  refit=True, error_score="raise")
            search.fit(frame.iloc[train_idx], fit_labels, groups=groups_train)
            fitted, best_params, cv_score = search.best_estimator_, search.best_params_, float(search.best_score_)
        else:
            fitted = base.fit(frame.iloc[train_idx], fit_labels)
            best_params, cv_score = {}, None
        fit_seconds = time.perf_counter() - fit_start
        if encoder is not None:
            from .xgb_wrapper import DecodedLabelModel
            fitted = DecodedLabelModel(fitted, encoder)
        validation = evaluate_model(fitted, frame.iloc[val_idx], labels[val_idx])
        models_by_name[name] = fitted
        joblib.dump(fitted, run_dir / f"validation-{name}.joblib", compress=3)
        results.append({"model": name, "validation": validation, "cv_macro_f1": cv_score,
                        "best_params": best_params, "training_seconds": fit_seconds})
    # Choose on validation macro-F1, tie-break on smaller serialized model, never on final-test score.
    sizes = {}
    for name, model in models_by_name.items():
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            temporary_path = tmp.name
        joblib.dump(model, temporary_path)
        sizes[name] = os.path.getsize(temporary_path)
        os.unlink(temporary_path)
    best_name = max(selected, key=lambda n: (next(r["validation"]["macro_f1"] for r in results if r["model"] == n),
                                             -sizes[n]))
    # Refit chosen configuration on train+validation patients; test is still untouched.
    combined = np.concatenate([train_idx, val_idx])
    chosen = next(item for item in results if item["model"] == best_name)
    final_model = candidates[best_name][0].set_params(**chosen["best_params"])
    if best_name == "SVM_RBF":
        final_model.set_params(classifier__probability=True)
    final_labels = labels[combined]
    if best_name == "XGBoost":
        from sklearn.preprocessing import LabelEncoder
        from .xgb_wrapper import DecodedLabelModel
        final_encoder = LabelEncoder().fit(final_labels)
        final_model.fit(frame.iloc[combined], final_encoder.transform(final_labels))
        final_model = DecodedLabelModel(final_model, final_encoder)
    else:
        final_model.fit(frame.iloc[combined], final_labels)
    test_start = time.perf_counter()
    test_metrics = evaluate_model(final_model, frame.iloc[test_idx], labels[test_idx])
    inference_latency_ms = (time.perf_counter() - test_start) * 1000 / max(1, len(test_idx))
    pd.DataFrame([manifest[i] for i in test_idx]).assign(
        prediction=final_model.predict(frame.iloc[test_idx])).to_csv(run_dir / "test_predictions.csv", index=False)
    artifact = run_dir / "model.joblib"
    joblib.dump(final_model, artifact, compress=3)
    metadata = {"run_id": run_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_model": best_name, "class_mapping": {name: i for i, name in enumerate(CLASS_NAMES)},
        "observed_classes": sorted(set(labels.tolist())), "feature_columns": list(frame.columns),
        "selected_feature_groups": selected_groups,
        "hyperparameters": hp,
        "feature_version": "features-v2", "feature_config": feature_config, "preprocessing_version": "audio-preprocessing-v1",
        "preprocessing_config": {"target_sample_rate": target_sample_rate,
                                 "bandpass_hz": list(bandpass_hz), "filter_design": "Butterworth order 4",
                                 "training_filter_mode": "offline_zero_phase"},
        "random_state": seed, "training_config": config, "training_config_path": str(config_path),
        "dataset_fingerprint": fingerprint,
        "split_source": split_source,
        "split_patient_ids": {"train": sorted(set(groups[train_idx])),
                               "validation": sorted(set(groups[val_idx])),
                               "test": sorted(set(groups[test_idx]))},
        "training_samples": len(train_idx), "validation_samples": len(val_idx),
        "test_samples": len(test_idx), "artifact": str(artifact.resolve()),
        "model_size_bytes": artifact.stat().st_size, "training_duration_seconds": time.perf_counter() - started,
        "inference_latency_ms_per_cycle": inference_latency_ms, "test_metrics": test_metrics,
        "validation_results": results, "unavailable_models": unavailable}
    # Save deterministic split manifest for reproducibility.
    for item, partition in zip(manifest, np.where(np.isin(np.arange(len(manifest)), train_idx), "train",
              np.where(np.isin(np.arange(len(manifest)), val_idx), "validation", "test"))):
        item["partition"] = str(partition)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(run_dir / "validation_results.csv", index=False)
    (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    pd.json_normalize(test_metrics, sep="_").to_csv(run_dir / "test_metrics.csv", index=False)
    pd.DataFrame(manifest).to_csv(run_dir / "split_manifest.csv", index=False)
    with zipfile.ZipFile(run_dir / "registered_bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in ("model.joblib", "metadata.json", "validation_results.csv", "test_metrics.json",
                     "test_metrics.csv", "split_manifest.csv"):
            bundle.write(run_dir / name, arcname=name)
    if progress:
        progress(len(selected), len(selected), "Training complete")
    LOGGER.info("Training run %s complete; selected %s", run_id, best_name)
    return metadata


def load_registered_model(artifact_path: str | Path) -> tuple[Pipeline, dict]:
    path = Path(artifact_path)
    if path.suffix == ".npz":
        from .portable import PortableForest
        model = PortableForest(path)
    else:
        model = joblib.load(path)
    metadata_path = path.with_name("metadata.json")
    if not metadata_path.exists():
        raise ValueError("Model metadata is missing; refusing to load unregistered artifact")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if list(model.feature_names_in_) != metadata["feature_columns"]:
        raise ValueError("Registered feature schema does not match the fitted model")
    return model, metadata
