"""Integration audit for a completed local PulmoScope run using actual held-out data."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from pulmoscope.core.dataset import dataset_fingerprint
from pulmoscope.core.training import load_registered_model, _icbhi_metrics


def audit():
    root = Path("artifacts")
    report = json.loads((root / "dataset_manifest.json").read_text())
    fingerprint = dataset_fingerprint("data/icbhi")
    assert fingerprint == report["dataset_fingerprint"]
    assert not any(report[k] for k in ("errors", "missing_annotations", "unmatched_annotations",
                                       "unassigned_recordings", "duplicate_audio_content"))
    for record in report["recording_manifest"]:
        assert record["diagnosis"] and record["official_split"]
        with np.load(root / "signals" / (record["recording_id"] + ".npz")) as signals:
            for key in ("waveform","filtered","fft_amplitude","stft_db","mel_db","mfcc"):
                assert signals[key].size and np.isfinite(signals[key]).all()
    facts = {"signal_files_checked": report["recordings"], "fingerprint": fingerprint}
    resp = max(root.glob("run-*/metadata.json"), key=lambda p: p.stat().st_mtime).parent
    fault = root / "fault_runs" / "icbhi-2017"
    data = pd.read_csv(root / "respiratory_features.csv")
    assert len(data) == report["cycles"] and not data.duplicated(["recording_id","cycle_index"]).any()
    audio = pd.read_csv(fault / "fault_features.csv")
    keys = ["recording_id", "patient_id", "cycle_index", "respiratory_label"]
    assert len(audio) == 8*len(data) and len(audio.merge(data[keys], on=keys, validate="many_to_one")) == len(audio)
    assert audio.groupby(keys).fault_label.nunique().eq(8).all()
    assert all(Path(p).is_file() for p in pd.read_csv(fault / "fault_dataset.csv",
            usecols=["transformed_audio_path"]).transformed_audio_path)
    facts["flac_files_checked"] = len(audio)
    for folder, table, target in [(resp,data,"respiratory_label"), (fault,audio,"fault_label")]:
        splits = pd.read_csv(folder / "split_manifest.csv")
        assert len(splits) == len(table)
        assert (splits.groupby("patient_id").partition.nunique()==1).all()
        assert splits[["patient_id","recording_id","cycle_index",target]].equals(
               table[["patient_id","recording_id","cycle_index",target]])
        test = table[splits.partition.eq("test")]
        if folder == resp:
            model, metadata = load_registered_model(folder / "model.joblib")
            assert set(test.patient_id) == set(table[table.official_split.eq("test")].patient_id)
            assert metadata["dataset_fingerprint"] == fingerprint
        else:
            model = joblib.load(folder / "fault_model.joblib")["model"]
            metadata = json.loads((folder / "fault_metrics.json").read_text())
        cols = metadata["feature_columns"]
        assert not set(cols) & set(keys + ["diagnosis","official_split","start_s","end_s",
                                          "fault_label","is_synthetic","crackles","wheezes","sample_rate"])
        assert np.isfinite(table[cols].to_numpy()).all()
        predicted = model.predict(test[cols])
        truth = test[target]
        assert (predicted == pd.read_csv(folder / "test_predictions.csv").prediction.to_numpy()).all()
        result = metadata["test_metrics"]
        cm = confusion_matrix(truth,predicted,labels=result["classes"])
        assert cm.tolist() == result["confusion_matrix"]
        assert accuracy_score(truth,predicted) == result["accuracy"]
        stats = precision_recall_fscore_support(truth,predicted,average="macro",zero_division=0)
        np.testing.assert_allclose(stats[:3],[result[k] for k in ("macro_precision","macro_recall","macro_f1")])
        if folder == resp:
            assert _icbhi_metrics(truth,predicted)[-1] == result["icbhi_score"]
        facts[target] = {"test_predictions_reproduced":len(test),"patient_overlap":0,
                         "metrics_recomputed":True,"features":len(cols)}
    print(facts)
    (root / "audit.json").write_text(json.dumps(facts,indent=2))


if __name__ == "__main__":
    audit()
