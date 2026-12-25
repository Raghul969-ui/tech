from __future__ import annotations

import io
import zipfile

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

import pulmoscope.api as api_module
from pulmoscope.api import app


def make_zip(path, patient_id: int = 101):
    sample_rate = 16000
    time = np.arange(sample_rate * 3) / sample_rate
    samples = 0.15 * np.sin(2 * np.pi * 300 * time)
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    stem = f"{patient_id}_1b1_Al_sc_Meditron"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"ICBHI/{stem}.wav", buffer.getvalue())
        archive.writestr(f"ICBHI/{stem}.txt", "0.0 1.0 0 0\n1.0 2.0 1 0\n2.0 3.0 0 1\n")


def test_api_imports_and_serves_only_recordings_from_zip(tmp_path, monkeypatch):
    data_root = tmp_path / "icbhi"
    state_root = tmp_path / "state"
    monkeypatch.setattr(api_module, "DATA_ROOT", data_root)
    monkeypatch.setattr(api_module, "STATE_ROOT", state_root)
    monkeypatch.setattr(api_module, "_DATASET_CACHE", {"signature": None, "report": None})
    archive = tmp_path / "icbhi.zip"
    make_zip(archive)
    client = TestClient(app)
    with archive.open("rb") as zip_stream:
        imported = client.post("/api/dataset/import", files={"file": ("icbhi.zip", zip_stream, "application/zip")})
    assert imported.status_code == 200, imported.text
    report = imported.json()
    assert report["recordings"] == 1 and report["cycles"] == 3
    assert report["class_counts"] == {"NORMAL": 1, "CRACKLES": 1, "WHEEZE": 1, "BOTH": 0}
    listings = client.get("/api/dataset/recordings?annotated_only=true").json()
    assert len(listings) == 1 and listings[0]["patient_id"] == "101"
    recording_id = listings[0]["recording_id"]
    details = client.get(f"/api/dataset/recordings/{recording_id}").json()
    assert details["cycles"][1]["label"] == "CRACKLES"
    audio = client.get(f"/api/dataset/recordings/{recording_id}/audio")
    samples, sr = sf.read(io.BytesIO(audio.content))
    assert audio.status_code == 200 and sr == 16000 and len(samples) == 48000
    feature_result = client.post("/api/features/extract", json={"recording_id": recording_id, "cycle_index": 1})
    assert feature_result.status_code == 200, feature_result.text
    assert feature_result.json()["respiratory_label"] == "CRACKLES"
    assert "fault_clipping_percentage" in feature_result.json()["fault_features"]
    analysis = client.post("/api/audio/analysis", json={"recording_id": recording_id})
    assert analysis.status_code == 200, analysis.text
    assert analysis.json()["sample_rate"] == 16000
    assert len(analysis.json()["cycles"]) == 3
    assert len(analysis.json()["spectrogram_frequencies"]) > 1
    preprocessing=client.post("/api/preprocessing/run",json={"recording_id":recording_id,"cycle_index":1})
    assert preprocessing.status_code==200,preprocessing.text
    processed=preprocessing.json()
    assert processed["cycle"]["label"]=="CRACKLES"
    assert processed["duration_s"]==1.0
    assert len(processed["filtered_audio_wav_base64"])>0


def test_training_rejects_no_dataset_and_api_has_no_device_routes(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "DATA_ROOT", tmp_path / "empty")
    client = TestClient(app)
    response = client.post("/api/training/jobs", json={"pipeline": "respiratory"})
    assert response.status_code == 400
    paths = {route.path for route in app.routes}
    assert not any("cps" in path.lower() or "websocket" in path.lower() for path in paths)


def test_local_project_zip_discovery_and_import(tmp_path, monkeypatch):
    root=tmp_path/"project"; data=root/"data"; data.mkdir(parents=True)
    archive=data/"ICBHI_2017.zip"; make_zip(archive,patient_id=109)
    monkeypatch.setattr(api_module,"ROOT",root)
    monkeypatch.setattr(api_module,"DATA_ROOT",data/"icbhi")
    monkeypatch.setattr(api_module,"STATE_ROOT",root/"state")
    monkeypatch.setattr(api_module,"_DATASET_CACHE",{"signature":None,"report":None})
    client=TestClient(app)
    found=client.get("/api/dataset/archives").json()
    assert len(found)==1 and found[0]["name"]=="ICBHI_2017.zip"
    imported=client.post("/api/dataset/import-local",json={"archive_id":found[0]["archive_id"]})
    assert imported.status_code==200,imported.text
    assert imported.json()["patient_ids"]==["109"]
    assert archive.is_file()


def test_zip_path_traversal_and_extraction_caps(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../escape.txt", "no")
    from pulmoscope.core.dataset import import_zip
    try:
        import_zip(bad, tmp_path / "destination")
    except ValueError as exc:
        assert "Unsafe ZIP path" in str(exc)
    else:
        raise AssertionError("unsafe archive should have been rejected")
