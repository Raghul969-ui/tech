from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from pulmoscope.core.training import _icbhi_metrics, collect_cycles


def write_wav(path, audio, sample_rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sample_rate, subtype="PCM_16")


def test_annotated_cycles_extract_features_by_patient_without_leakage(tmp_path):
    dataset = tmp_path / "dataset"
    sample_rate = 16000
    for patient, crackles, wheezes in [(101, 0, 0), (102, 1, 0), (103, 0, 1), (104, 1, 1)]:
        t = np.arange(sample_rate * 2) / sample_rate
        waveform = 0.08 * np.sin(2 * np.pi * (250 + patient) * t)
        name = f"{patient}_1b1_Al_sc_Meditron"
        write_wav(dataset / f"{name}.wav", waveform, sample_rate)
        (dataset / f"{name}.txt").write_text(
            f"0.0 2.0 {crackles} {wheezes}\n", encoding="utf-8")
    features, labels, patient_groups, manifest = collect_cycles(
        dataset, cache_dir=tmp_path / "cache", selected_groups=["MFCC"])
    assert len(features) == 4
    assert set(patient_groups) == {"101", "102", "103", "104"}
    assert list(labels) == ["NORMAL", "CRACKLES", "WHEEZE", "BOTH"]
    assert all(name.startswith("mfcc_") for name in features.columns)
    assert len(manifest) == 4 and all("start_s" in row and "end_s" in row for row in manifest)


def test_official_icbhi_sensitivity_requires_correct_abnormal_class():
    sensitivity,specificity,score=_icbhi_metrics(
        np.array(["NORMAL","CRACKLES","WHEEZE","BOTH"]),
        np.array(["NORMAL","WHEEZE","WHEEZE","CRACKLES"]))
    assert sensitivity==1/3
    assert specificity==1.0
    assert score==pytest.approx(2/3)
