from __future__ import annotations

import io
import zipfile

import numpy as np
import soundfile as sf
import pytest

from pulmoscope.core.audio import assess_quality, bandpass_filter, read_audio, sliding_windows, spectrogram
from pulmoscope.core.dataset import import_zip, parse_annotation, parse_filename, respiratory_label
from pulmoscope.core.faults import FAULT_NAMES, inject_audio_fault
from pulmoscope.core.features import extract_fault_features, extract_features


def write_wav(path, signal, sample_rate=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, signal, sample_rate, subtype="PCM_16")


def test_respiratory_class_mapping():
    assert [respiratory_label(c, w) for c, w in [(0, 0), (1, 0), (0, 1), (1, 1)]] == [
        "NORMAL", "CRACKLES", "WHEEZE", "BOTH"]


def test_filename_and_annotation_parsing(tmp_path):
    assert parse_filename("101_1b1_Al_sc_Meditron.wav") == ("101", "Al", "sc", "Meditron")
    annotation = tmp_path / "cycles.txt"
    annotation.write_text("0.00 1.25 1 0\n1.25 2.5 0 1\n", encoding="utf-8")
    cycles = parse_annotation(annotation, 2.5)
    assert [c.label for c in cycles] == ["CRACKLES", "WHEEZE"]
    annotation.write_text("0.5 1.0 0 0\n0.7 1.2 1 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        parse_annotation(annotation, 2.0)


def test_audio_pipeline_uses_signal_values():
    sr = 16000
    t = np.arange(sr * 2) / sr
    signal = (0.2 * np.sin(2 * np.pi * 300 * t) + 0.05 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)
    encoded = io.BytesIO()
    sf.write(encoded, np.column_stack([signal, signal]), sr, format="WAV")
    mono, rate = read_audio(encoded.getvalue(), target_sr=sr)
    assert mono.ndim == 1 and rate == sr
    filtered = bandpass_filter(mono, sr, 100, 2000)
    assert filtered.shape == mono.shape
    times, frequencies, spectrogram_db = spectrogram(filtered, sr)
    assert len(times) > 1 and frequencies.max() <= 2500
    assert spectrogram_db.shape == (len(frequencies), len(times))
    features = extract_features(filtered, sr)
    assert features["duration_s"] == pytest.approx(2.0, abs=0.01)
    assert "mfcc_00_mean" in features and "spectral_entropy_mean" in features


def test_signal_quality_gate_blocks_bad_signal():
    sr = 16000
    silence = np.zeros(sr * 2, dtype=np.float32)
    quality = assess_quality(silence, sr)
    assert quality.ok is False
    assert "signal_too_weak_or_lost" in quality.reasons


def test_unannotated_sliding_windows_are_not_claimed_as_cycles():
    sr = 16000
    signal = 0.1 * np.sin(2 * np.pi * 300 * np.arange(sr * 5) / sr)
    windows = sliding_windows(signal, sr, window_s=2, hop_s=1)
    assert len(windows) == 4
    assert all(w["segment_type"] == "unannotated_sliding_window" for w in windows)
    assert windows[-1]["end_s"] == pytest.approx(5.0)
    assert sliding_windows(signal[:sr], sr, window_s=2) == []


def test_fault_injection_labels_are_explicit():
    sr = 16000
    source = np.sin(2 * np.pi * 300 * np.arange(sr) / sr).astype(np.float32) * 0.1
    assert set(FAULT_NAMES) == {"NO_INJECTED_FAULT", "AUDIO_NOISE", "AUDIO_CLIPPING", "SIGNAL_LOSS",
                                "STUCK_SIGNAL", "AUDIO_DROPOUT", "WEAK_SIGNAL", "SAMPLING_ERROR"}
    unchanged, _ = inject_audio_fault(source, sr, "NO_INJECTED_FAULT")
    assert np.array_equal(unchanged, source)
    lost, _ = inject_audio_fault(source, sr, "SIGNAL_LOSS")
    assert np.count_nonzero(lost) == 0
    clipped, _ = inject_audio_fault(source, sr, "AUDIO_CLIPPING")
    assert np.all(np.abs(clipped) <= 0.8)
    assert np.any(np.abs(clipped) >= 0.8 / (1.0 + 0.75))
    raw_fault_features = extract_fault_features(clipped, sr)
    assert raw_fault_features["fault_clipping_percentage"] > 0
    assert "fault_repeated_sample_ratio" in raw_fault_features
    stuck,_=inject_audio_fault(source,sr,"STUCK_SIGNAL")
    assert extract_fault_features(stuck,sr)["fault_clipping_percentage"] == 0


def test_zip_import_validation_and_traversal(tmp_path):
    archive_path = tmp_path / "valid.zip"
    audio = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000).astype(np.float32) * 0.05
    wav = io.BytesIO(); sf.write(wav, audio, 16000, format="WAV")
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("dataset/101_1b1_Al_sc_Meditron.wav", wav.getvalue())
        archive.writestr("dataset/101_1b1_Al_sc_Meditron.txt", "0.0 1.0 0 0\n")
    report = import_zip(archive_path, tmp_path / "extracted")
    assert report["recordings"] == 1 and report["cycles"] == 1
    assert report["class_counts"]["NORMAL"] == 1
    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as archive:
        archive.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        import_zip(unsafe, tmp_path / "unsafe_out")


def test_zip_member_count_limit_and_duplicate_paths(tmp_path):
    archive=tmp_path/"members.zip"
    with zipfile.ZipFile(archive,"w") as bundle:
        bundle.writestr("a.txt","one")
        bundle.writestr("b.txt","two")
    with pytest.raises(ValueError,match="entry count"):
        import_zip(archive,tmp_path/"capped",max_entries=1)
    duplicate=tmp_path/"duplicates.zip"
    with zipfile.ZipFile(duplicate,"w") as bundle:
        bundle.writestr("same.txt","first")
        bundle.writestr("same.txt","second")
    with pytest.raises(ValueError,match="Duplicate ZIP member"):
        import_zip(duplicate,tmp_path/"duplicate_out")


def test_dataset_validation_reports_missing_and_duplicate_annotations(tmp_path):
    root=tmp_path/"icbhi"; sr=16000
    samples=np.zeros(sr,dtype=np.float32)
    write_wav(root/"101_1b1_Al_sc_Meditron.wav",samples,sr)
    write_wav(root/"copy"/"101_1b1_Al_sc_Meditron.wav",samples,sr)
    report=__import__("pulmoscope.core.dataset",fromlist=["validate_dataset"]).validate_dataset(root)
    assert len(report["missing_annotations"]) == 2
    assert len(report["duplicate_wav_stems"]) == 1
    assert len(report["duplicate_audio_content"]) == 1
