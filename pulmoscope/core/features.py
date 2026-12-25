from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np

FEATURE_CONFIG = {"sample_rate": 16_000, "n_mfcc": 20, "n_fft": 1024, "hop_length": 256,
                  "n_mels": 64, "fmin": 50, "fmax": 2_500, "version": "features-v2"}


def _summary(values: np.ndarray, prefix: str, output: dict[str, float]) -> None:
    values = np.asarray(values, dtype=np.float64)
    for name, value in (("mean", np.mean(values)), ("std", np.std(values)),
                        ("median", np.median(values)), ("p10", np.percentile(values, 10)),
                        ("p90", np.percentile(values, 90))):
        output[f"{prefix}_{name}"] = float(value)


def extract_features(audio: np.ndarray, sample_rate: int = 16_000,
                     config: dict[str, Any] | None = None) -> dict[str, float]:
    cfg = {**FEATURE_CONFIG, **(config or {})}
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or x.size < 16 or sample_rate <= 0:
        raise ValueError("Feature extraction requires a non-empty mono audio vector")
    if sample_rate != cfg["sample_rate"]:
        x = librosa.resample(x, orig_sr=sample_rate, target_sr=cfg["sample_rate"])
        sample_rate = cfg["sample_rate"]
    n_fft, hop = int(cfg["n_fft"]), int(cfg["hop_length"])
    mfcc = librosa.feature.mfcc(y=x, sr=sample_rate, n_mfcc=int(cfg["n_mfcc"]),
                                n_fft=n_fft, hop_length=hop, n_mels=int(cfg["n_mels"]))
    delta = librosa.feature.delta(mfcc, order=1, mode="nearest")
    delta2 = librosa.feature.delta(mfcc, order=2, mode="nearest")
    mel = librosa.feature.melspectrogram(y=x, sr=sample_rate, n_fft=n_fft, hop_length=hop,
                                         n_mels=int(cfg["n_mels"]), fmin=int(cfg["fmin"]),
                                         fmax=min(int(cfg["fmax"]), sample_rate // 2), power=2.0)
    centroid = librosa.feature.spectral_centroid(y=x, sr=sample_rate, n_fft=n_fft, hop_length=hop)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=x, sr=sample_rate, n_fft=n_fft, hop_length=hop)[0]
    rolloff = librosa.feature.spectral_rolloff(y=x, sr=sample_rate, n_fft=n_fft, hop_length=hop)[0]
    flatness = librosa.feature.spectral_flatness(y=x, n_fft=n_fft, hop_length=hop)[0]
    rms = librosa.feature.rms(y=x, frame_length=n_fft, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y=x, frame_length=n_fft, hop_length=hop)[0]
    stft_power = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop)) ** 2
    probabilities = stft_power / np.maximum(stft_power.sum(axis=0, keepdims=True), 1e-12)
    entropy = -np.sum(probabilities * np.log2(np.maximum(probabilities, 1e-12)), axis=0)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    amplitude = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    output = {"duration_s": float(x.size / sample_rate),
              "waveform_peak": float(np.max(np.abs(x))),
              "waveform_rms": float(np.sqrt(np.mean(x.astype(float) ** 2))),
              "fft_peak_hz": float(np.argmax(amplitude) * sample_rate / x.size),
              "fft_peak_amplitude": float(amplitude.max() / x.size)}
    # Summarize all time series in a single percentile pass.
    series = {}
    for label, values in (("mfcc", mfcc), ("delta_mfcc", delta), ("delta2_mfcc", delta2)):
        series.update({f"{label}_{i:02d}": row for i, row in enumerate(values)})
    series.update(rms=rms, zcr=zcr, spectral_centroid=centroid, spectral_bandwidth=bandwidth,
                  spectral_rolloff=rolloff, spectral_flatness=flatness, spectral_entropy=entropy)
    series.update({f"mel_{i:02d}": row for i, row in enumerate(librosa.power_to_db(mel + 1e-10))})
    matrix = np.asarray(list(series.values()), dtype=np.float64)
    p10, median, p90 = np.percentile(matrix, [10, 50, 90], axis=1)
    for name, stats in zip(series, zip(matrix.mean(1), matrix.std(1), median, p10, p90)):
        output.update({f"{name}_{stat}": float(value) for stat, value in
                       zip(("mean", "std", "median", "p10", "p90"), stats)})
    # Broad acoustic bands are signal descriptors, not crackle/wheeze rules.
    for low, high in ((50, 250), (250, 500), (500, 1_000), (1_000, 2_000), (2_000, 4_000)):
        band = (freqs >= low) & (freqs < min(high, sample_rate / 2))
        output[f"band_energy_{low}_{high}"] = float(np.mean(stft_power[band])) if np.any(band) else 0.0
    _summary(np.mean(mel, axis=0), "mel_energy", output)
    return output


def extract_fault_features(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Measure acquisition-fault evidence on raw, unfiltered, unnormalized samples."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or x.size < 2 or sample_rate <= 0:
        raise ValueError("Fault feature extraction requires mono samples and a positive sample rate")
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        raise ValueError("Fault feature extraction found no finite samples")
    absolute = np.abs(finite)
    diff = np.diff(finite.astype(np.float64))
    peak = float(np.max(absolute))
    rms = float(np.sqrt(np.mean(finite.astype(np.float64) ** 2)))
    median_step = float(np.median(np.abs(diff))) if diff.size else 0.0
    discontinuity_limit = max(0.05, 12.0 * median_step)
    repeated_ratio = float(np.mean(np.abs(diff) <= 1e-8)) if diff.size else 1.0
    n_fft = min(2048, max(256, 2 ** int(np.floor(np.log2(max(16, finite.size))))))
    if finite.size < n_fft:
        padded = np.pad(finite, (0, n_fft - finite.size))
    else:
        padded = finite[:n_fft]
    spectrum = np.abs(np.fft.rfft(padded * np.hanning(padded.size))) ** 2
    frequencies = np.fft.rfftfreq(padded.size, d=1 / sample_rate)
    total_power = float(spectrum.sum())
    spectral_centroid = float(np.sum(frequencies * spectrum) / max(total_power, 1e-12))
    high_band = spectrum[frequencies >= min(3000, sample_rate * 0.35)]
    high_power_fraction = float(high_band.sum() / max(total_power, 1e-12))
    plateau_fraction = (float(np.mean(absolute >= peak * 0.999))
                       if peak >= 0.05 and repeated_ratio < 0.995 else 0.0)
    return {
        "fault_duration_s": float(x.size / sample_rate),
        "fault_sample_rate_hz": float(sample_rate),
        "fault_clipping_percentage": max(float(np.mean(absolute >= 0.999) * 100), plateau_fraction * 100),
        "fault_silence_percentage": float(np.mean(absolute <= max(1e-6, peak * 0.001)) * 100),
        "fault_repeated_sample_ratio": repeated_ratio,
        "fault_peak_amplitude": peak,
        "fault_rms_amplitude": rms,
        "fault_dynamic_range": float(peak / max(rms, 1e-12)),
        "fault_discontinuity_percentage": float(np.mean(np.abs(diff) >= discontinuity_limit) * 100) if diff.size else 0.0,
        "fault_discontinuity_max": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "fault_noise_high_frequency_fraction": high_power_fraction,
        "fault_spectral_centroid_hz": spectral_centroid,
        "fault_spectral_flatness": float(np.exp(np.mean(np.log(np.maximum(spectrum, 1e-12)))) /
                                          max(float(np.mean(spectrum)), 1e-12)),
        "fault_finite_sample_fraction": float(np.mean(np.isfinite(x))),
    }


def cache_key(audio: np.ndarray, sample_rate: int, config: dict[str, Any] | None = None) -> str:
    digest = hashlib.sha256(np.asarray(audio, dtype=np.float32).tobytes())
    digest.update(str(sample_rate).encode())
    digest.update(json.dumps({**FEATURE_CONFIG, **(config or {})}, sort_keys=True).encode())
    return digest.hexdigest()


def cached_features(audio: np.ndarray, sample_rate: int, cache_dir: str | Path,
                    config: dict[str, Any] | None = None) -> dict[str, float]:
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{cache_key(audio, sample_rate, config)}.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    result = extract_features(audio, sample_rate, config)
    fd, temporary = tempfile.mkstemp(prefix="feature-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(result, file)
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return result
