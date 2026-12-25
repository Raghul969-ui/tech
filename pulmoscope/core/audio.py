from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

TARGET_SR = 16_000
DEFAULT_BAND = (100.0, 2_000.0)


@dataclass(frozen=True)
class AudioQuality:
    ok: bool
    reasons: list[str]
    duration_s: float
    sample_rate: int
    samples: int
    clipping_fraction: float
    stuck_fraction: float
    rms: float
    noise_estimate_db: float
    completeness: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_audio(source: str | Path | bytes, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Decode actual audio, convert to mono, remove DC, and optionally resample."""
    if isinstance(source, bytes):
        import io
        data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
    else:
        data, sr = sf.read(str(source), dtype="float32", always_2d=True)
    if data.size == 0 or sr <= 0:
        raise ValueError("Audio is empty or has an invalid sample rate")
    mono = np.mean(data, axis=1, dtype=np.float64).astype(np.float32)
    # Preserve invalid samples for the quality gate instead of silently repairing them.
    if not np.isfinite(mono).all():
        return mono, int(sr)
    mono -= np.float32(np.mean(mono, dtype=np.float64))
    if target_sr and sr != target_sr:
        mono = librosa.resample(mono, orig_sr=int(sr), target_sr=int(target_sr)).astype(np.float32)
        sr = int(target_sr)
    return mono, int(sr)


def bandpass_filter(audio: np.ndarray, sample_rate: int, low_hz: float = 100.0,
                    high_hz: float = 2_000.0, order: int = 4,
                    zero_phase: bool = True) -> np.ndarray:
    """Butterworth band-pass. Offline uses zero-phase sosfiltfilt; live uses causal sosfilt."""
    if sample_rate <= 0 or not 0 < low_hz < high_hz < sample_rate / 2:
        raise ValueError("Require 0 < low_hz < high_hz < Nyquist")
    sos = signal.butter(order, (low_hz, high_hz), btype="bandpass", fs=sample_rate, output="sos")
    x = np.asarray(audio, dtype=np.float32)
    if zero_phase:
        # Short signals cannot support the usual filtfilt padding. Use causal filtering there.
        try:
            return signal.sosfiltfilt(sos, x).astype(np.float32)
        except ValueError:
            return signal.sosfilt(sos, x).astype(np.float32)
    return signal.sosfilt(sos, x).astype(np.float32)


def spectrogram(audio: np.ndarray, sample_rate: int, n_fft: int = 1024,
                hop_length: int = 256, max_hz: float = 2_500.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequencies, times, z = signal.stft(audio, fs=sample_rate, nperseg=n_fft,
                                        noverlap=n_fft - hop_length, boundary="zeros")
    keep = frequencies <= min(max_hz, sample_rate / 2)
    power_db = 20.0 * np.log10(np.maximum(np.abs(z[keep]), 1e-8))
    return times, frequencies[keep], power_db.astype(np.float32)


def fft_spectrum(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    if audio.size == 0:
        return np.array([]), np.array([])
    window = np.hanning(audio.size)
    spectrum = np.abs(np.fft.rfft(audio * window))
    frequencies = np.fft.rfftfreq(audio.size, 1 / sample_rate)
    return frequencies, spectrum.astype(np.float32)


def assess_quality(audio: np.ndarray, sample_rate: int, *, source_sample_rate: int | None = None,
                   expected_duration_s: float | None = None) -> AudioQuality:
    """Conservative acquisition gate. Thresholds flag acquisition defects, not disease."""
    x = np.asarray(audio, dtype=np.float32)
    reasons: list[str] = []
    duration = len(x) / sample_rate if sample_rate > 0 else 0.0
    finite = np.isfinite(x)
    if sample_rate < 8_000:
        reasons.append("sampling_rate_below_8000_hz")
    if source_sample_rate is not None and source_sample_rate < 8_000:
        reasons.append("source_sampling_rate_below_8000_hz")
    if duration < 1.0:
        reasons.append("duration_under_1_second")
    if not finite.all():
        reasons.append("missing_or_nonfinite_samples")
    safe = x[finite]
    if safe.size == 0:
        safe = np.zeros(1, dtype=np.float32)
    peak = float(np.max(np.abs(safe)))
    clipping = float(np.mean(np.abs(safe) >= 0.999))
    stuck = float(np.mean(np.abs(np.diff(safe)) <= 1e-7)) if safe.size > 1 else 1.0
    rms = float(np.sqrt(np.mean(np.square(safe, dtype=np.float64))))
    # Robust lower-tail frame energy as a noise proxy; not a clinical or diagnostic measure.
    frame = max(1, int((sample_rate if sample_rate > 0 else 1) * 0.05))
    energies = [float(np.sqrt(np.mean(np.square(safe[i:i + frame], dtype=np.float64))))
                for i in range(0, safe.size, frame) if safe[i:i + frame].size]
    floor = float(np.percentile(energies, 10)) if energies else 0.0
    noise_db = float(20 * np.log10(max(floor, 1e-8)))
    if clipping > 0.01 or peak >= 1.0:
        reasons.append("clipping_detected")
    if stuck > 0.995:
        reasons.append("stuck_signal_detected")
    if rms < 1e-5:
        reasons.append("signal_too_weak_or_lost")
    if noise_db > -18 and rms > 1e-5:
        reasons.append("excessive_background_noise_suspected")
    completeness = float(np.mean(finite))
    if completeness < 0.999:
        reasons.append("recording_incomplete")
    if expected_duration_s is not None and expected_duration_s > 0:
        if abs(duration - expected_duration_s) / expected_duration_s > 0.10:
            reasons.append("recording_duration_mismatch")
    # Deduplicate preserving order.
    reasons = list(dict.fromkeys(reasons))
    return AudioQuality(not reasons, reasons, duration, int(sample_rate), len(x), clipping,
                        stuck, rms, noise_db, completeness)


def sliding_windows(audio: np.ndarray, sample_rate: int, window_s: float = 2.0,
                    hop_s: float = 1.0) -> list[dict[str, Any]]:
    """Create quality-checked windows when respiratory cycle annotations are unavailable.

    These are explicitly window-level samples, not claims that a complete respiratory cycle
    has been segmented. A final partial window is discarded rather than padded into a cycle.
    """
    if window_s <= 0 or hop_s <= 0 or hop_s > window_s:
        raise ValueError("Require 0 < hop_s <= window_s")
    x = np.asarray(audio, dtype=np.float32)
    window = int(round(window_s * sample_rate))
    hop = int(round(hop_s * sample_rate))
    if sample_rate <= 0 or window <= 0 or hop <= 0:
        raise ValueError("Invalid sample rate or window configuration")
    segments = []
    for start in range(0, max(0, len(x) - window + 1), hop):
        stop = start + window
        segment = x[start:stop]
        quality = assess_quality(segment, sample_rate)
        segments.append({"start_s": start / sample_rate, "end_s": stop / sample_rate,
                         "segment_type": "unannotated_sliding_window", "quality": quality.to_dict(),
                         "audio": segment})
    return segments


def process_audio(source: str | Path | bytes, low_hz: float = 100.0,
                  high_hz: float = 2_000.0) -> dict[str, Any]:
    original, original_sr = read_audio(source)
    mono16, sr16 = read_audio(source, TARGET_SR)
    filtered = bandpass_filter(mono16, sr16, low_hz, high_hz, zero_phase=True)
    t, f, s_db = spectrogram(filtered, sr16, max_hz=2_500)
    fft_f, fft_a = fft_spectrum(filtered, sr16)
    quality = assess_quality(mono16, sr16, source_sample_rate=original_sr)
    return {"original": original, "original_sr": original_sr, "audio": mono16,
            "filtered": filtered, "sample_rate": sr16, "duration_s": len(mono16) / sr16,
            "times": t, "frequencies": f, "spectrogram_db": s_db,
            "fft_frequencies": fft_f, "fft_amplitude": fft_a, "quality": quality.to_dict()}
