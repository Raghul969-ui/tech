"""Batch export the validated ICBHI dataset for training and audit."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from .audio import bandpass_filter, fft_spectrum, read_audio, spectrogram
from .dataset import write_manifest
from .features import extract_features


def _export_recording(task):
    record, directory = task
    audio, sr = read_audio(record["path"], 16000)
    rid = record["recording_id"]
    filtered = bandpass_filter(audio, sr)
    # Store bounded display arrays. All descriptors below use full-resolution segments.
    t, f, stft = spectrogram(filtered, sr)
    hz, amplitude = fft_spectrum(filtered, sr)
    mel = librosa.feature.melspectrogram(y=filtered, sr=sr, n_fft=1024, hop_length=256,
                                        n_mels=64, fmin=50, fmax=2500)
    mfcc = librosa.feature.mfcc(y=filtered, sr=sr, n_fft=1024, hop_length=256,
                                n_mfcc=20, n_mels=64)
    wstep, fstep, tstep = (max(1, int(np.ceil(n / k))) for n, k in
                           [(len(audio), 4096), (len(hz), 4096), (len(t), 400)])
    np.savez(directory / (rid + ".npz"), sample_rate=sr, waveform_stride=wstep,
             waveform=audio[::wstep], filtered=filtered[::wstep],
             fft_hz=hz[::fstep], fft_amplitude=amplitude[::fstep], stft_hz=f,
             stft_time=t[::tstep], stft_db=stft[:, ::tstep], hop_samples=256*tstep,
             mel_db=librosa.power_to_db(mel, ref=np.max)[:, ::tstep], mfcc=mfcc[:, ::tstep])
    rows = []
    for i, c in enumerate(record["cycles"]):
        segment = audio[int(c["start_s"] * sr):int(c["end_s"] * sr)]
        features = extract_features(bandpass_filter(segment, sr), sr)
        if not np.isfinite(list(features.values())).all():
            raise ValueError(f"Nonfinite features in {rid}, cycle {i}")
        rows.append(dict(patient_id=record["patient_id"], recording_id=rid,
                         recording_name=Path(record["path"]).stem, cycle_index=i,
                         diagnosis=record["diagnosis"], official_split=record["official_split"],
                         start_s=c["start_s"], end_s=c["end_s"], crackles=c["crackles"],
                         wheezes=c["wheezes"], respiratory_label=c["label"], **features))
    return rows, list(features)


def export(dataset: Path, output: Path, workers: int = 2):
    directory = output / "signals"
    directory.mkdir(parents=True, exist_ok=True)
    report = write_manifest(dataset, output / "dataset_manifest.json")
    if (report["errors"] or report["missing_annotations"] or not report["cycles"]
            or report["annotated_recordings"] != report["recordings"]):
        raise ValueError("Check dataset_manifest.json for invalid inputs")
    records = report["recording_manifest"]
    tasks = [(r, directory) for r in records]
    dest = output / "respiratory_features.csv"
    temp = dest.with_suffix(".csv.part")
    count = 0
    with ProcessPoolExecutor(workers) as pool, temp.open("w", newline="", encoding="utf-8") as stream:
        batch = []
        for i, (rows, columns) in enumerate(pool.map(_export_recording, tasks), 1):
            batch.extend(rows)
            if i % 40 == 0 or i == len(records):
                pd.DataFrame(batch).to_csv(stream, index=False, header=(count == 0))
                count += len(batch)
                batch.clear()
                stream.flush()
                print(f"{i}/{len(records)} recordings, {count} cycles", flush=True)
    if count != report["cycles"]:
        raise RuntimeError("Cycle export incomplete")
    temp.replace(dest)
    (output / "feature_manifest.json").write_text(json.dumps({
        "dataset_fingerprint": report["dataset_fingerprint"], "cycles": count,
        "recordings": len(records), "feature_columns": columns,
        "signal_directory": "signals", "version": "features-v2"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    export(Path("data/icbhi"), Path("artifacts"), args.workers)
