from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import soundfile as sf

CLASS_NAMES = ("NORMAL", "CRACKLES", "WHEEZE", "BOTH")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class Cycle:
    start_s: float
    end_s: float
    crackles: int
    wheezes: int
    label: str


@dataclass(frozen=True)
class Recording:
    path: str
    recording_id: str
    patient_id: str
    recording_location: str
    acquisition_mode: str
    equipment_type: str
    sample_rate: int
    channels: int
    duration_s: float
    cycles: tuple[Cycle, ...]


def respiratory_label(crackles: int, wheezes: int) -> str:
    mapping = {(0, 0): "NORMAL", (1, 0): "CRACKLES", (0, 1): "WHEEZE", (1, 1): "BOTH"}
    try:
        return mapping[(int(crackles), int(wheezes))]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Crackles and wheezes flags must each be 0 or 1") from exc


def parse_filename(path: str | Path) -> tuple[str, str, str, str]:
    """Read patient, recording index, chest location, mode and equipment."""
    parts = Path(path).stem.split("_")
    if len(parts) < 4 or not parts[0].isdigit():
        raise ValueError(f"Not a recognizable ICBHI recording filename: {Path(path).name}")
    return parts[0], parts[-3], parts[-2], parts[-1]


def parse_annotation(path: str | Path, duration_s: float, tolerance_s: float = 0.05) -> tuple[Cycle, ...]:
    cycles: list[Cycle] = []
    previous_end = 0.0
    with Path(path).open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            fields = line.replace(",", " ").replace(";", " ").split()
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_number}: expected start end crackles wheezes")
            try:
                start, end = float(fields[0]), float(fields[1])
                crackles, wheezes = int(fields[2]), int(fields[3])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: malformed annotation values") from exc
            if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
                raise ValueError(f"{path}:{line_number}: invalid cycle boundaries")
            if end > duration_s + tolerance_s:
                raise ValueError(f"{path}:{line_number}: annotation extends beyond audio duration")
            if start < previous_end - tolerance_s:
                raise ValueError(f"{path}:{line_number}: overlapping or unsorted respiratory cycle")
            label = respiratory_label(crackles, wheezes)
            cycles.append(Cycle(start, min(end, duration_s), crackles, wheezes, label))
            previous_end = end
    return tuple(cycles)


def _recording_id(root: Path, wav: Path) -> str:
    relative = wav.relative_to(root).as_posix().casefold()
    return hashlib.sha256(relative.encode("utf-8")).hexdigest()[:20]


def _validate_wav_decode(path: Path, chunk_frames: int = 1_000_000) -> tuple[int, int, float]:
    """Decode every frame in bounded chunks to detect corrupt/truncated or non-finite WAV data."""
    with sf.SoundFile(str(path)) as audio:
        if audio.frames <= 0 or audio.samplerate <= 0 or audio.channels <= 0:
            raise ValueError("WAV has invalid frame, sample-rate or channel metadata")
        total = 0
        while True:
            block = audio.read(chunk_frames, dtype="float32", always_2d=True)
            if block.size == 0:
                break
            if not np.isfinite(block).all():
                raise ValueError("WAV contains non-finite audio samples")
            total += len(block)
        if total != audio.frames:
            raise ValueError(f"Decoded {total} of {audio.frames} declared WAV frames")
        return int(audio.samplerate), int(audio.channels), float(total / audio.samplerate)


def inspect_recording(wav_path: str | Path, root: str | Path | None = None) -> Recording:
    wav = Path(wav_path)
    patient, location, mode, equipment = parse_filename(wav)
    sample_rate, channels, duration = _validate_wav_decode(wav)
    txt = wav.with_suffix(".txt")
    cycles = parse_annotation(txt, duration) if txt.is_file() else ()
    base = Path(root).resolve() if root is not None else wav.parent.resolve()
    try:
        rid = _recording_id(base, wav.resolve())
    except ValueError:
        rid = hashlib.sha256(wav.name.casefold().encode()).hexdigest()[:20]
    return Recording(str(wav.resolve()), rid, patient, location, mode, equipment,
                     sample_rate, channels, duration, cycles)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recording_to_dict(recording: Recording) -> dict[str, Any]:
    result = asdict(recording)
    result["cycles"] = [asdict(cycle) for cycle in recording.cycles]
    return result


def official_metadata(root: Path) -> tuple[dict[str, str], dict[str, str]]:
    def pairs(name: str) -> dict[str, str]:
        path = next(root.rglob(name), None)
        result = {}
        if path:
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    key, value = line.split()
                    if key in result and result[key] != value:
                        raise ValueError(f"Conflicting entries for {key} in {name}")
                    result[key] = value
        return result

    diagnoses = pairs("ICBHI_Challenge_diagnosis.txt")
    splits = pairs("ICBHI_challenge_train_test.txt")
    if set(splits.values()) - {"train", "test"}:
        raise ValueError("Unknown ICBHI partition")
    # The published list has Meditron for this unique session/location/mode.
    # The original ZIP contains LittC2SE. Keep both input files unchanged.
    old, new = "226_1b1_Pl_sc_Meditron", "226_1b1_Pl_sc_LittC2SE"
    if old in splits and new not in splits and next(root.rglob(new + ".wav"), None):
        if not next(root.rglob(old + ".wav"), None):
            splits[new] = splits.pop(old)
    return diagnoses, splits


def validate_dataset(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    wavs = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.casefold() == ".wav"),
                  key=lambda p: p.as_posix().casefold())
    txts = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.casefold() == ".txt"),
                  key=lambda p: p.as_posix().casefold())
    wav_by_stem: dict[str, list[Path]] = {}
    txt_by_stem: dict[str, list[Path]] = {}
    for wav in wavs:
        wav_by_stem.setdefault(wav.stem.casefold(), []).append(wav)
    for txt in txts:
        txt_by_stem.setdefault(txt.stem.casefold(), []).append(txt)

    records: list[Recording] = []
    errors: list[dict[str, str]] = []
    for wav in wavs:
        try:
            records.append(inspect_recording(wav, root))
        except Exception as exc:
            errors.append({"path": str(wav.relative_to(root)), "error": str(exc)})

    metadata_txt_names = {"patient_diagnosis", "patient_diagnoses", "train_test", "trainset", "testset",
                          "icbhi_challenge_diagnosis", "icbhi_challenge_train_test", "filename_differences",
                          "icbhi_challenge_demographic_information", "filename_format"}
    paired_txt = {p for stem, paths in txt_by_stem.items() if stem in wav_by_stem for p in paths}
    missing_annotations = [str(w.relative_to(root)) for w in wavs if w.stem.casefold() not in txt_by_stem]
    unmatched_annotations = [str(p.relative_to(root)) for p in txts
                             if p not in paired_txt and p.stem.casefold() not in metadata_txt_names]
    duplicate_stems = {stem: [str(p.relative_to(root)) for p in paths]
                       for stem, paths in wav_by_stem.items() if len(paths) > 1}
    content_groups: dict[str, list[str]] = {}
    for wav in wavs:
        try:
            content_groups.setdefault(_sha256(wav), []).append(str(wav.relative_to(root)))
        except OSError as exc:
            errors.append({"path": str(wav.relative_to(root)), "error": f"Cannot hash WAV: {exc}"})
    duplicate_contents = [paths for paths in content_groups.values() if len(paths) > 1]

    class_counts = {name: 0 for name in CLASS_NAMES}
    for recording in records:
        for cycle in recording.cycles:
            class_counts[cycle.label] += 1
    patients = sorted({record.patient_id for record in records})
    diagnoses, splits = official_metadata(root)
    manifest = [dict(recording_to_dict(r), diagnosis=diagnoses.get(r.patient_id),
                     official_split=splits.get(Path(r.path).stem)) for r in records]
    train = {k.split("_")[0] for k, v in splits.items() if v == "train"}
    test = {k.split("_")[0] for k, v in splits.items() if v == "test"}
    return {
        "root": str(root), "available": bool(records), "recordings": len(records),
        "valid_recordings": len(records), "invalid_recordings": len(errors),
        "patients": len(patients), "patient_ids": patients,
        "annotated_recordings": sum(bool(record.cycles) for record in records),
        "cycles": sum(len(record.cycles) for record in records), "class_counts": class_counts,
        "total_duration_hours": sum(record.duration_s for record in records) / 3600,
        "wav_files": len(wavs), "annotation_files": len(paired_txt),
        "diagnosis_counts": dict(Counter(diagnoses[p] for p in patients if p in diagnoses)),
        "official_split_counts": dict(Counter(r["official_split"] for r in manifest if r["official_split"])),
        "official_patient_overlap": sorted(train & test),
        "unassigned_recordings": [Path(r["path"]).name for r in manifest if splits and not r["official_split"]],
        "missing_annotations": missing_annotations, "unmatched_annotations": unmatched_annotations,
        "duplicate_wav_stems": duplicate_stems, "duplicate_audio_content": duplicate_contents,
        "errors": errors, "recording_manifest": manifest,
    }


def dataset_fingerprint(root: str | Path) -> str:
    root = Path(root).resolve()
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().casefold()):
        if path.is_file() and path.suffix.casefold() in {".wav", ".txt"}:
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def write_manifest(root: str | Path, output: str | Path) -> dict[str, Any]:
    report = validate_dataset(root)
    report["dataset_fingerprint"] = dataset_fingerprint(root)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def import_zip(zip_path: str | Path, destination: str | Path, *, max_entries: int = 100_000,
               max_uncompressed_bytes: int = 12 * 1024**3, max_entry_bytes: int = 2 * 1024**3,
               max_compression_ratio: float = 1_000.0) -> dict[str, Any]:
    """Validate archive paths and resource limits, stage extraction, then merge without overwrite."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".icbhi-stage-", dir=destination.parent))
    try:
        with zipfile.ZipFile(zip_path) as archive:
            entries = archive.infolist()
            if len(entries) > max_entries:
                raise ValueError(f"ZIP entry count exceeds limit ({len(entries)} > {max_entries})")
            expanded = 0
            names: set[str] = set()
            for item in entries:
                relative = PurePosixPath(item.filename)
                mode = item.external_attr >> 16
                if relative.is_absolute() or ".." in relative.parts or "\\" in item.filename:
                    raise ValueError(f"Unsafe ZIP path rejected: {item.filename}")
                normalized_name = relative.as_posix().rstrip("/").casefold()
                if normalized_name in names:
                    raise ValueError(f"Duplicate ZIP member path rejected: {item.filename}")
                names.add(normalized_name)
                if stat.S_ISLNK(mode):
                    raise ValueError(f"ZIP symbolic link rejected: {item.filename}")
                file_type = stat.S_IFMT(mode)
                if file_type not in {0, stat.S_IFREG, stat.S_IFDIR}:
                    raise ValueError(f"Unsupported special ZIP member rejected: {item.filename}")
                if item.file_size > max_entry_bytes:
                    raise ValueError(f"ZIP entry exceeds size limit: {item.filename}")
                expanded += item.file_size
                if expanded > max_uncompressed_bytes:
                    raise ValueError("ZIP expanded size exceeds configured limit")
                if item.file_size > 1024**2 and item.file_size / max(item.compress_size, 1) > max_compression_ratio:
                    raise ValueError(f"Suspicious compression ratio: {item.filename}")
                target = (staging / Path(*relative.parts)).resolve()
                if target != staging and staging not in target.parents:
                    raise ValueError(f"ZIP path escapes staging directory: {item.filename}")
            archive.extractall(staging)
        staged = validate_dataset(staging)
        if staged["recordings"] == 0:
            raise ValueError("ZIP contains no ICBHI-style WAV recordings")
        staged_files = [source for source in staging.rglob("*") if source.is_file()]
        for source in staged_files:
            relative = source.relative_to(staging)
            target = destination / relative
            if target.exists():
                if target.stat().st_size == source.stat().st_size and _sha256(target) == _sha256(source):
                    continue
                raise ValueError(f"Import would overwrite different existing content: {relative}")
        for source in staged_files:
            relative = source.relative_to(staging)
            target = destination / relative
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # On Windows a move retains the private temporary directory ACL.
            # Create the file in the destination to inherit project permissions.
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024**2)
            source.unlink()
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    report = validate_dataset(destination)
    report["dataset_fingerprint"] = dataset_fingerprint(destination)
    return report
