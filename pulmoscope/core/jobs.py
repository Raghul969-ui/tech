from __future__ import annotations

import json
import multiprocessing as mp
import sqlite3
import time
import traceback
import uuid
from pathlib import Path
from typing import Any


class JobStore:
    """SQLite-backed training-job and respiratory-session store."""
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, status TEXT NOT NULL, progress REAL NOT NULL,
              message TEXT, created REAL NOT NULL, updated REAL NOT NULL, payload TEXT, result TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, created REAL NOT NULL, payload TEXT NOT NULL);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def create_job(self, payload: dict) -> str:
        job_id = str(uuid.uuid4()); now = time.time()
        with self.connect() as db:
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)",
                       (job_id, "queued", 0.0, "Queued", now, now, json.dumps(payload), None, None))
        return job_id

    def get_job(self, job_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit: int = 30) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,))]

    def save_session(self, session_id: str, payload: dict) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?)",
                       (session_id, time.time(), json.dumps(payload)))

    def sessions(self, limit: int = 100) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM sessions ORDER BY created DESC LIMIT ?", (limit,))]

def _training_worker(db_path: str, job_id: str, dataset_path: str, artifact_dir: str,
                     pipeline: str, options: dict) -> None:
    # Separate process; progress/error/result are persisted for API and Streamlit polling.
    store = JobStore(db_path)
    log_path = Path(artifact_dir) / "jobs" / f"{job_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    def progress(done: int, total: int, message: str) -> None:
        now = time.time()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"time": now, "completed": done, "total": total,
                                  "message": message}) + "\n")
        with store.connect() as db:
            db.execute("UPDATE jobs SET status=?, progress=?, message=?, updated=? WHERE id=?",
                       ("running", done / max(total, 1), message, now, job_id))
    try:
        if pipeline == "respiratory":
            from .training import train_respiratory
            progress(0, 1, "Validating ZIP annotations and extracting respiratory cycles")
            result = train_respiratory(dataset_path, artifact_dir, **options, progress=progress)
        elif pipeline == "audio_fault":
            from .faults import generate_fault_dataset, train_fault_models
            from .dataset import dataset_fingerprint
            fault_parent = Path(artifact_dir) / "fault_runs"
            current_fingerprint = dataset_fingerprint(dataset_path)
            reusable = []
            if fault_parent.exists():
                for candidate_manifest in fault_parent.glob("*/fault_dataset_manifest.json"):
                    try:
                        candidate = json.loads(candidate_manifest.read_text(encoding="utf-8"))
                        if candidate.get("dataset_fingerprint") == current_fingerprint:
                            reusable.append((candidate_manifest.parent, candidate))
                    except (OSError, ValueError):
                        continue
            if reusable:
                fault_root, generated = sorted(reusable, key=lambda item: item[0].stat().st_mtime, reverse=True)[0]
            else:
                fault_root = fault_parent / job_id
                progress(0, 2, "Generating controlled fault audio from annotated ICBHI cycles")
                def generation_progress(done: int, total: int, message: str) -> None:
                    progress(done, max(total * 2, 1), message)
                generated = generate_fault_dataset(dataset_path, fault_root, progress=generation_progress)
            dataset_csv = fault_root / "fault_dataset.csv"
            if not dataset_csv.is_file():
                raise FileNotFoundError(f"Fault dataset manifest exists but CSV is missing: {dataset_csv}")
            def training_progress(done: int, total: int, message: str) -> None:
                progress(total + done, max(total * 2, 1), message)
            result = train_fault_models(dataset_csv, fault_root,
                                        cv_folds=options.get("cv_folds", 3), progress=training_progress)
            result["generation"] = generated
            result["run_id"] = fault_root.name
            result["artifact"] = str((fault_root / "fault_model.joblib").resolve())
        elif pipeline == "fault_generation":
            from .faults import generate_fault_dataset
            fault_root = Path(artifact_dir) / "fault_runs" / job_id
            progress(0, 1, "Generating separate transformed audio and raw fault feature rows")
            result = generate_fault_dataset(dataset_path, fault_root, progress=progress)
            result["pipeline"] = "fault_generation"
            result["run_id"] = job_id
        else:
            raise ValueError(f"Unknown ML pipeline: {pipeline}")
        now = time.time()
        with store.connect() as db:
            db.execute("UPDATE jobs SET status='completed', progress=1, message='Complete', updated=?, result=? WHERE id=?",
                       (now, json.dumps(result), job_id))
    except Exception as exc:
        now = time.time()
        with store.connect() as db:
            db.execute("UPDATE jobs SET status='failed', message='Training failed', updated=?, error=? WHERE id=?",
                       (now, traceback.format_exc(), job_id))


def start_training_process(store: JobStore, dataset_path: str, artifact_dir: str,
                           options: dict, pipeline: str = "respiratory") -> tuple[str, mp.Process]:
    job_id = store.create_job({"dataset_path": dataset_path, "pipeline": pipeline, "options": options})
    context = mp.get_context("spawn")
    process = context.Process(target=_training_worker,
        args=(store.path, job_id, dataset_path, artifact_dir, pipeline, options), daemon=True)
    process.start()
    return job_id, process
