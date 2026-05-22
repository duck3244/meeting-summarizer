"""In-memory job store and a single-worker serial queue.

The MVP is single-user, so jobs are kept in a process-local dict and are
lost on restart — acceptable per docs/TECH_REVIEW.md section 4.2.

A single background worker thread drains the queue, which guarantees
*serial* processing. This is mandatory: ASR, diarization and the LLM all
load models onto one 8 GB GPU, so two jobs running at once would OOM
(TECH_REVIEW.md section 4.3).
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from api.pipeline import run_pipeline, cleanup_job_output


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    """A single processing job and its lifecycle state."""

    id: str
    filename: str
    audio_path: str
    language: str = "ko"
    num_speakers: Optional[int] = None
    enable_diarization: bool = False
    enable_summary: bool = True

    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    step: str = "queued"
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)

    # Populated on success.
    aligned: Optional[list] = None
    summary: Optional[str] = None
    exports: dict = field(default_factory=dict)

    def public_status(self) -> dict:
        """Status payload for GET /api/jobs/{id}."""
        return {
            "id": self.id,
            "filename": self.filename,
            "status": self.status.value,
            "progress": round(self.progress, 3),
            "step": self.step,
            "error": self.error,
            "created_at": self.created_at,
        }

    def public_result(self) -> dict:
        """Result payload for GET /api/jobs/{id}/result."""
        return {
            "id": self.id,
            "transcript": self.aligned or [],
            "summary": self.summary or "",
            "stats": _speaker_stats(self.aligned or []),
            "formats": sorted(self.exports.keys()),
        }


def _speaker_stats(aligned: list[dict]) -> list[dict]:
    """Aggregate speaking time and turn count per speaker."""
    stats: dict[str, dict] = {}
    for seg in aligned:
        speaker = seg["speaker"]
        bucket = stats.setdefault(speaker, {"duration": 0.0, "turns": 0})
        bucket["duration"] += seg["end"] - seg["start"]
        bucket["turns"] += 1
    return [
        {
            "speaker": speaker,
            "duration": round(data["duration"], 2),
            "turns": data["turns"],
        }
        for speaker, data in sorted(stats.items())
    ]


class JobStore:
    """Thread-safe job registry plus a single serial worker thread."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._worker = threading.Thread(
            target=self._worker_loop, daemon=True, name="job-worker"
        )
        self._worker.start()

    # -- public API ---------------------------------------------------

    def submit(self, job: Job) -> None:
        """Register a job and enqueue it for processing."""
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put(job.id)

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(
                self._jobs.values(), key=lambda j: j.created_at, reverse=True
            )

    def delete(self, job_id: str) -> bool:
        """Remove a job and its exported files. Returns True if removed."""
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            return False
        cleanup_job_output(job_id)
        return True

    # -- worker -------------------------------------------------------

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self.get(job_id)
            if job is None:  # deleted before it ran
                self._queue.task_done()
                continue
            self._process(job)
            self._queue.task_done()

    def _process(self, job: Job) -> None:
        job.status = JobStatus.PROCESSING
        job.step = "starting"

        def progress_cb(step: str, progress: float) -> None:
            job.step = step
            job.progress = progress

        try:
            result = run_pipeline(
                job.audio_path,
                job.id,
                language=job.language,
                num_speakers=job.num_speakers,
                enable_diarization=job.enable_diarization,
                enable_summary=job.enable_summary,
                progress_cb=progress_cb,
            )
            job.aligned = result["aligned"]
            job.summary = result["summary"]
            job.exports = result["exports"]
            job.status = JobStatus.COMPLETED
            job.step = "done"
            job.progress = 1.0
        except Exception as exc:  # noqa: BLE001 - surface any failure
            job.status = JobStatus.FAILED
            job.step = "failed"
            job.error = f"{type(exc).__name__}: {exc}"


def new_job_id() -> str:
    """Generate a short unique job id."""
    return uuid.uuid4().hex[:12]
