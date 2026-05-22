"""FastAPI application — single-user MVP for Meeting Summarizer.

Run from the backend/ directory:

    conda activate py310_pt
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path

import aiofiles
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src.utils import load_config
from src.preprocessor import AudioPreprocessor
from api.jobs import Job, JobStore, JobStatus, new_job_id
from api.pipeline import UPLOAD_ROOT

config = load_config()
MAX_UPLOAD_BYTES = config["ui"]["max_upload_size_mb"] * 1024 * 1024
UPLOAD_CHUNK = 1024 * 1024  # 1 MiB streamed writes

# Content types for the four exportable formats.
DOWNLOAD_MEDIA_TYPES = {
    "txt": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "docx": (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    ),
}

app = FastAPI(title="Meeting Summarizer API", version="0.1.0")

# Vite dev server origin. The frontend also proxies /api in dev, but the
# CORS allowance keeps direct cross-origin calls working too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = JobStore()


@app.get("/api/health")
def health() -> dict:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/api/jobs", status_code=201)
async def create_job(
    file: UploadFile = File(...),
    language: str = Form("ko"),
    enable_diarization: bool = Form(False),
    enable_summary: bool = Form(True),
    num_speakers: int | None = Form(None),
) -> dict:
    """Accept an audio/video upload and queue a processing job."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix.lstrip(".") not in AudioPreprocessor.SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported format '{suffix}'. Supported: "
                f"{', '.join(sorted(AudioPreprocessor.SUPPORTED_FORMATS))}"
            ),
        )

    job_id = new_job_id()
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    # M3: stream to disk in chunks and guard the total size, so a large
    # upload is never fully buffered in memory.
    upload_path = UPLOAD_ROOT / f"{job_id}{suffix}"
    written = 0
    try:
        async with aiofiles.open(upload_path, "wb") as out:
            while chunk := await file.read(UPLOAD_CHUNK):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "File exceeds the maximum upload size of "
                            f"{config['ui']['max_upload_size_mb']} MB."
                        ),
                    )
                await out.write(chunk)
    except HTTPException:
        upload_path.unlink(missing_ok=True)
        raise

    job = Job(
        id=job_id,
        filename=file.filename or f"{job_id}{suffix}",
        audio_path=str(upload_path),
        language=language,
        num_speakers=num_speakers,
        enable_diarization=enable_diarization,
        enable_summary=enable_summary,
    )
    store.submit(job)
    return {"id": job_id, "status": job.status.value}


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    """List all jobs, newest first."""
    return [job.public_status() for job in store.list()]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    """Poll a job's status and progress."""
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.public_status()


@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str) -> dict:
    """Fetch transcript, summary and stats for a completed job."""
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=409,
            detail=f"Job is not complete (status: {job.status.value}).",
        )
    return job.public_result()


@app.get("/api/jobs/{job_id}/download/{fmt}")
def download(job_id: str, fmt: str) -> FileResponse:
    """Download an exported result file (txt / docx / srt / json)."""
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    path = job.exports.get(fmt)
    if not path or not Path(path).exists():
        raise HTTPException(
            status_code=404, detail=f"No '{fmt}' export for this job."
        )
    stem = Path(job.filename).stem
    return FileResponse(
        path,
        media_type=DOWNLOAD_MEDIA_TYPES.get(fmt, "application/octet-stream"),
        filename=f"{stem}.{fmt}",
    )


@app.delete("/api/jobs/{job_id}", status_code=204, response_class=Response)
def delete_job(job_id: str) -> Response:
    """Delete a job and its exported files."""
    if not store.delete(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    return Response(status_code=204)
