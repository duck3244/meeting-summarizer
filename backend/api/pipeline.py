"""Pipeline wrapper that runs the 5-stage processing for one job.

This module wraps the existing `src/*` ML pipeline with the fixes called
out in docs/TECH_REVIEW.md section 7:

* H1 / H2 — every job gets its own absolute output directory keyed by
  job_id, so concurrent or repeated jobs never overwrite each other.
* H3 — intermediate temp files (the uploaded original and the ffmpeg
  `*_processed.wav`) are removed in a `finally` block.
* H4 — each model stage releases its GPU memory in a `finally` block,
  so an exception mid-pipeline cannot leak VRAM into the next job.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Optional

from src.utils import load_config
from src.preprocessor import AudioPreprocessor
from src.transcriber import Transcriber
from src.aligner import Aligner
from src.summarizer import Summarizer
from src.exporter import Exporter

BACKEND_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = BACKEND_ROOT / "output"
UPLOAD_ROOT = BACKEND_ROOT / "temp" / "uploads"

# Progress checkpoints reported after each stage completes (0.0 - 1.0).
PROGRESS = {
    "preprocess": 0.05,
    "transcribe": 0.35,
    "diarize": 0.55,
    "align": 0.65,
    "summarize": 0.95,
    "export": 1.0,
}

# A no-op callback so callers may omit progress reporting.
ProgressCallback = Callable[[str, float], None]


def _noop(step: str, progress: float) -> None:  # pragma: no cover
    pass


def run_pipeline(
    audio_path: str,
    job_id: str,
    *,
    language: str = "ko",
    num_speakers: Optional[int] = None,
    enable_diarization: bool = False,
    enable_summary: bool = True,
    progress_cb: ProgressCallback = _noop,
) -> dict:
    """Run the full meeting-summarizer pipeline for a single job.

    Args:
        audio_path: Path to the uploaded audio/video file.
        job_id: Unique job identifier; used for the output directory.
        language: Language code ("ko" or "en").
        num_speakers: Known speaker count, or None to auto-detect.
        enable_diarization: Run speaker diarization when True.
        enable_summary: Run LLM summarization when True.
        progress_cb: Called as ``progress_cb(step, progress)`` after
            each stage.

    Returns:
        dict with keys: aligned, transcript_text, summary, exports.
    """
    config = load_config()
    language = language or config["asr"]["language"]

    job_output_dir = OUTPUT_ROOT / job_id
    processed_audio: Optional[str] = None
    temp_files_to_clean: list[Path] = [Path(audio_path)]

    try:
        # --- Stage 1: Preprocess -------------------------------------
        progress_cb("preprocess", 0.0)
        preprocessor = AudioPreprocessor(config)
        processed_audio = preprocessor.process(audio_path)
        temp_files_to_clean.append(Path(processed_audio))
        progress_cb("preprocess", PROGRESS["preprocess"])

        # --- Stage 2: ASR (Speech-to-Text) ---------------------------
        progress_cb("transcribe", PROGRESS["preprocess"])
        transcriber = Transcriber(config)
        try:
            transcription = transcriber.transcribe(
                processed_audio, language=language
            )
        finally:
            transcriber.release()  # H4: free VRAM even on failure
        progress_cb("transcribe", PROGRESS["transcribe"])

        # --- Stage 3: Speaker diarization ----------------------------
        if enable_diarization:
            progress_cb("diarize", PROGRESS["transcribe"])
            from src.diarizer import Diarizer

            diarizer = Diarizer(config)
            try:
                diarization = diarizer.diarize(
                    processed_audio, num_speakers=num_speakers
                )
            finally:
                diarizer.release()  # H4
        else:
            diarization = [
                {"start": s["start"], "end": s["end"], "speaker": "SPEAKER_00"}
                for s in transcription
            ]
        progress_cb("diarize", PROGRESS["diarize"])

        # --- Stage 4: Alignment --------------------------------------
        aligner = Aligner()
        aligned = aligner.align(transcription, diarization)
        transcript_text = aligner.format_transcript(aligned)
        progress_cb("align", PROGRESS["align"])

        # --- Stage 5: LLM summarization ------------------------------
        summary = ""
        if enable_summary:
            progress_cb("summarize", PROGRESS["align"])
            summarizer = Summarizer(config)
            try:
                summary = summarizer.summarize(
                    transcript_text, language=language
                )
            finally:
                summarizer.unload_model()  # H4
        progress_cb("summarize", PROGRESS["summarize"])

        # --- Export --------------------------------------------------
        # H1 / H2: per-job absolute output directory.
        exporter = Exporter(str(job_output_dir))
        exports = exporter.export_all(transcript_text, aligned, summary)
        progress_cb("export", PROGRESS["export"])

        return {
            "aligned": aligned,
            "transcript_text": transcript_text,
            "summary": summary,
            "exports": exports,
        }
    finally:
        # H3: always remove intermediate files (upload + processed wav).
        for path in temp_files_to_clean:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass


def cleanup_job_output(job_id: str) -> None:
    """Remove a job's exported-files directory."""
    job_output_dir = OUTPUT_ROOT / job_id
    if job_output_dir.exists():
        shutil.rmtree(job_output_dir, ignore_errors=True)
