"""CLI entry point for Meeting Summarizer."""

import argparse
import sys
import time

import torch

from src.utils import load_config, format_timestamp
from src.preprocessor import AudioPreprocessor
from src.transcriber import Transcriber
from src.aligner import Aligner
from src.summarizer import Summarizer
from src.exporter import Exporter


def main():
    parser = argparse.ArgumentParser(
        description="Meeting Summarizer - Transcribe, diarize, and summarize meetings"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Input audio/video file path"
    )
    parser.add_argument(
        "--language", "-l", default=None, help="Language code (ko, en). Default: from config"
    )
    parser.add_argument(
        "--num-speakers", "-n", type=int, default=None,
        help="Number of speakers (auto-detect if not set)"
    )
    parser.add_argument(
        "--output", "-o", default="output", help="Output directory"
    )
    parser.add_argument(
        "--format", "-f", nargs="+", default=["txt", "docx", "srt", "json"],
        help="Export formats (txt, docx, srt, json)"
    )
    parser.add_argument(
        "--no-summary", action="store_true", help="Skip LLM summarization"
    )
    parser.add_argument(
        "--no-diarization", action="store_true",
        help="Skip speaker diarization (all speech assigned to single speaker)"
    )
    parser.add_argument(
        "--config", "-c", default=None, help="Path to config.yaml"
    )

    args = parser.parse_args()
    config = load_config(args.config)

    language = args.language or config["asr"]["language"]
    total_start = time.time()

    # Phase 1: Preprocessing
    print("[1/5] Preprocessing audio...")
    preprocessor = AudioPreprocessor(config)
    audio_path = preprocessor.process(args.input)
    audio_info = preprocessor.get_audio_info(audio_path)
    duration = audio_info["duration"]
    print(f"  Audio duration: {format_timestamp(duration)}")

    # Phase 2: ASR (Speech-to-Text)
    print("[2/5] Transcribing audio (faster-whisper)...")
    t0 = time.time()
    transcriber = Transcriber(config)
    transcription = transcriber.transcribe(audio_path, language=language)
    transcriber.release()
    print(f"  Transcription done in {time.time() - t0:.1f}s ({len(transcription)} segments)")

    # Phase 3: Speaker Diarization
    if not args.no_diarization:
        print("[3/5] Speaker diarization (pyannote)...")
        t0 = time.time()
        from src.diarizer import Diarizer
        diarizer = Diarizer(config)
        diarization = diarizer.diarize(audio_path, num_speakers=args.num_speakers)
        diarizer.release()

        speakers = set(d["speaker"] for d in diarization)
        print(f"  Diarization done in {time.time() - t0:.1f}s ({len(speakers)} speakers)")
    else:
        print("[3/5] Skipping diarization (--no-diarization)")
        diarization = [
            {"start": seg["start"], "end": seg["end"], "speaker": "SPEAKER_00"}
            for seg in transcription
        ]

    # Phase 4: Alignment
    print("[4/5] Aligning transcript with speakers...")
    aligner = Aligner()
    aligned = aligner.align(transcription, diarization)
    transcript_text = aligner.format_transcript(aligned)
    print(f"  Aligned {len(aligned)} segments")

    # Phase 5: LLM Summarization
    summary = ""
    if not args.no_summary:
        print("[5/5] Generating summary (LLM)...")
        t0 = time.time()
        summarizer = Summarizer(config)
        summary = summarizer.summarize(transcript_text, language=language)
        summarizer.unload_model()
        print(f"  Summary generated in {time.time() - t0:.1f}s")
    else:
        print("[5/5] Skipping summarization (--no-summary)")

    # Export
    print("\nExporting results...")
    exporter = Exporter(args.output)
    input_stem = args.input.rsplit("/", 1)[-1].rsplit(".", 1)[0]

    exported = {}
    if "txt" in args.format:
        exported["txt"] = exporter.export_txt(transcript_text, summary, input_stem)
    if "docx" in args.format:
        exported["docx"] = exporter.export_docx(transcript_text, summary, input_stem)
    if "srt" in args.format:
        exported["srt"] = exporter.export_srt(aligned, filename=input_stem)
    if "json" in args.format:
        exported["json"] = exporter.export_json(aligned, summary, filename=input_stem)

    total_time = time.time() - total_start
    print(f"\nDone! Total time: {total_time:.1f}s")
    for fmt, path in exported.items():
        print(f"  [{fmt.upper()}] {path}")


if __name__ == "__main__":
    main()
