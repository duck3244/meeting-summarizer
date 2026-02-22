"""Integration tests for the meeting-summarizer pipeline."""

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.aligner import Aligner
from src.exporter import Exporter
from src.preprocessor import AudioPreprocessor
from src.summarizer import Summarizer


class TestPreprocessToAlign:
    """전처리 → 정렬까지 통합 테스트 (모델 없이)."""

    def test_preprocess_then_align(
        self, config, sample_wav, sample_transcription, sample_diarization
    ):
        """전처리 후 정렬까지의 흐름 테스트."""
        # Step 1: 전처리
        preprocessor = AudioPreprocessor(config)
        processed = preprocessor.process(sample_wav)
        assert Path(processed).exists()

        # Step 2: 정렬 (ASR/Diarization은 mocked data 사용)
        aligner = Aligner()
        aligned = aligner.align(sample_transcription, sample_diarization)

        assert len(aligned) > 0
        speakers = set(seg["speaker"] for seg in aligned)
        assert "SPEAKER_00" in speakers
        assert "SPEAKER_01" in speakers

        # Step 3: 포맷팅
        transcript_text = aligner.format_transcript(aligned)
        assert "[00:00:00]" in transcript_text


class TestAlignToExport:
    """정렬 → 내보내기 통합 테스트."""

    def test_full_export_pipeline(self, sample_aligned, tmp_path):
        """정렬 데이터로 전체 포맷 내보내기."""
        aligner = Aligner()
        transcript_text = aligner.format_transcript(sample_aligned)

        summary = "### 1. 회의 개요\n- 참석자: SPEAKER_00, SPEAKER_01\n- 주요 주제: 프로젝트 일정 논의"

        exporter = Exporter(str(tmp_path / "output"))
        results = exporter.export_all(
            transcript_text, sample_aligned, summary, filename="integration_test"
        )

        # 모든 포맷이 생성되었는지 확인
        for fmt in ["txt", "docx", "srt", "json"]:
            assert fmt in results
            assert Path(results[fmt]).exists()

        # TXT 내용 확인
        txt_content = Path(results["txt"]).read_text(encoding="utf-8")
        assert "SPEAKER_00" in txt_content
        assert "회의 요약" in txt_content

        # JSON 내용 확인
        json_data = json.loads(Path(results["json"]).read_text(encoding="utf-8"))
        assert len(json_data["transcript"]) == len(sample_aligned)
        assert json_data["summary"] == summary

        # SRT 내용 확인
        srt_content = Path(results["srt"]).read_text(encoding="utf-8")
        assert "-->" in srt_content
        assert "[SPEAKER_00]" in srt_content


class TestSummarizerPipeline:
    """요약 파이프라인 통합 테스트 (모델 mocked)."""

    @patch.object(Summarizer, "_call_transformers")
    def test_summarize_with_aligned_data(self, mock_call, config, sample_aligned):
        """정렬된 데이터로 요약 파이프라인 테스트."""
        mock_call.return_value = (
            "### 1. 회의 개요\n"
            "- 참석자: SPEAKER_00, SPEAKER_01\n"
            "- 주요 주제: 프로젝트 일정 논의\n\n"
            "### 2. 핵심 논의사항\n"
            "- 프로젝트 일정 앞당기기 검토"
        )

        aligner = Aligner()
        transcript_text = aligner.format_transcript(sample_aligned)

        summarizer = Summarizer(config)
        summary = summarizer.summarize(transcript_text, "ko")

        assert "회의 개요" in summary
        assert "핵심 논의사항" in summary

    @patch.object(Summarizer, "_call_transformers")
    def test_end_to_end_mocked(
        self, mock_call, config, sample_wav, sample_transcription,
        sample_diarization, tmp_path
    ):
        """전체 파이프라인 End-to-End 테스트 (ASR/Diarization/LLM mocked)."""
        mock_call.return_value = "## 회의 요약\n프로젝트 일정에 대해 논의함."

        # 1. 전처리
        preprocessor = AudioPreprocessor(config)
        processed = preprocessor.process(sample_wav)
        assert Path(processed).exists()

        # 2. 정렬
        aligner = Aligner()
        aligned = aligner.align(sample_transcription, sample_diarization)
        transcript_text = aligner.format_transcript(aligned)
        assert len(aligned) > 0

        # 3. 요약
        summarizer = Summarizer(config)
        summary = summarizer.summarize(transcript_text, "ko")
        assert len(summary) > 0

        # 4. 내보내기
        exporter = Exporter(str(tmp_path / "e2e_output"))
        results = exporter.export_all(
            transcript_text, aligned, summary, filename="e2e_test"
        )

        for fmt, path in results.items():
            assert Path(path).exists(), f"{fmt} 파일 누락"

        # JSON 검증
        json_data = json.loads(Path(results["json"]).read_text(encoding="utf-8"))
        assert len(json_data["transcript"]) > 0
        assert len(json_data["summary"]) > 0
