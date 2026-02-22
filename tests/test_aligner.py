"""Tests for the aligner module."""

import pytest
from src.aligner import Aligner


class TestAligner:
    def setup_method(self):
        self.aligner = Aligner()

    def test_align_basic(self, sample_transcription, sample_diarization):
        """기본 정렬 테스트."""
        aligned = self.aligner.align(sample_transcription, sample_diarization)
        assert len(aligned) > 0
        for seg in aligned:
            assert "start" in seg
            assert "end" in seg
            assert "speaker" in seg
            assert "text" in seg

    def test_align_speaker_assignment(self):
        """화자 할당 정확도 테스트."""
        transcription = [
            {"start": 0.0, "end": 3.0, "text": "First speaker text.", "words": []},
            {"start": 4.0, "end": 7.0, "text": "Second speaker text.", "words": []},
        ]
        diarization = [
            {"start": 0.0, "end": 3.5, "speaker": "SPEAKER_00"},
            {"start": 3.5, "end": 8.0, "speaker": "SPEAKER_01"},
        ]

        aligned = self.aligner.align(transcription, diarization)
        assert len(aligned) == 2
        assert aligned[0]["speaker"] == "SPEAKER_00"
        assert aligned[1]["speaker"] == "SPEAKER_01"

    def test_align_overlap_picks_max(self):
        """겹치는 구간에서 최대 overlap 화자 선택."""
        transcription = [
            {"start": 2.0, "end": 5.0, "text": "Overlapping.", "words": []},
        ]
        diarization = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},  # 1s overlap
            {"start": 3.0, "end": 7.0, "speaker": "SPEAKER_01"},  # 2s overlap
        ]

        aligned = self.aligner.align(transcription, diarization)
        assert aligned[0]["speaker"] == "SPEAKER_01"

    def test_merge_consecutive_same_speaker(self):
        """동일 화자의 연속 세그먼트 병합 테스트."""
        transcription = [
            {"start": 0.0, "end": 2.0, "text": "Part one.", "words": []},
            {"start": 2.0, "end": 4.0, "text": "Part two.", "words": []},
            {"start": 5.0, "end": 7.0, "text": "Different speaker.", "words": []},
        ]
        diarization = [
            {"start": 0.0, "end": 4.5, "speaker": "SPEAKER_00"},
            {"start": 4.5, "end": 8.0, "speaker": "SPEAKER_01"},
        ]

        aligned = self.aligner.align(transcription, diarization)
        assert len(aligned) == 2
        assert "Part one. Part two." in aligned[0]["text"]
        assert aligned[0]["speaker"] == "SPEAKER_00"
        assert aligned[1]["speaker"] == "SPEAKER_01"

    def test_empty_input(self):
        """빈 입력 테스트."""
        assert self.aligner.align([], []) == []

    def test_unknown_speaker(self):
        """매칭되는 화자가 없을 때 UNKNOWN 할당."""
        transcription = [
            {"start": 10.0, "end": 12.0, "text": "No match.", "words": []},
        ]
        diarization = [
            {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
        ]

        aligned = self.aligner.align(transcription, diarization)
        assert aligned[0]["speaker"] == "UNKNOWN"

    def test_format_transcript(self, sample_aligned):
        """녹취록 포맷팅 테스트."""
        text = self.aligner.format_transcript(sample_aligned)
        assert "[00:00:00] SPEAKER_00:" in text
        assert "[00:00:03] SPEAKER_01:" in text
        assert "안녕하세요" in text

    def test_format_transcript_with_names(self, sample_aligned):
        """커스텀 화자 이름 적용 테스트."""
        names = {"SPEAKER_00": "김팀장", "SPEAKER_01": "이대리"}
        text = self.aligner.format_transcript(sample_aligned, speaker_names=names)
        assert "김팀장:" in text
        assert "이대리:" in text
        assert "SPEAKER_00" not in text

    def test_format_transcript_empty(self):
        """빈 세그먼트 포맷팅 테스트."""
        text = self.aligner.format_transcript([])
        assert text == ""
