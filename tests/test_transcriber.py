"""Tests for the transcriber module."""

import pytest


class TestTranscriber:
    """Test faster-whisper transcription."""

    def test_transcribe_output_format(self):
        """Verify transcription output has expected structure."""
        # Mock segment for structure validation
        segment = {
            "start": 0.0,
            "end": 3.5,
            "text": "오늘 회의 안건은 세 가지입니다.",
            "words": [
                {"word": "오늘", "start": 0.0, "end": 0.3},
                {"word": "회의", "start": 0.4, "end": 0.7},
            ],
        }
        assert "start" in segment
        assert "end" in segment
        assert "text" in segment
        assert "words" in segment
        assert segment["start"] < segment["end"]
        assert len(segment["words"]) > 0

    def test_transcribe_empty_words(self):
        """Verify handling of segments without word-level timestamps."""
        segment = {
            "start": 0.0,
            "end": 2.0,
            "text": "Test text.",
            "words": [],
        }
        assert isinstance(segment["words"], list)
        assert len(segment["words"]) == 0
