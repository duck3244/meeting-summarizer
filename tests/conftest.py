"""Shared test fixtures for meeting-summarizer tests."""

import os
import struct
import tempfile
import wave
from pathlib import Path

import pytest

# Project root
ROOT = Path(__file__).parent.parent


@pytest.fixture
def config():
    """Load the project config."""
    from src.utils import load_config
    return load_config()


@pytest.fixture
def sample_wav(tmp_path):
    """Generate a 3-second 16kHz mono WAV with a 440Hz sine tone."""
    import math

    sample_rate = 16000
    duration = 3.0
    frequency = 440.0
    n_samples = int(sample_rate * duration)

    wav_path = tmp_path / "test_audio.wav"
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            sample = int(16000 * math.sin(2 * math.pi * frequency * i / sample_rate))
            wf.writeframes(struct.pack("<h", sample))

    return str(wav_path)


@pytest.fixture
def sample_stereo_wav(tmp_path):
    """Generate a 2-second 44.1kHz stereo WAV (needs preprocessing)."""
    import math

    sample_rate = 44100
    duration = 2.0
    n_samples = int(sample_rate * duration)

    wav_path = tmp_path / "test_stereo.wav"
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            sample = int(8000 * math.sin(2 * math.pi * 440 * i / sample_rate))
            wf.writeframes(struct.pack("<hh", sample, sample))

    return str(wav_path)


@pytest.fixture
def sample_mp3(tmp_path, sample_wav):
    """Convert sample WAV to MP3 using FFmpeg."""
    import subprocess

    mp3_path = tmp_path / "test_audio.mp3"
    result = subprocess.run(
        ["ffmpeg", "-i", sample_wav, "-y", str(mp3_path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        pytest.skip("ffmpeg failed to create MP3")
    return str(mp3_path)


@pytest.fixture
def sample_transcription():
    """Sample ASR output segments."""
    return [
        {"start": 0.0, "end": 3.0, "text": "안녕하세요 오늘 회의를 시작하겠습니다.", "words": []},
        {"start": 3.5, "end": 6.0, "text": "네 준비되었습니다.", "words": []},
        {"start": 7.0, "end": 11.0, "text": "첫 번째 안건은 프로젝트 일정입니다.", "words": []},
        {"start": 12.0, "end": 15.0, "text": "일정을 좀 더 앞당길 수 있을까요?", "words": []},
        {"start": 16.0, "end": 20.0, "text": "검토 후에 말씀드리겠습니다.", "words": []},
    ]


@pytest.fixture
def sample_diarization():
    """Sample diarization output segments."""
    return [
        {"start": 0.0, "end": 3.2, "speaker": "SPEAKER_00"},
        {"start": 3.2, "end": 6.5, "speaker": "SPEAKER_01"},
        {"start": 6.5, "end": 11.5, "speaker": "SPEAKER_00"},
        {"start": 11.5, "end": 15.5, "speaker": "SPEAKER_01"},
        {"start": 15.5, "end": 20.5, "speaker": "SPEAKER_00"},
    ]


@pytest.fixture
def sample_aligned():
    """Sample aligned segments (post-alignment)."""
    return [
        {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00",
         "text": "안녕하세요 오늘 회의를 시작하겠습니다."},
        {"start": 3.5, "end": 6.0, "speaker": "SPEAKER_01",
         "text": "네 준비되었습니다."},
        {"start": 7.0, "end": 11.0, "speaker": "SPEAKER_00",
         "text": "첫 번째 안건은 프로젝트 일정입니다."},
        {"start": 12.0, "end": 15.0, "speaker": "SPEAKER_01",
         "text": "일정을 좀 더 앞당길 수 있을까요?"},
        {"start": 16.0, "end": 20.0, "speaker": "SPEAKER_00",
         "text": "검토 후에 말씀드리겠습니다."},
    ]
