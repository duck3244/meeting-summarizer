"""Tests for the preprocessor module."""

import wave
import pytest
from src.preprocessor import AudioPreprocessor


class TestAudioPreprocessor:
    def test_process_wav(self, config, sample_wav):
        """WAV 파일 전처리 테스트."""
        preprocessor = AudioPreprocessor(config)
        output = preprocessor.process(sample_wav)

        # 출력 파일이 존재하는지 확인
        from pathlib import Path
        assert Path(output).exists()

        # 16kHz mono WAV인지 확인
        with wave.open(output, "r") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2

    def test_process_stereo_to_mono(self, config, sample_stereo_wav):
        """스테레오 → 모노 변환 테스트."""
        preprocessor = AudioPreprocessor(config)
        output = preprocessor.process(sample_stereo_wav)

        with wave.open(output, "r") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000

    def test_process_mp3(self, config, sample_mp3):
        """MP3 파일 전처리 테스트."""
        preprocessor = AudioPreprocessor(config)
        output = preprocessor.process(sample_mp3)

        with wave.open(output, "r") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1

    def test_file_not_found(self, config):
        """존재하지 않는 파일 처리 테스트."""
        preprocessor = AudioPreprocessor(config)
        with pytest.raises(FileNotFoundError):
            preprocessor.process("/nonexistent/audio.wav")

    def test_unsupported_format(self, config, tmp_path):
        """지원하지 않는 포맷 처리 테스트."""
        fake_file = tmp_path / "test.xyz"
        fake_file.write_text("not audio")
        preprocessor = AudioPreprocessor(config)
        with pytest.raises(ValueError, match="Unsupported format"):
            preprocessor.process(str(fake_file))

    def test_get_audio_info(self, config, sample_wav):
        """오디오 정보 조회 테스트."""
        preprocessor = AudioPreprocessor(config)
        info = preprocessor.get_audio_info(sample_wav)
        assert "duration" in info
        assert info["duration"] > 0
        assert abs(info["duration"] - 3.0) < 0.1
