"""Tests for the utils module."""

import pytest
from src.utils import load_config, format_timestamp, format_srt_timestamp, ensure_dir


class TestLoadConfig:
    def test_loads_default_config(self):
        config = load_config()
        assert "asr" in config
        assert "diarization" in config
        assert "llm" in config
        assert "preprocessing" in config
        assert "export" in config

    def test_asr_config_fields(self):
        config = load_config()
        asr = config["asr"]
        assert "model_size" in asr
        assert "device" in asr
        assert "language" in asr
        assert "beam_size" in asr

    def test_llm_config_no_ollama_fields(self):
        """Ollama 관련 필드가 제거되었는지 확인."""
        config = load_config()
        llm = config["llm"]
        assert "provider" not in llm
        assert "ollama_url" not in llm
        assert "model" in llm
        assert "temperature" in llm
        assert "max_context" in llm

    def test_llm_model_is_huggingface_format(self):
        """모델명이 HuggingFace 형식 (org/model)인지 확인."""
        config = load_config()
        model = config["llm"]["model"]
        assert "/" in model, f"Model name should be HuggingFace format (org/model), got: {model}"

    def test_invalid_config_path(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")


class TestFormatTimestamp:
    def test_zero(self):
        assert format_timestamp(0) == "00:00:00"

    def test_seconds_only(self):
        assert format_timestamp(45) == "00:00:45"

    def test_minutes_and_seconds(self):
        assert format_timestamp(125) == "00:02:05"

    def test_hours(self):
        assert format_timestamp(3661) == "01:01:01"

    def test_fractional_seconds(self):
        assert format_timestamp(3.7) == "00:00:03"


class TestFormatSrtTimestamp:
    def test_zero(self):
        assert format_srt_timestamp(0) == "00:00:00,000"

    def test_with_milliseconds(self):
        assert format_srt_timestamp(1.5) == "00:00:01,500"

    def test_full_format(self):
        result = format_srt_timestamp(3723.456)
        assert result == "01:02:03,456"


class TestEnsureDir:
    def test_creates_directory(self, tmp_path):
        new_dir = str(tmp_path / "new_subdir")
        ensure_dir(new_dir)
        assert (tmp_path / "new_subdir").is_dir()

    def test_existing_directory(self, tmp_path):
        ensure_dir(str(tmp_path))  # Should not raise
