"""Tests for the summarizer module."""

import pytest
from unittest.mock import patch, MagicMock
from src.summarizer import Summarizer


class TestSummarizerConfig:
    def test_init_loads_config(self, config):
        """config에서 올바르게 초기화되는지 테스트."""
        summarizer = Summarizer(config)
        assert "/" in summarizer.model  # HuggingFace 형식
        assert summarizer.temperature == config["llm"]["temperature"]
        assert summarizer.max_context == config["llm"]["max_context"]

    def test_no_ollama_attributes(self, config):
        """Ollama 관련 속성이 없는지 확인."""
        summarizer = Summarizer(config)
        assert not hasattr(summarizer, "provider")
        assert not hasattr(summarizer, "api_url")
        assert not hasattr(summarizer, "chat_url")

    def test_lazy_model_loading(self, config):
        """모델이 lazy loading 되는지 확인."""
        summarizer = Summarizer(config)
        assert summarizer._model is None
        assert summarizer._tokenizer is None


class TestSummarizerPrompts:
    def test_build_prompt_korean(self, config):
        """한국어 프롬프트 빌드 테스트."""
        summarizer = Summarizer(config)
        transcript = "[00:00:00] SPEAKER_00: 테스트 녹취록입니다."
        prompt = summarizer._build_prompt(transcript, "ko")
        assert "테스트 녹취록입니다" in prompt
        assert "회의" in prompt

    def test_build_prompt_english(self, config):
        """영어 프롬프트 빌드 테스트."""
        summarizer = Summarizer(config)
        transcript = "[00:00:00] SPEAKER_00: Test transcript."
        prompt = summarizer._build_prompt(transcript, "en")
        assert "Test transcript" in prompt
        assert "meeting" in prompt.lower() or "Meeting" in prompt

    def test_build_prompt_fallback(self, config, tmp_path):
        """프롬프트 파일이 없을 때 fallback 테스트."""
        summarizer = Summarizer(config)
        summarizer.prompts_dir = tmp_path  # 빈 디렉토리
        transcript = "테스트"
        prompt = summarizer._build_prompt(transcript, "ko")
        assert "전문 회의록 작성자" in prompt
        assert "테스트" in prompt

    def test_build_chunk_prompt_korean(self, config):
        """Map 단계 한국어 청크 프롬프트 테스트."""
        summarizer = Summarizer(config)
        prompt = summarizer._build_chunk_prompt("내용", 1, 3, "ko")
        assert "3개 부분 중 1번째" in prompt

    def test_build_chunk_prompt_english(self, config):
        """Map 단계 영어 청크 프롬프트 테스트."""
        summarizer = Summarizer(config)
        prompt = summarizer._build_chunk_prompt("content", 2, 5, "en")
        assert "part 2 of 5" in prompt

    def test_build_reduce_prompt_korean(self, config):
        """Reduce 단계 한국어 프롬프트 테스트."""
        summarizer = Summarizer(config)
        prompt = summarizer._build_reduce_prompt("요약 내용", "ko")
        assert "통합" in prompt
        assert "요약 내용" in prompt

    def test_build_reduce_prompt_english(self, config):
        """Reduce 단계 영어 프롬프트 테스트."""
        summarizer = Summarizer(config)
        prompt = summarizer._build_reduce_prompt("summary content", "en")
        assert "Combine" in prompt
        assert "summary content" in prompt


class TestSummarizerInference:
    @patch.object(Summarizer, "_call_transformers")
    def test_summarize_calls_transformers(self, mock_call, config):
        """summarize()가 transformers 백엔드를 호출하는지 테스트."""
        mock_call.return_value = "요약 결과"
        summarizer = Summarizer(config)
        result = summarizer.summarize("짧은 녹취록", "ko")
        assert result == "요약 결과"
        mock_call.assert_called_once()

    @patch.object(Summarizer, "_call_llm")
    def test_summarize_long_uses_map_reduce(self, mock_call, config):
        """긴 녹취록에서 Map-Reduce 전략이 사용되는지 테스트."""
        mock_call.return_value = "부분 요약"
        summarizer = Summarizer(config)
        # max_context * 2보다 긴 텍스트 생성
        long_transcript = "\n".join(
            [f"[00:00:{i:02d}] SPEAKER_00: 긴 내용 {i}" for i in range(5000)]
        )
        summarizer.summarize(long_transcript, "ko")
        # Map + Reduce로 여러 번 호출되어야 함
        assert mock_call.call_count > 1

    @patch.object(Summarizer, "_load_model")
    def test_call_transformers_generates(self, mock_load, config):
        """Transformers 호출 흐름 테스트 (모델 mocked)."""
        import torch

        summarizer = Summarizer(config)

        # Mock tokenized inputs (BatchEncoding-like object with .to())
        mock_inputs = MagicMock()
        mock_inputs.__getitem__ = lambda self, key: torch.tensor([[1, 2, 3]])
        mock_inputs.to.return_value = mock_inputs

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "formatted prompt"
        mock_tokenizer.return_value = mock_inputs
        mock_tokenizer.decode.return_value = "생성된 요약"

        # Mock model
        mock_model = MagicMock()
        mock_model.device = torch.device("cpu")
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5, 6]])

        summarizer._tokenizer = mock_tokenizer
        summarizer._model = mock_model

        result = summarizer._call_transformers("test prompt")
        assert result == "생성된 요약"
        mock_tokenizer.apply_chat_template.assert_called_once()
        mock_model.generate.assert_called_once()

    def test_unload_model(self, config):
        """모델 해제 테스트."""
        summarizer = Summarizer(config)
        summarizer._model = MagicMock()
        summarizer._tokenizer = MagicMock()

        with patch("torch.cuda.empty_cache") as mock_cache:
            summarizer.unload_model()
            assert summarizer._model is None
            assert summarizer._tokenizer is None
            mock_cache.assert_called_once()
