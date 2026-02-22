"""LLM summarization module using HuggingFace Transformers backend."""

from pathlib import Path

from .utils import load_config


class Summarizer:
    """Meeting transcript summarizer using LLM."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        llm_cfg = config["llm"]

        self.model = llm_cfg["model"]
        self.temperature = llm_cfg["temperature"]
        self.max_context = llm_cfg["max_context"]
        self.chunk_minutes = llm_cfg["chunk_duration_minutes"]

        self._tokenizer = None
        self._model = None

        self.prompts_dir = Path(__file__).parent.parent / "prompts"

    def summarize(self, transcript: str, language: str = "ko") -> str:
        """
        Summarize a meeting transcript.

        Args:
            transcript: Formatted transcript text with speaker labels.
            language: Language code ('ko' or 'en').

        Returns:
            Structured meeting summary string.
        """
        # Check if transcript is too long and needs chunking
        if len(transcript) > self.max_context * 2:
            return self._summarize_long(transcript, language)

        prompt = self._build_prompt(transcript, language)
        return self._call_llm(prompt)

    def _summarize_long(self, transcript: str, language: str) -> str:
        """Handle long transcripts using Map-Reduce strategy."""
        lines = transcript.split("\n")
        chunk_size = len(lines) // max(1, len(transcript) // (self.max_context * 2)) + 1
        chunks = [
            "\n".join(lines[i:i + chunk_size])
            for i in range(0, len(lines), chunk_size)
        ]

        # Map: summarize each chunk
        partial_summaries = []
        for i, chunk in enumerate(chunks, 1):
            prompt = self._build_chunk_prompt(chunk, i, len(chunks), language)
            summary = self._call_llm(prompt)
            partial_summaries.append(summary)

        # Reduce: combine all partial summaries
        combined = "\n\n---\n\n".join(partial_summaries)
        reduce_prompt = self._build_reduce_prompt(combined, language)
        return self._call_llm(reduce_prompt)

    def _call_llm(self, prompt: str) -> str:
        """Send prompt to LLM and return response."""
        return self._call_transformers(prompt)

    def _load_model(self):
        """Load model and tokenizer (lazy, one-time initialization)."""
        if self._model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )

        self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model,
            quantization_config=quantization_config,
            device_map="auto",
        )

    def _call_transformers(self, prompt: str) -> str:
        """Call HuggingFace Transformers model directly."""
        import torch

        self._load_model()

        messages = [
            {"role": "system", "content": "You are a professional meeting minutes writer."},
            {"role": "user", "content": prompt},
        ]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=2048,
                temperature=self.temperature,
                do_sample=True,
                repetition_penalty=1.3,
            )

        response = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        return response

    def unload_model(self):
        """Explicitly unload model to free GPU memory."""
        import torch

        del self._model, self._tokenizer
        self._model = None
        self._tokenizer = None
        torch.cuda.empty_cache()

    def _build_prompt(self, transcript: str, language: str) -> str:
        """Build summarization prompt from template."""
        prompt_file = self.prompts_dir / f"summarize_{language}.txt"
        if prompt_file.exists():
            template = prompt_file.read_text(encoding="utf-8")
            return template.replace("{transcript}", transcript)

        # Fallback Korean prompt
        return (
            "당신은 전문 회의록 작성자입니다. "
            "아래 회의 녹취록을 분석하여 다음 형식으로 요약해주세요.\n\n"
            "## 요약 형식\n\n"
            "### 1. 회의 개요\n- 참석자: (화자 목록)\n- 주요 주제: (1~2문장)\n\n"
            "### 2. 핵심 논의사항\n- 안건별로 정리 (각 안건당 2~3문장)\n\n"
            "### 3. 결정사항\n- 회의에서 확정된 사항 (번호 리스트)\n\n"
            "### 4. 액션아이템\n- 담당자 | 할 일 | 기한 (테이블 형식)\n\n"
            "### 5. 다음 회의 안건 (있는 경우)\n\n"
            "---\n\n## 회의 녹취록\n\n"
            f"{transcript}"
        )

    def _build_chunk_prompt(
        self, chunk: str, chunk_num: int, total_chunks: int, language: str
    ) -> str:
        """Build prompt for a single chunk in Map phase."""
        if language == "ko":
            return (
                f"다음은 회의 녹취록의 {total_chunks}개 부분 중 {chunk_num}번째입니다. "
                "이 부분의 핵심 내용을 요약해주세요.\n\n"
                f"{chunk}"
            )
        return (
            f"This is part {chunk_num} of {total_chunks} of a meeting transcript. "
            f"Summarize the key points.\n\n{chunk}"
        )

    def _build_reduce_prompt(self, combined_summaries: str, language: str) -> str:
        """Build prompt for Reduce phase combining partial summaries."""
        if language == "ko":
            return (
                "다음은 회의의 각 부분 요약입니다. "
                "이를 통합하여 아래 형식으로 최종 요약을 작성해주세요.\n\n"
                "### 1. 회의 개요\n- 참석자: (화자 목록)\n- 주요 주제: (1~2문장)\n\n"
                "### 2. 핵심 논의사항\n- 안건별로 정리\n\n"
                "### 3. 결정사항\n- 확정된 사항 리스트\n\n"
                "### 4. 액션아이템\n- 담당자 | 할 일 | 기한\n\n"
                "### 5. 다음 회의 안건 (있는 경우)\n\n"
                f"---\n\n## 부분 요약들\n\n{combined_summaries}"
            )
        return (
            "Below are partial summaries of a meeting. "
            "Combine them into a final structured summary:\n\n"
            "### 1. Meeting Overview\n### 2. Key Discussion Points\n"
            "### 3. Decisions Made\n### 4. Action Items\n"
            "### 5. Next Meeting Agenda (if any)\n\n"
            f"---\n\n## Partial Summaries\n\n{combined_summaries}"
        )
