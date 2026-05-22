"""ASR module using faster-whisper for speech-to-text conversion."""

from faster_whisper import WhisperModel

from .utils import load_config


class Transcriber:
    """Speech-to-text transcription using faster-whisper."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        asr_cfg = config["asr"]
        self.language = asr_cfg["language"]
        self.beam_size = asr_cfg["beam_size"]
        self.vad_filter = asr_cfg["vad_filter"]
        self.vad_min_silence_ms = asr_cfg["vad_min_silence_ms"]
        self.word_timestamps = asr_cfg["word_timestamps"]

        self.model = WhisperModel(
            asr_cfg["model_size"],
            device=asr_cfg["device"],
            compute_type=asr_cfg["compute_type"]
        )

    def transcribe(self, audio_path: str, language: str = None) -> list[dict]:
        """
        Transcribe audio file to text with timestamps.

        Args:
            audio_path: Path to the WAV audio file.
            language: Language code (e.g., 'ko', 'en'). Defaults to config value.

        Returns:
            List of segment dicts with keys: start, end, text, words.
        """
        lang = language or self.language

        segments, info = self.model.transcribe(
            audio_path,
            language=lang,
            beam_size=self.beam_size,
            word_timestamps=self.word_timestamps,
            vad_filter=self.vad_filter,
            vad_parameters=dict(
                min_silence_duration_ms=self.vad_min_silence_ms
            )
        )

        results = []
        for seg in segments:
            words = []
            if seg.words:
                words = [
                    {
                        "word": w.word.strip(),
                        "start": w.start,
                        "end": w.end,
                    }
                    for w in seg.words
                ]

            results.append({
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
                "words": words,
            })

        return results

    def release(self):
        """Release model from GPU memory."""
        del self.model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
