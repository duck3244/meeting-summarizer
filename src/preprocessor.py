"""Audio preprocessing module using FFmpeg."""

import subprocess
import shutil
from pathlib import Path

from .utils import load_config, ensure_dir


class AudioPreprocessor:
    """Preprocess audio/video files for ASR and diarization."""

    SUPPORTED_FORMATS = {
        "mp3", "wav", "flac", "ogg", "mp4", "webm", "m4a", "avi"
    }

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        self.sample_rate = config["preprocessing"]["sample_rate"]
        self.channels = config["preprocessing"]["channels"]
        self.temp_dir = Path(__file__).parent.parent / "temp"
        ensure_dir(str(self.temp_dir))

        if not shutil.which("ffmpeg"):
            raise RuntimeError(
                "FFmpeg not found. Install with: sudo apt install -y ffmpeg"
            )

    def process(self, input_path: str) -> str:
        """
        Convert input audio/video to 16kHz mono WAV.

        Args:
            input_path: Path to the input audio/video file.

        Returns:
            Path to the processed WAV file.
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        suffix = input_path.suffix.lstrip(".").lower()
        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {suffix}. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_FORMATS))}"
            )

        output_path = self.temp_dir / f"{input_path.stem}_processed.wav"

        cmd = [
            "ffmpeg", "-i", str(input_path),
            "-ar", str(self.sample_rate),
            "-ac", str(self.channels),
            "-acodec", "pcm_s16le",
            "-y",
            str(output_path)
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg error: {result.stderr}")

        return str(output_path)

    def get_audio_info(self, audio_path: str) -> dict:
        """Get audio file information using ffprobe."""
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            str(audio_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe error: {result.stderr}")

        import json
        info = json.loads(result.stdout)
        duration = float(info.get("format", {}).get("duration", 0))
        return {"duration": duration, "path": audio_path}
