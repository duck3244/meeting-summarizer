"""Speaker diarization module using SpeechBrain ECAPA-TDNN embeddings."""

import torch
import torchaudio
import numpy as np
from sklearn.cluster import AgglomerativeClustering

# Compatibility shims for speechbrain 1.0.x:
# 1) torchaudio 2.6+ removed list_audio_backends()
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["ffmpeg"]
# 2) huggingface_hub 0.24+ removed the deprecated use_auth_token kwarg
#    that speechbrain still passes to hf_hub_download().
# 3) huggingface_hub switched from requests to httpx, so 404s raise
#    RemoteEntryNotFoundError (httpx.HTTPError) instead of
#    requests.exceptions.HTTPError that speechbrain expects.
import speechbrain.utils.fetching as _sb_fetching
import huggingface_hub as _hf_hub
from requests.exceptions import HTTPError as _RequestsHTTPError
_orig_hf_hub_download = _hf_hub.hf_hub_download

def _patched_hf_hub_download(*args, **kwargs):
    kwargs.pop("use_auth_token", None)
    try:
        return _orig_hf_hub_download(*args, **kwargs)
    except _hf_hub.errors.EntryNotFoundError as e:
        raise _RequestsHTTPError(
            f"404 Client Error: {e}", response=None
        ) from e

_sb_fetching.huggingface_hub.hf_hub_download = _patched_hf_hub_download

from speechbrain.inference.speaker import EncoderClassifier

from .utils import load_config


class Diarizer:
    """Speaker diarization using SpeechBrain embeddings + agglomerative clustering."""

    def __init__(self, config: dict = None):
        if config is None:
            config = load_config()
        diar_cfg = config["diarization"]

        self.device = torch.device(diar_cfg["device"])
        self.encoder = EncoderClassifier.from_hparams(
            source=diar_cfg["model"],
            run_opts={"device": str(self.device)},
        )

        self.num_speakers = diar_cfg.get("num_speakers")
        self.min_segment_duration = diar_cfg.get("min_segment_duration", 0.3)
        self.window_duration = diar_cfg.get("window_duration", 1.5)
        self.step_duration = diar_cfg.get("step_duration", 0.75)

    def diarize(
        self,
        audio_path: str,
        num_speakers: int = None,
    ) -> list[dict]:
        """
        Perform speaker diarization on audio file.

        Args:
            audio_path: Path to the WAV audio file.
            num_speakers: Exact number of speakers (if known).

        Returns:
            List of dicts with keys: start, end, speaker.
        """
        waveform, sample_rate = torchaudio.load(audio_path)

        # Convert to mono if needed
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        # Sliding window segmentation
        segments, embeddings = self._extract_embeddings(waveform, sample_rate)

        if len(segments) == 0:
            return []

        n_speakers = num_speakers or self.num_speakers or 2

        # Single segment or fewer segments than speakers
        if len(segments) <= n_speakers:
            for i, seg in enumerate(segments):
                seg["speaker"] = f"SPEAKER_{i:02d}"
            return self._merge_short_segments(segments)

        # L2-normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        embeddings = embeddings / norms

        # Agglomerative clustering
        clustering = AgglomerativeClustering(
            n_clusters=n_speakers,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(embeddings)

        for seg, label in zip(segments, labels):
            seg["speaker"] = f"SPEAKER_{label:02d}"

        # Merge adjacent same-speaker segments
        segments = self._merge_adjacent_segments(segments)
        segments = self._merge_short_segments(segments)
        return segments

    def _extract_embeddings(
        self, waveform: torch.Tensor, sample_rate: int
    ) -> tuple[list[dict], np.ndarray]:
        """Extract speaker embeddings for sliding window segments."""
        duration = waveform.shape[1] / sample_rate
        window_samples = int(self.window_duration * sample_rate)
        step_samples = int(self.step_duration * sample_rate)

        segments = []
        embeddings = []

        pos = 0
        while pos < waveform.shape[1]:
            end_pos = min(pos + window_samples, waveform.shape[1])
            chunk = waveform[:, pos:end_pos]

            # Skip very short chunks
            if chunk.shape[1] < sample_rate * 0.2:
                break

            start_time = pos / sample_rate
            end_time = end_pos / sample_rate

            with torch.no_grad():
                embedding = self.encoder.encode_batch(chunk.to(self.device))
                embeddings.append(embedding.squeeze().cpu().numpy())

            segments.append({"start": start_time, "end": end_time})
            pos += step_samples

        if not embeddings:
            return [], np.array([])

        return segments, np.stack(embeddings)

    @staticmethod
    def _merge_adjacent_segments(segments: list[dict]) -> list[dict]:
        """Merge adjacent segments with the same speaker."""
        if not segments:
            return segments

        merged = [segments[0].copy()]
        for seg in segments[1:]:
            if seg["speaker"] == merged[-1]["speaker"]:
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(seg.copy())
        return merged

    def _merge_short_segments(self, segments: list[dict]) -> list[dict]:
        """Merge very short speaker segments into previous speaker's segment."""
        if not segments:
            return segments

        merged = [segments[0]]
        for seg in segments[1:]:
            duration = seg["end"] - seg["start"]
            if duration < self.min_segment_duration and merged:
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(seg)
        return merged

    def release(self):
        """Release model from GPU memory."""
        del self.encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
