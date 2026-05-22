"""Tests for the diarizer module."""

from unittest.mock import patch, MagicMock

import numpy as np
import pytest


class TestDiarizerOutputFormat:
    def test_diarization_segment_structure(self):
        """화자 분리 출력 구조 테스트."""
        segment = {
            "start": 0.0,
            "end": 3.5,
            "speaker": "SPEAKER_00",
        }
        assert "start" in segment
        assert "end" in segment
        assert "speaker" in segment
        assert segment["start"] < segment["end"]
        assert segment["speaker"].startswith("SPEAKER_")


class TestMergeShortSegments:
    def test_merge_short_segments(self):
        """짧은 세그먼트 병합 로직 테스트."""
        segments = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
            {"start": 3.0, "end": 3.1, "speaker": "SPEAKER_01"},  # 0.1s, too short
            {"start": 3.1, "end": 6.0, "speaker": "SPEAKER_00"},
        ]

        min_duration = 0.3
        merged = [segments[0]]
        for seg in segments[1:]:
            duration = seg["end"] - seg["start"]
            if duration < min_duration and merged:
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(seg)

        assert len(merged) == 2
        assert merged[0]["end"] == 3.1
        assert merged[1]["start"] == 3.1

    def test_no_merge_when_long_enough(self):
        """충분히 긴 세그먼트는 병합되지 않는지 확인."""
        segments = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
            {"start": 3.0, "end": 5.0, "speaker": "SPEAKER_01"},  # 2s, long enough
            {"start": 5.0, "end": 8.0, "speaker": "SPEAKER_00"},
        ]

        min_duration = 0.3
        merged = [segments[0]]
        for seg in segments[1:]:
            duration = seg["end"] - seg["start"]
            if duration < min_duration and merged:
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(seg)

        assert len(merged) == 3

    def test_empty_segments(self):
        """빈 세그먼트 리스트 처리 테스트."""
        from src.diarizer import Diarizer
        result = Diarizer._merge_short_segments(None, [])
        assert result == []


class TestMergeAdjacentSegments:
    def test_merge_same_speaker(self):
        """인접한 동일 화자 세그먼트 병합 테스트."""
        from src.diarizer import Diarizer

        segments = [
            {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"},
            {"start": 1.5, "end": 3.0, "speaker": "SPEAKER_00"},
            {"start": 3.0, "end": 4.5, "speaker": "SPEAKER_01"},
        ]
        merged = Diarizer._merge_adjacent_segments(segments)
        assert len(merged) == 2
        assert merged[0]["start"] == 0.0
        assert merged[0]["end"] == 3.0
        assert merged[0]["speaker"] == "SPEAKER_00"
        assert merged[1]["speaker"] == "SPEAKER_01"

    def test_no_merge_different_speakers(self):
        """다른 화자 세그먼트는 병합하지 않는지 확인."""
        from src.diarizer import Diarizer

        segments = [
            {"start": 0.0, "end": 1.5, "speaker": "SPEAKER_00"},
            {"start": 1.5, "end": 3.0, "speaker": "SPEAKER_01"},
            {"start": 3.0, "end": 4.5, "speaker": "SPEAKER_00"},
        ]
        merged = Diarizer._merge_adjacent_segments(segments)
        assert len(merged) == 3

    def test_empty_segments(self):
        """빈 세그먼트 리스트 처리."""
        from src.diarizer import Diarizer
        assert Diarizer._merge_adjacent_segments([]) == []


class TestClusteringLogic:
    def test_clustering_assigns_speakers(self):
        """클러스터링이 화자를 올바르게 할당하는지 테스트."""
        from sklearn.cluster import AgglomerativeClustering

        # Create two distinct clusters of embeddings
        rng = np.random.RandomState(42)
        cluster_a = rng.randn(5, 192) + np.array([1.0] * 192)
        cluster_b = rng.randn(5, 192) + np.array([-1.0] * 192)
        embeddings = np.vstack([cluster_a, cluster_b])

        # L2-normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        clustering = AgglomerativeClustering(
            n_clusters=2, metric="cosine", linkage="average"
        )
        labels = clustering.fit_predict(embeddings)

        # First 5 should share a label, last 5 should share a different label
        assert len(set(labels[:5])) == 1
        assert len(set(labels[5:])) == 1
        assert labels[0] != labels[5]

    def test_single_speaker_clustering(self):
        """단일 화자 클러스터링 테스트."""
        from sklearn.cluster import AgglomerativeClustering

        rng = np.random.RandomState(42)
        embeddings = rng.randn(10, 192)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms

        clustering = AgglomerativeClustering(
            n_clusters=1, metric="cosine", linkage="average"
        )
        labels = clustering.fit_predict(embeddings)
        assert len(set(labels)) == 1


class TestEmbeddingExtraction:
    @patch("src.diarizer.EncoderClassifier")
    def test_extract_embeddings_returns_correct_shape(self, mock_encoder_cls):
        """임베딩 추출이 올바른 형태를 반환하는지 테스트."""
        import torch
        from src.diarizer import Diarizer

        # Mock encoder
        mock_encoder = MagicMock()
        mock_encoder.encode_batch.return_value = torch.randn(1, 1, 192)
        mock_encoder_cls.from_hparams.return_value = mock_encoder

        config = {
            "diarization": {
                "model": "speechbrain/spkrec-ecapa-voxceleb",
                "device": "cpu",
                "num_speakers": 2,
                "min_segment_duration": 0.3,
                "window_duration": 1.5,
                "step_duration": 0.75,
            }
        }
        diarizer = Diarizer(config=config)

        # 3 seconds of audio at 16kHz
        waveform = torch.randn(1, 48000)
        segments, embeddings = diarizer._extract_embeddings(waveform, 16000)

        assert len(segments) > 0
        assert embeddings.shape[0] == len(segments)
        assert embeddings.shape[1] == 192
        for seg in segments:
            assert "start" in seg
            assert "end" in seg
