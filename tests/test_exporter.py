"""Tests for the exporter module."""

import json
import pytest
from pathlib import Path
from src.exporter import Exporter


class TestExporter:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.output_dir = str(tmp_path / "export_output")
        self.exporter = Exporter(self.output_dir)
        self.transcript = (
            "[00:00:00] SPEAKER_00: 안녕하세요.\n"
            "[00:00:03] SPEAKER_01: 네 안녕하세요."
        )
        self.summary = "### 1. 회의 개요\n- 참석자: SPEAKER_00, SPEAKER_01\n- 주요 주제: 인사"
        self.aligned = [
            {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00", "text": "안녕하세요."},
            {"start": 3.0, "end": 6.0, "speaker": "SPEAKER_01", "text": "네 안녕하세요."},
        ]

    def test_export_txt(self):
        """TXT 내보내기 테스트."""
        path = self.exporter.export_txt(self.transcript, self.summary, "test")
        assert Path(path).exists()
        content = Path(path).read_text(encoding="utf-8")
        assert "안녕하세요" in content
        assert "회의 요약" in content
        assert "회의록" in content

    def test_export_docx(self):
        """DOCX 내보내기 테스트."""
        path = self.exporter.export_docx(self.transcript, self.summary, "test")
        assert Path(path).exists()
        assert path.endswith(".docx")
        # DOCX 파일이 유효한지 확인
        from docx import Document
        doc = Document(path)
        full_text = "\n".join(p.text for p in doc.paragraphs)
        assert "안녕하세요" in full_text

    def test_export_srt(self):
        """SRT 자막 내보내기 테스트."""
        path = self.exporter.export_srt(self.aligned, filename="test")
        assert Path(path).exists()
        content = Path(path).read_text(encoding="utf-8")
        assert "1\n" in content
        assert "-->" in content
        assert "[SPEAKER_00]" in content
        assert "안녕하세요" in content

    def test_export_srt_with_names(self):
        """커스텀 화자 이름 SRT 테스트."""
        names = {"SPEAKER_00": "김팀장"}
        path = self.exporter.export_srt(self.aligned, speaker_names=names, filename="test")
        content = Path(path).read_text(encoding="utf-8")
        assert "[김팀장]" in content

    def test_export_json(self):
        """JSON 내보내기 테스트."""
        path = self.exporter.export_json(self.aligned, self.summary, filename="test")
        assert Path(path).exists()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert "transcript" in data
        assert "summary" in data
        assert len(data["transcript"]) == 2
        assert data["transcript"][0]["speaker"] == "SPEAKER_00"

    def test_export_json_with_names(self):
        """화자 이름 포함 JSON 테스트."""
        names = {"SPEAKER_00": "김팀장", "SPEAKER_01": "이대리"}
        path = self.exporter.export_json(
            self.aligned, self.summary, speaker_names=names, filename="test"
        )
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["speaker_names"]["SPEAKER_00"] == "김팀장"

    def test_export_all(self):
        """전체 포맷 내보내기 테스트."""
        results = self.exporter.export_all(
            self.transcript, self.aligned, self.summary, filename="test_all"
        )
        assert "txt" in results
        assert "docx" in results
        assert "srt" in results
        assert "json" in results
        for fmt, path in results.items():
            assert Path(path).exists(), f"{fmt} 파일이 생성되지 않음: {path}"

    def test_output_dir_created(self, tmp_path):
        """출력 디렉토리 자동 생성 테스트."""
        new_dir = str(tmp_path / "brand_new_dir")
        exporter = Exporter(new_dir)
        assert Path(new_dir).is_dir()
