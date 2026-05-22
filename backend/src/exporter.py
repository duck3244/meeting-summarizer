"""Export module for saving results in various formats."""

import json
from pathlib import Path

from .utils import format_timestamp, format_srt_timestamp, ensure_dir


class Exporter:
    """Export meeting transcripts and summaries in multiple formats."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        ensure_dir(str(self.output_dir))

    def export_txt(
        self,
        transcript: str,
        summary: str,
        filename: str = "meeting_result",
    ) -> str:
        """Export as plain text file."""
        path = self.output_dir / f"{filename}.txt"
        separator = "=" * 60
        content = (
            f"{separator}\n"
            f"회의록 (Meeting Transcript)\n"
            f"{separator}\n\n"
            f"{transcript}\n\n"
            f"{separator}\n"
            f"회의 요약 (Meeting Summary)\n"
            f"{separator}\n\n"
            f"{summary}\n"
        )
        path.write_text(content, encoding="utf-8")
        return str(path)

    def export_docx(
        self,
        transcript: str,
        summary: str,
        filename: str = "meeting_result",
    ) -> str:
        """Export as DOCX document."""
        from docx import Document
        from docx.shared import Pt, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        doc = Document()

        # Title
        title = doc.add_heading("회의록", level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Summary section
        doc.add_heading("회의 요약", level=1)
        for line in summary.split("\n"):
            line = line.strip()
            if line.startswith("### "):
                doc.add_heading(line[4:], level=2)
            elif line.startswith("- "):
                doc.add_paragraph(line[2:], style="List Bullet")
            elif line:
                doc.add_paragraph(line)

        doc.add_page_break()

        # Transcript section
        doc.add_heading("전체 녹취록", level=1)
        for line in transcript.split("\n"):
            if line.strip():
                p = doc.add_paragraph()
                # Highlight speaker name
                if "]" in line and ":" in line:
                    bracket_end = line.index("]") + 1
                    timestamp = line[:bracket_end]
                    rest = line[bracket_end:]

                    run_ts = p.add_run(timestamp + " ")
                    run_ts.font.size = Pt(9)
                    run_ts.font.color.rgb = RGBColor(128, 128, 128)

                    run_text = p.add_run(rest)
                    run_text.font.size = Pt(10)
                else:
                    p.add_run(line).font.size = Pt(10)

        path = self.output_dir / f"{filename}.docx"
        doc.save(str(path))
        return str(path)

    def export_srt(
        self,
        aligned_segments: list[dict],
        speaker_names: dict[str, str] = None,
        filename: str = "meeting_result",
    ) -> str:
        """Export as SRT subtitle file."""
        lines = []
        for i, seg in enumerate(aligned_segments, 1):
            start_ts = format_srt_timestamp(seg["start"])
            end_ts = format_srt_timestamp(seg["end"])
            speaker = seg["speaker"]
            if speaker_names and speaker in speaker_names:
                speaker = speaker_names[speaker]
            lines.append(str(i))
            lines.append(f"{start_ts} --> {end_ts}")
            lines.append(f"[{speaker}] {seg['text']}")
            lines.append("")

        path = self.output_dir / f"{filename}.srt"
        path.write_text("\n".join(lines), encoding="utf-8")
        return str(path)

    def export_json(
        self,
        aligned_segments: list[dict],
        summary: str,
        speaker_names: dict[str, str] = None,
        filename: str = "meeting_result",
    ) -> str:
        """Export as JSON file."""
        data = {
            "transcript": aligned_segments,
            "summary": summary,
            "speaker_names": speaker_names or {},
        }
        path = self.output_dir / f"{filename}.json"
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        return str(path)

    def export_all(
        self,
        transcript_text: str,
        aligned_segments: list[dict],
        summary: str,
        speaker_names: dict[str, str] = None,
        filename: str = "meeting_result",
    ) -> dict[str, str]:
        """Export in all supported formats. Returns dict of format->path."""
        results = {}
        results["txt"] = self.export_txt(transcript_text, summary, filename)
        results["docx"] = self.export_docx(transcript_text, summary, filename)
        results["srt"] = self.export_srt(aligned_segments, speaker_names, filename)
        results["json"] = self.export_json(
            aligned_segments, summary, speaker_names, filename
        )
        return results
