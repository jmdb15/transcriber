"""Exports: SRT validity, TXT content, DOCX readability."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from ai_transcriber.core.exceptions import ExportError
from ai_transcriber.export.exporters import (
    ExportFormat,
    export_transcript,
    render_srt,
    render_text,
    srt_timestamp,
    suggested_filename,
)
from ai_transcriber.transcription.schemas import Segment, TranscriptResult

SRT_TIME = re.compile(r"^\d{2}:\d{2}:\d{2},\d{3}$")


def _result(**kwargs) -> TranscriptResult:
    segments = [
        Segment(start=0.0, end=2.5, text="Hello there."),
        Segment(start=2.5, end=5.0, text="This is a test."),
    ]
    return TranscriptResult.from_segments(
        segments, provider="faster-whisper", model="small", audio_duration=5.0, **kwargs
    )


def test_srt_timestamp_format() -> None:
    assert srt_timestamp(0) == "00:00:00,000"
    assert srt_timestamp(61.5) == "00:01:01,500"
    assert srt_timestamp(3661.25) == "01:01:01,250"


def test_render_srt_is_valid_and_monotonic() -> None:
    body = render_srt(_result().segments)
    blocks = [block for block in body.strip().split("\n\n") if block]
    assert len(blocks) == 2
    for index, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        assert lines[0] == str(index)
        start, end = lines[1].split(" --> ")
        assert SRT_TIME.match(start) and SRT_TIME.match(end)
    assert blocks[1].splitlines()[2] == "This is a test."


def test_overlapping_segments_are_clamped() -> None:
    segments = [
        Segment(start=0.0, end=5.0, text="first"),
        Segment(start=1.0, end=2.0, text="second"),
    ]
    body = render_srt(segments)
    times = re.findall(r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})", body)
    starts = [start for start, _ in times]
    assert starts == sorted(starts)
    assert times[0][1] <= times[1][0]


def test_srt_requires_segments() -> None:
    result = TranscriptResult(text="plain", provider="x")
    with pytest.raises(ExportError):
        render_srt(result.segments)


def test_export_txt(tmp_path: Path) -> None:
    target = export_transcript(_result(), tmp_path / "out.txt", fmt=ExportFormat.TXT)
    assert target.read_text("utf-8").strip() == "Hello there. This is a test."


def test_export_txt_with_timestamps(tmp_path: Path) -> None:
    target = export_transcript(_result(), tmp_path / "ts.txt", fmt="txt", include_timestamps=True)
    body = target.read_text("utf-8")
    assert "[00:00] Hello there." in body
    assert "[00:02] This is a test." in body


def test_export_srt(tmp_path: Path) -> None:
    target = export_transcript(_result(), tmp_path / "out.srt", fmt="srt")
    body = target.read_text("utf-8")
    assert "-->" in body
    assert body.startswith("1\n00:00:00,000 --> 00:00:02,500")


def test_export_docx_is_readable(tmp_path: Path) -> None:
    from docx import Document

    target = export_transcript(_result(), tmp_path / "out.docx", fmt="docx", title="Weekly sync")
    document = Document(str(target))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "Weekly sync" in text
    assert "Hello there. This is a test." in text


def test_docx_reports_uncertain_segments(tmp_path: Path) -> None:
    from docx import Document

    segments = [Segment(start=0.0, end=1.0, text="mumble", uncertain=True)]
    result = TranscriptResult.from_segments(segments, provider="local")
    target = export_transcript(result, tmp_path / "review.docx", fmt="docx")
    text = "\n".join(p.text for p in Document(str(target)).paragraphs)
    assert "Review needed" in text


def test_render_text_plain() -> None:
    assert render_text(_result()) == "Hello there. This is a test."


def test_suggested_filename_is_safe() -> None:
    name = suggested_filename("Meeting: Q3 <draft>", "srt")
    assert name.endswith(".srt")
    assert "<" not in name and ":" not in name


def test_unknown_format_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_transcript(_result(), tmp_path / "x.xml", fmt="xml")


def test_export_pdf_is_readable(tmp_path: Path) -> None:
    from pypdf import PdfReader

    target = export_transcript(_result(), tmp_path / "out.pdf", fmt=ExportFormat.PDF, title="Notes")
    assert target.stat().st_size > 0
    text = "".join(page.extract_text() or "" for page in PdfReader(str(target)).pages)
    assert "Hello there." in text
    assert "Notes" in text
