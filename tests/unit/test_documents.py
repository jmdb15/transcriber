"""Document extraction used by the Files page."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_transcriber.processing.documents import (
    DocumentError,
    document_kind,
    extract_document_text,
    is_document,
)


def test_document_kind_recognises_documents_only() -> None:
    assert document_kind("notes.DOCX") == "docx"
    assert document_kind(Path("report.pdf")) == "pdf"
    assert document_kind("sheet.xlsx") == "xlsx"
    assert document_kind("audio.wav") is None
    assert is_document("readme.md")
    assert not is_document("clip.mp3")


def test_extract_text_file(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("First line\nSecond line\n", "utf-8")
    assert extract_document_text(source) == "First line\nSecond line"


def test_extract_csv_as_tab_separated_rows(tmp_path: Path) -> None:
    source = tmp_path / "table.csv"
    source.write_text("Name,Role\nAda,Engineer\n", "utf-8")
    assert extract_document_text(source) == "Name\tRole\nAda\tEngineer"


def test_extract_docx_paragraphs(tmp_path: Path) -> None:
    from docx import Document

    document = Document()
    document.add_paragraph("Speaker one")
    document.add_paragraph("Speaker two")
    source = tmp_path / "doc.docx"
    document.save(str(source))
    assert extract_document_text(source) == "Speaker one\nSpeaker two"


def test_empty_document_raises_readable_error(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("   \n", "utf-8")
    with pytest.raises(DocumentError) as raised:
        extract_document_text(source)
    assert "no selectable text" in (raised.value.user_message or "")


def test_unsupported_file_raises(tmp_path: Path) -> None:
    source = tmp_path / "audio.wav"
    source.write_bytes(b"\x00")
    with pytest.raises(DocumentError):
        extract_document_text(source)
