"""Read plain text out of documents dropped on the Files page.

The playground only ever holds plain text, so each supported format is reduced to
sentences and newlines here: DOCX paragraphs and tables, PDF page text, spreadsheet
rows (one line per row, tab separated) and plain text files. A document with no
selectable text (a scanned PDF, for example) raises :class:`DocumentError` with a
message the window can show, rather than silently loading nothing.
"""

from __future__ import annotations

import csv
from pathlib import Path

DOCUMENT_SUFFIXES = frozenset({".docx", ".pdf", ".xlsx", ".xlsm", ".csv", ".txt", ".md"})


class DocumentError(Exception):
    """A document could not be read, with an optional message fit for the window."""

    def __init__(self, message: str, user_message: str | None = None) -> None:
        super().__init__(message)
        self.user_message = user_message or message


def document_kind(path: str | Path) -> str | None:
    """``docx``, ``pdf``, ``xlsx``… for a supported document, otherwise ``None``."""
    suffix = Path(path).suffix.lower()
    return suffix.lstrip(".") if suffix in DOCUMENT_SUFFIXES else None


def is_document(path: str | Path) -> bool:
    return document_kind(path) is not None


def extract_document_text(path: str | Path) -> str:
    """Return the readable text of ``path``, or raise :class:`DocumentError`."""
    source = Path(path)
    kind = document_kind(source)
    if kind is None:
        raise DocumentError(
            f"unsupported document type: {source.suffix or source.name}",
            f"{source.name} is not a supported document.",
        )
    try:
        if kind == "docx":
            text = _read_docx(source)
        elif kind == "pdf":
            text = _read_pdf(source)
        elif kind in ("xlsx", "xlsm"):
            text = _read_workbook(source)
        elif kind == "csv":
            text = _read_csv(source)
        else:
            text = _read_text(source)
    except DocumentError:
        raise
    except Exception as exc:  # noqa: BLE001 - the window reports one readable message
        raise DocumentError(
            f"could not read {source}: {exc}",
            f"{source.name} could not be read: {exc}",
        ) from exc
    text = text.strip()
    if not text:
        raise DocumentError(
            f"{source} contained no text",
            f"{source.name} has no selectable text. Scanned documents need OCR first.",
        )
    return text


def _read_docx(source: Path) -> str:
    try:
        from docx import Document
    except Exception as exc:  # pragma: no cover - import guard
        raise DocumentError(f"python-docx unavailable: {exc}") from exc
    document = Document(str(source))
    blocks = [paragraph.text.strip() for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))
    return "\n".join(block for block in blocks if block)


def _read_pdf(source: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - import guard
        raise DocumentError(f"pypdf unavailable: {exc}") from exc
    reader = PdfReader(str(source))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def _read_workbook(source: Path) -> str:
    try:
        from openpyxl import load_workbook
    except Exception as exc:  # pragma: no cover - import guard
        raise DocumentError(f"openpyxl unavailable: {exc}") from exc
    workbook = load_workbook(str(source), read_only=True, data_only=True)
    try:
        blocks: list[str] = []
        for sheet in workbook.worksheets:
            rows: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                cells = ["" if value is None else str(value).strip() for value in row]
                if any(cells):
                    rows.append("\t".join(cells).rstrip())
            if rows:
                blocks.append(f"## {sheet.title}\n" + "\n".join(rows))
        return "\n\n".join(blocks)
    finally:
        workbook.close()


def _read_csv(source: Path) -> str:
    with source.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = ["\t".join(cell.strip() for cell in row) for row in csv.reader(handle)]
    return "\n".join(row for row in rows if row.strip())


def _read_text(source: Path) -> str:
    return source.read_text(encoding="utf-8", errors="replace")
