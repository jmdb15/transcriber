"""Write a transcript to TXT, DOCX or SRT.

SRT is only produced from real timed segments; a transcript without timings raises
:class:`ExportError` rather than inventing cue boundaries.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from xml.sax.saxutils import escape

from ..core.exceptions import ExportError
from ..core.logging import get_logger
from ..transcription.schemas import Segment, TranscriptResult

logger = get_logger("export.exporters")

MIN_CUE_SECONDS = 0.20


class ExportFormat(StrEnum):
    TXT = "txt"
    DOCX = "docx"
    PDF = "pdf"
    SRT = "srt"


def srt_timestamp(seconds: float) -> str:
    """``HH:MM:SS,mmm`` as SRT requires."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def normalise_segments(segments: list[Segment]) -> list[Segment]:
    """Order cues, drop empties, and guarantee monotonic non-overlapping timings."""
    ordered = sorted(
        (segment for segment in segments if segment.text.strip()),
        key=lambda segment: (segment.start, segment.end),
    )
    cleaned: list[Segment] = []
    for segment in ordered:
        start = segment.start
        if cleaned and start < cleaned[-1].end:
            start = cleaned[-1].end
        end = max(segment.end, start + MIN_CUE_SECONDS)
        cleaned.append(segment.model_copy(update={"start": start, "end": end}))
    return cleaned


def render_srt(segments: list[Segment]) -> str:
    cues = normalise_segments(segments)
    if not cues:
        raise ExportError(
            "no timed segments to export as SRT",
            user_message="This transcript has no timestamps, so it cannot be exported as SRT.",
        )
    blocks: list[str] = []
    for index, cue in enumerate(cues, start=1):
        blocks.append(
            f"{index}\n{srt_timestamp(cue.start)} --> {srt_timestamp(cue.end)}\n{cue.text}\n"
        )
    return "\n".join(blocks)


def render_text(
    result: TranscriptResult,
    *,
    include_timestamps: bool = False,
    include_speakers: bool = False,
) -> str:
    if include_timestamps and result.segments:
        lines: list[str] = []
        for segment in normalise_segments(result.segments):
            prefix = f"[{_clock(segment.start)}] "
            if include_speakers and segment.speaker:
                prefix += f"{segment.speaker}: "
            lines.append(prefix + segment.text)
        return "\n".join(lines)
    return result.text.strip()


def _write_docx(
    path: Path,
    result: TranscriptResult,
    *,
    title: str,
    include_timestamps: bool,
) -> None:
    try:
        from docx import Document
        from docx.shared import Pt
    except Exception as exc:  # pragma: no cover - import guard
        raise ExportError(f"python-docx unavailable: {exc}") from exc

    document = Document()
    document.add_heading(title, level=1)
    meta = document.add_paragraph()
    stamp = result.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    engine = result.provider + (f" / {result.model}" if result.model else "")
    meta.add_run(f"Transcribed {stamp} · {engine}").italic = True
    for run in meta.runs:
        run.font.size = Pt(9)
    document.add_paragraph()

    if include_timestamps and result.segments:
        for segment in normalise_segments(result.segments):
            paragraph = document.add_paragraph()
            paragraph.add_run(f"[{_clock(segment.start)}] ").bold = True
            paragraph.add_run(segment.text)
    else:
        for block in result.text.split("\n\n"):
            if block.strip():
                document.add_paragraph(block.strip())

    if result.uncertain_segments:
        document.add_paragraph()
        note = document.add_paragraph()
        note.add_run("Review needed: ").bold = True
        note.add_run(
            f"{len(result.uncertain_segments)} segment(s) were low-confidence. "
            "Check them against the audio before delivery."
        )

    try:
        document.save(str(path))
    except Exception as exc:
        raise ExportError(
            f"could not write {path}: {exc}",
            user_message="The document could not be saved; is it open in Word?",
        ) from exc


def _write_pdf(
    path: Path,
    result: TranscriptResult,
    *,
    title: str,
    include_timestamps: bool,
) -> None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except Exception as exc:  # pragma: no cover - import guard
        raise ExportError(f"reportlab unavailable: {exc}") from exc

    def paragraph(text: str, style: ParagraphStyle) -> Paragraph:
        return Paragraph(escape(text).replace("\n", "<br/>"), style)

    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=11, leading=16)
    meta_style = ParagraphStyle(
        "Meta", parent=styles["BodyText"], fontSize=8, leading=11, textColor="#666666"
    )
    stamp = result.created_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    engine = result.provider + (f" / {result.model}" if result.model else "")
    story: list[object] = [
        Paragraph(escape(title), styles["Title"]),
        Spacer(1, 4),
        paragraph(f"Transcribed {stamp} · {engine}", meta_style),
        Spacer(1, 14),
    ]

    if include_timestamps and result.segments:
        for segment in normalise_segments(result.segments):
            cue = escape(segment.text).replace("\n", "<br/>")
            story.append(Paragraph(f"<b>[{_clock(segment.start)}]</b> {cue}", body))
            story.append(Spacer(1, 5))
    else:
        for block in result.text.split("\n\n"):
            if block.strip():
                story.append(paragraph(block.strip(), body))
                story.append(Spacer(1, 8))

    if result.uncertain_segments:
        story.append(Spacer(1, 8))
        story.append(
            paragraph(
                f"Review needed: {len(result.uncertain_segments)} segment(s) were "
                "low-confidence. Check them against the audio before delivery.",
                meta_style,
            )
        )

    try:
        document = SimpleDocTemplate(
            str(path),
            pagesize=A4,
            leftMargin=20 * mm,
            rightMargin=20 * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
            title=title,
        )
        document.build(story)
    except Exception as exc:
        raise ExportError(
            f"could not write {path}: {exc}",
            user_message="The PDF could not be saved; is it open in another program?",
        ) from exc


def export_transcript(
    result: TranscriptResult,
    path: Path,
    *,
    fmt: ExportFormat | str = ExportFormat.TXT,
    title: str | None = None,
    include_timestamps: bool = False,
    include_speakers: bool = False,
) -> Path:
    """Write ``result`` to ``path`` in the requested format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved = ExportFormat(str(fmt).lower())
    heading = title or target.stem or "Transcript"

    if resolved is ExportFormat.TXT:
        body = render_text(
            result, include_timestamps=include_timestamps, include_speakers=include_speakers
        )
        target.write_text(body + ("\n" if body and not body.endswith("\n") else ""), "utf-8")
    elif resolved is ExportFormat.SRT:
        target.write_text(render_srt(result.segments), "utf-8")
    elif resolved is ExportFormat.DOCX:
        _write_docx(target, result, title=heading, include_timestamps=include_timestamps)
    elif resolved is ExportFormat.PDF:
        _write_pdf(target, result, title=heading, include_timestamps=include_timestamps)
    else:  # pragma: no cover - ExportFormat is closed
        raise ExportError(f"unsupported format: {fmt}")

    logger.info("Exported %s (%s)", target, resolved.value)
    return target


def suggested_filename(title: str, fmt: ExportFormat | str, *, when: datetime | None = None) -> str:
    """A safe filename stem for an export."""
    stamp = (when or datetime.now()).strftime("%Y-%m-%d_%H%M")
    safe = "".join(
        character if character.isalnum() or character in " -_" else "_" for character in title
    )
    safe = "_".join(safe.split())[:60] or "transcript"
    return f"{safe}_{stamp}.{ExportFormat(str(fmt).lower()).value}"
