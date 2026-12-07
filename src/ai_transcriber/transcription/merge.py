"""Merge per-chunk results into one transcript with absolute timestamps.

Rules:

* Every segment is shifted by its chunk's start offset before merging.
* Segments are ordered by start time and clamped so they never overlap.
* A provider that returns plain text (no segments) still contributes a segment
  spanning its chunk, so SRT export has *something* honest to print.
* Exact duplicate text at a boundary is dropped once (belt and braces: cuts are
  silence-aligned, so this should rarely trigger).
"""

from __future__ import annotations

from .schemas import Segment, TranscriptResult

DUPLICATE_WINDOW_SECONDS = 0.30


def shift_segments(segments: list[Segment], offset_seconds: float) -> list[Segment]:
    """Move segments onto the source timeline."""
    if offset_seconds == 0.0:
        return list(segments)
    return [
        Segment(
            start=segment.start + offset_seconds,
            end=segment.end + offset_seconds,
            text=segment.text,
            speaker=segment.speaker,
            uncertain=segment.uncertain,
        )
        for segment in segments
    ]


def merge_pieces(
    pieces: list[tuple[float, float, TranscriptResult]],
    *,
    provider: str,
    model: str | None = None,
    language: str | None = None,
    audio_duration: float | None = None,
) -> TranscriptResult:
    """Combine ``(chunk_start, chunk_end, result)`` triples into one result."""
    merged: list[Segment] = []
    for chunk_start, chunk_end, result in pieces:
        if result.segments:
            merged.extend(shift_segments(result.segments, chunk_start))
        elif result.text:
            merged.append(Segment(start=chunk_start, end=chunk_end, text=result.text))

    merged.sort(key=lambda segment: (segment.start, segment.end))

    cleaned: list[Segment] = []
    for segment in merged:
        if not segment.text:
            continue
        previous_end = cleaned[-1].end if cleaned else 0.0
        start = max(segment.start, previous_end) if cleaned else segment.start
        if segment.end <= start:
            # Fully swallowed by the previous segment; keep the words, drop the timing.
            if segment.text and cleaned:
                cleaned[-1] = cleaned[-1].model_copy(
                    update={"text": f"{cleaned[-1].text} {segment.text}".strip()}
                )
            continue
        if cleaned:
            last = cleaned[-1]
            if (
                last.text.lower() == segment.text.lower()
                and segment.start - last.end <= DUPLICATE_WINDOW_SECONDS
            ):
                continue
        cleaned.append(
            segment.model_copy(update={"start": start}) if start != segment.start else segment
        )

    return TranscriptResult.from_segments(
        cleaned,
        provider=provider,
        model=model,
        language=language,
        audio_duration=audio_duration,
    )


def boundary_gaps(
    pieces: list[tuple[float, float, TranscriptResult]], *, tolerance: float = 0.5
) -> list[tuple[float, float]]:
    """Report chunk boundaries where the timeline has a hole larger than ``tolerance``."""
    gaps: list[tuple[float, float]] = []
    for (_, previous_end, _), (next_start, _, _) in zip(pieces, pieces[1:], strict=False):
        if next_start - previous_end > tolerance:
            gaps.append((previous_end, next_start))
    return gaps
