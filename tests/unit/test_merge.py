"""Merging per-chunk results onto the source timeline."""

from __future__ import annotations

import pytest

from ai_transcriber.transcription.merge import (
    boundary_gaps,
    merge_pieces,
    shift_segments,
)
from ai_transcriber.transcription.schemas import Segment, TranscriptResult


def _result(text: str, *, provider: str = "fake", segments: list[Segment] | None = None):
    if segments is not None:
        return TranscriptResult.from_segments(segments, provider=provider)
    return TranscriptResult(text=text, provider=provider)


def test_shift_segments_moves_both_ends() -> None:
    shifted = shift_segments([Segment(start=0.0, end=2.0, text="hi")], 10.0)
    assert shifted[0].start == 10.0
    assert shifted[0].end == 12.0


def test_merge_orders_by_time_and_joins_text() -> None:
    merged = merge_pieces(
        [
            (10.0, 20.0, _result("", segments=[Segment(start=0.0, end=5.0, text="second")])),
            (0.0, 10.0, _result("", segments=[Segment(start=0.0, end=5.0, text="first")])),
        ],
        provider="fake",
        audio_duration=20.0,
    )
    assert merged.text == "first second"
    assert [segment.start for segment in merged.segments] == [0.0, 10.0]
    assert merged.audio_duration == 20.0


def test_plain_text_chunk_gets_its_chunk_bounds() -> None:
    merged = merge_pieces(
        [(5.0, 12.0, _result("plain words"))],
        provider="fake",
    )
    assert merged.segments[0].start == 5.0
    assert merged.segments[0].end == 12.0
    assert merged.srt_ready is True


def test_overlapping_segments_are_clamped() -> None:
    merged = merge_pieces(
        [
            (0.0, 10.0, _result("", segments=[Segment(start=0.0, end=8.0, text="a")])),
            (5.0, 20.0, _result("", segments=[Segment(start=0.0, end=4.0, text="b")])),
        ],
        provider="fake",
    )
    assert merged.segments[1].start >= merged.segments[0].end
    assert merged.text == "a b"


def test_duplicate_boundary_text_is_dropped_once() -> None:
    merged = merge_pieces(
        [
            (0.0, 10.0, _result("", segments=[Segment(start=9.0, end=10.0, text="okay")])),
            (10.0, 20.0, _result("", segments=[Segment(start=0.0, end=1.0, text="okay")])),
        ],
        provider="fake",
    )
    assert merged.text.lower().count("okay") == 1


def test_empty_results_are_ignored() -> None:
    merged = merge_pieces([(0.0, 5.0, _result(""))], provider="fake")
    assert merged.text == ""
    assert merged.segments == []


def test_boundary_gaps_reports_holes() -> None:
    gaps = boundary_gaps([(0.0, 10.0, _result("a")), (11.5, 20.0, _result("b"))], tolerance=0.5)
    assert gaps == [(10.0, 11.5)]


def test_segment_offsets_survive_merge() -> None:
    merged = merge_pieces(
        [(30.0, 40.0, _result("", segments=[Segment(start=1.0, end=2.5, text="x")]))],
        provider="fake",
    )
    assert merged.segments[0].start == pytest.approx(31.0)
