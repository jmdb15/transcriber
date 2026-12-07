"""Normalized models: validation rules and the helpers later phases depend on."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_transcriber.transcription.schemas import AudioInfo, Segment, TranscriptResult


def test_segment_rejects_backwards_timestamps() -> None:
    with pytest.raises(ValidationError):
        Segment(start=5.0, end=2.0, text="bad")


def test_segment_rejects_negative_start() -> None:
    with pytest.raises(ValidationError):
        Segment(start=-1.0, end=2.0, text="bad")


def test_segment_duration_and_trimming() -> None:
    segment = Segment(start=1.0, end=3.5, text="  hello  ")
    assert segment.duration == pytest.approx(2.5)
    assert segment.text == "hello"
    assert segment.uncertain is False


def test_zero_length_segment_is_allowed() -> None:
    assert Segment(start=2.0, end=2.0, text="").duration == 0.0


def test_segments_are_immutable() -> None:
    segment = Segment(start=0.0, end=1.0, text="hi")
    with pytest.raises(ValidationError):
        segment.text = "changed"  # type: ignore[misc]


def test_from_segments_builds_text_in_order() -> None:
    result = TranscriptResult.from_segments(
        [
            Segment(start=0.0, end=3.5, text="Hello, welcome to the meeting."),
            Segment(start=3.5, end=6.0, text="Let's begin."),
        ],
        provider="faster-whisper",
        model="small",
        language="en",
        audio_duration=6.0,
    )

    assert result.text == "Hello, welcome to the meeting. Let's begin."
    assert [segment.start for segment in result.segments] == [0.0, 3.5]
    assert result.has_timestamps is True
    assert result.srt_ready is True
    assert result.provider == "faster-whisper"
    assert result.audio_duration == 6.0


def test_from_segments_skips_empty_text() -> None:
    result = TranscriptResult.from_segments(
        [Segment(start=0.0, end=1.0, text=""), Segment(start=1.0, end=2.0, text="word")],
        provider="faster-whisper",
    )
    assert result.text == "word"


def test_plain_text_result_is_not_srt_ready() -> None:
    result = TranscriptResult(text="just text", provider="freellmapi")
    assert result.has_timestamps is False
    assert result.srt_ready is False


def test_uncertain_segments_are_listed() -> None:
    result = TranscriptResult.from_segments(
        [
            Segment(start=0.0, end=1.0, text="clear"),
            Segment(start=1.0, end=2.0, text="[inaudible]", uncertain=True),
        ],
        provider="faster-whisper",
    )
    assert len(result.uncertain_segments) == 1
    assert result.uncertain_segments[0].text == "[inaudible]"


def test_result_has_creation_timestamp() -> None:
    result = TranscriptResult(text="x", provider="local")
    assert result.created_at.tzinfo is not None


def test_audio_info_helpers() -> None:
    info = AudioInfo(
        path=Path("meeting.wav"),
        duration_seconds=120.0,
        sample_rate=16000,
        channels=1,
        format="wav",
        size_bytes=16 * 1024 * 1024,
    )
    assert info.size_mb == pytest.approx(16.0)
    assert info.is_empty is False


def test_audio_info_flags_empty_files() -> None:
    info = AudioInfo(
        path=Path("broken.m4a"),
        duration_seconds=0.0,
        sample_rate=44100,
        channels=2,
        format="m4a",
        size_bytes=0,
    )
    assert info.is_empty is True
