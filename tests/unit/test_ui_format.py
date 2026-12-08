"""The window's pure formatting helpers."""

from __future__ import annotations

from ai_transcriber.ui.format import (
    auto_punctuate,
    count_words,
    format_clock,
    format_size,
    history_source_label,
    local_timestamp,
)


def test_format_clock_minutes_and_hours() -> None:
    assert format_clock(0) == "00:00"
    assert format_clock(65.9) == "01:05"
    assert format_clock(3725) == "01:02:05"


def test_format_size_switches_to_gigabytes() -> None:
    assert format_size(18.4) == "18.4 MB"
    assert format_size(2048) == "2.0 GB"


def test_auto_punctuate_only_fills_obvious_gaps() -> None:
    assert auto_punctuate("hello there") == "Hello there."
    assert auto_punctuate("What time is it?") == "What time is it?"
    assert auto_punctuate("  8.30. Perfect.  ") == "8.30. Perfect."
    assert auto_punctuate("") == ""


def test_count_words() -> None:
    assert count_words("one two  three") == 3
    assert count_words("") == 0


def test_history_source_labels() -> None:
    assert history_source_label("live-system", None) == "System audio"
    assert history_source_label("live", "C:/x/live-mic-20261206-184218.wav") == "Microphone"
    assert history_source_label("file", None) == "File"
    assert history_source_label("edited", None) == "Edited"


def test_local_timestamp_formats_iso() -> None:
    formatted = local_timestamp("2026-12-07T13:21:00+00:00")
    assert "Dec 07, 2026" in formatted
    assert ":" in formatted


def test_local_timestamp_tolerates_garbage() -> None:
    assert local_timestamp("not a date") == "not a date"
