"""Silence-aligned cutting: where inside a pause the live window is cut."""

from __future__ import annotations

import numpy as np
import pytest

from ai_transcriber.audio.wav import SAMPLE_RATE
from ai_transcriber.transcription.vad import find_silence_cut


def _tone(seconds: float, amplitude: float = 0.3, frequency: float = 200.0) -> np.ndarray:
    timeline = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * frequency * timeline)).astype(np.float32)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32)


def test_cut_is_taken_at_the_end_of_the_quiet_run() -> None:
    """A pause belongs to the sentence before it.

    Cutting in the middle of the pause splits it across two windows, so the next
    window starts on speech with no trailing silence of its own; cutting at the end
    keeps the whole pause with the sentence and starts the next window on speech.
    """
    samples = np.concatenate([_silence(2.0), _tone(1.0), _silence(1.0)])
    cut = find_silence_cut(
        samples, SAMPLE_RATE, earliest_seconds=0.5, latest_seconds=4.0, threshold_db=-40.0
    )
    assert cut == pytest.approx(2.0, abs=0.05)


def test_a_pause_still_growing_cuts_at_once() -> None:
    """When the speaker has stopped, the longest quiet run ends at the buffer end."""
    samples = np.concatenate([_tone(1.0), _silence(2.0)])
    cut = find_silence_cut(
        samples, SAMPLE_RATE, earliest_seconds=0.3, latest_seconds=3.0, threshold_db=-40.0
    )
    assert cut == pytest.approx(3.0, abs=0.05)


def test_no_quiet_run_in_range_returns_none() -> None:
    cut = find_silence_cut(
        _tone(3.0), SAMPLE_RATE, earliest_seconds=0.5, latest_seconds=2.5, threshold_db=-40.0
    )
    assert cut is None
