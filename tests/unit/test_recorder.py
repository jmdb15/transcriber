"""Recorder behaviour: WAV output, levels, pause, duration."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from ai_transcriber.audio.recorder import Recorder
from ai_transcriber.audio.wav import SAMPLE_RATE


def _tone(seconds: float, amplitude: float = 0.5) -> np.ndarray:
    timeline = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 200 * timeline)).astype(np.float32)


def test_recorder_writes_a_readable_wav(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "rec.wav")
    recorder.write(_tone(1.0))
    recorder.write(_tone(1.0))
    info = recorder.close()

    assert info.duration_seconds == 2.0
    assert info.peak_level > 0.4
    with wave.open(str(info.path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == SAMPLE_RATE
        assert handle.getnframes() == 2 * SAMPLE_RATE


def test_paused_frames_are_not_recorded(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "rec.wav")
    recorder.write(_tone(1.0))
    recorder.pause()
    recorder.write(_tone(5.0))
    assert recorder.paused is True
    recorder.resume()
    recorder.write(_tone(1.0))
    info = recorder.close()
    assert info.duration_seconds == 2.0


def test_level_reflects_the_last_block(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "rec.wav")
    recorder.write(np.zeros(1600, dtype=np.float32))
    assert recorder.level == 0.0
    recorder.write(_tone(0.1, amplitude=0.8))
    assert 0.7 < recorder.level <= 1.0
    recorder.close()


def test_max_duration_stops_writing(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "rec.wav", max_duration_seconds=1.0)
    for _ in range(5):
        recorder.write(_tone(0.5))
    info = recorder.close()
    assert recorder.overflowed is True
    assert info.duration_seconds <= 1.0


def test_close_is_idempotent(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path / "rec.wav")
    recorder.write(_tone(0.5))
    first = recorder.close()
    second = recorder.close()
    assert first.duration_seconds == second.duration_seconds
