"""Recorder: turns a frame sink into a WAV file plus live level/duration.

A recorder is deliberately passive. The backend pushes frames; the recorder writes
them, tracks the input level for the UI meter, and remembers its own duration so
transcript timestamps can be aligned with the recording.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.logging import get_logger
from .wav import SAMPLE_RATE, WavWriter

logger = get_logger("audio.recorder")


@dataclass(frozen=True)
class RecordingInfo:
    """What a finished recording produced."""

    path: Path
    duration_seconds: float
    peak_level: float


class Recorder:
    """Writes frames to a WAV file and exposes the current level."""

    def __init__(
        self,
        path: Path,
        *,
        sample_rate: int = SAMPLE_RATE,
        max_duration_seconds: float | None = None,
    ) -> None:
        self._writer = WavWriter(path, sample_rate=sample_rate)
        self._max_duration = max_duration_seconds
        self._lock = threading.Lock()
        self._paused = False
        self._closed = False
        self._level = 0.0
        self._peak_level = 0.0
        self.overflowed = False

    # -- sink -----------------------------------------------------------
    def __call__(self, frames: np.ndarray) -> None:
        self.write(frames)

    def write(self, frames: np.ndarray) -> None:
        with self._lock:
            if self._closed or self._paused:
                return
            if (
                self._max_duration is not None
                and self._writer.duration_seconds >= self._max_duration
            ):
                self.overflowed = True
                return
            self._writer.write(frames)
            if frames.size:
                peak = float(np.max(np.abs(frames)))
                self._level = min(1.0, peak)
                self._peak_level = max(self._peak_level, self._level)

    # -- state ----------------------------------------------------------
    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def level(self) -> float:
        """Most recent block's peak amplitude, 0.0 to 1.0."""
        with self._lock:
            return self._level

    @property
    def duration_seconds(self) -> float:
        with self._lock:
            return self._writer.duration_seconds

    @property
    def path(self) -> Path:
        return self._writer.path

    def close(self) -> RecordingInfo:
        with self._lock:
            if self._closed:
                return RecordingInfo(
                    path=self._writer.path,
                    duration_seconds=self._writer.duration_seconds,
                    peak_level=self._peak_level,
                )
            self._closed = True
            duration = self._writer.duration_seconds
            path = self._writer.close()
            logger.info("Recording closed: %s (%.1f s)", path, duration)
            return RecordingInfo(path=path, duration_seconds=duration, peak_level=self._peak_level)
