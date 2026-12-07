"""Streaming 16 kHz mono WAV writing.

Capture never holds a whole recording in memory: frames arrive from the audio
backend and are appended to an open :class:`wave.Wave_write`, whose header is
patched on close with the true length.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # bytes per sample, 16-bit PCM
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH


def to_pcm16(frames: np.ndarray) -> bytes:
    """Convert float samples in ``[-1, 1]`` to little-endian 16-bit PCM.

    Multi-channel input is downmixed to mono by averaging, so a stereo loopback
    stream can be written by the same recorder as a mono microphone.
    """
    data = np.asarray(frames, dtype=np.float32)
    if data.ndim == 2:
        axis = 0 if data.shape[0] < data.shape[1] else 1
        data = data.mean(axis=axis)
    data = np.clip(np.ravel(data), -1.0, 1.0)
    return (data * 32767.0).astype("<i2").tobytes()


class WavWriter:
    """Append-only WAV file that reports its own duration."""

    def __init__(
        self,
        path: Path,
        *,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        sample_width: int = SAMPLE_WIDTH,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self._bytes_per_frame = channels * sample_width
        self._wave = wave.open(str(self.path), "wb")
        self._wave.setnchannels(channels)
        self._wave.setsampwidth(sample_width)
        self._wave.setframerate(sample_rate)
        self._frames = 0
        self._closed = False

    def write(self, frames: np.ndarray) -> None:
        if self._closed:
            raise ValueError("cannot write to a closed WavWriter")
        payload = to_pcm16(frames)
        if not payload:
            return
        self._wave.writeframesraw(payload)
        self._frames += len(payload) // self._bytes_per_frame

    @property
    def frames_written(self) -> int:
        return self._frames

    @property
    def duration_seconds(self) -> float:
        return self._frames / float(self.sample_rate)

    def close(self) -> Path:
        if not self._closed:
            self._closed = True
            self._wave.close()
        return self.path

    def __enter__(self) -> WavWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
