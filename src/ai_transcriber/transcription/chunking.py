"""Silence-snapped chunk planning under a provider's upload cap.

Effective chunk duration is ``min(configured target, provider byte cap converted to
seconds)``; the cut itself is placed at detected silence near the target, so words are
not split and no overlap window or fuzzy dedupe is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio.wav import BYTES_PER_SECOND, WavWriter
from .vad import find_silence_cut

MIN_CHUNK_SECONDS = 1.0


@dataclass(frozen=True)
class Chunk:
    """A slice of the source timeline, in seconds."""

    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def max_chunk_seconds(max_upload_bytes: int, *, bytes_per_second: int = BYTES_PER_SECOND) -> float:
    """How many seconds of 16-bit 16 kHz mono audio fit under a provider's cap."""
    if max_upload_bytes <= 0:
        return 0.0
    return max_upload_bytes / float(bytes_per_second)


def plan_chunks(
    samples: np.ndarray,
    sample_rate: int,
    *,
    target_seconds: float,
    max_upload_bytes: int,
    threshold_db: float = -45.0,
) -> list[Chunk]:
    """Split audio into ordered chunks, cutting at silence where possible."""
    data = np.asarray(samples)
    total_seconds = data.size / float(sample_rate)
    if total_seconds <= 0.0:
        return []

    cap = max_chunk_seconds(max_upload_bytes) if max_upload_bytes else target_seconds
    effective = max(MIN_CHUNK_SECONDS, min(target_seconds, cap)) if cap else target_seconds
    effective = min(effective, total_seconds)

    chunks: list[Chunk] = []
    cursor = 0.0
    index = 0
    while cursor < total_seconds - 1e-6:
        latest = min(cursor + effective, total_seconds)
        if latest >= total_seconds - 1e-6:
            chunks.append(Chunk(index, cursor, total_seconds))
            break

        earliest = min(cursor + max(MIN_CHUNK_SECONDS, effective * 0.5), latest)
        window_end = min(cursor + effective * 1.25, total_seconds)
        cut = find_silence_cut(
            data,
            sample_rate,
            earliest_seconds=earliest,
            latest_seconds=window_end,
            threshold_db=threshold_db,
        )
        if cut is None or cut <= cursor + 0.2:
            cut = latest
        cut = min(cut, total_seconds)
        chunks.append(Chunk(index, cursor, cut))
        cursor = cut
        index += 1

    return chunks


def slice_chunk(samples: np.ndarray, sample_rate: int, chunk: Chunk) -> np.ndarray:
    start = int(round(chunk.start * sample_rate))
    end = int(round(chunk.end * sample_rate))
    return np.asarray(samples)[start:end]


def write_chunk(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write one chunk as its own WAV, the unit a provider is asked to transcribe."""
    writer = WavWriter(path, sample_rate=sample_rate)
    try:
        writer.write(samples)
    finally:
        writer.close()
    return path
