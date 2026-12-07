"""Chunk planning: silence-aligned cuts, provider caps, no lost samples."""

from __future__ import annotations

import numpy as np
import pytest

from ai_transcriber.audio.wav import BYTES_PER_SECOND
from ai_transcriber.transcription.chunking import (
    max_chunk_seconds,
    plan_chunks,
    slice_chunk,
    write_chunk,
)

RATE = 16000


def _pattern(blocks: list[tuple[float, float]]) -> np.ndarray:
    """Build audio from ``(seconds, amplitude)`` blocks."""
    pieces = []
    for seconds, amplitude in blocks:
        count = int(RATE * seconds)
        timeline = np.arange(count) / RATE
        pieces.append((amplitude * np.sin(2 * np.pi * 180 * timeline)).astype(np.float32))
    return np.concatenate(pieces)


def test_short_audio_is_one_chunk() -> None:
    samples = _pattern([(5.0, 0.3)])
    chunks = plan_chunks(samples, RATE, target_seconds=45, max_upload_bytes=10_000_000)
    assert len(chunks) == 1
    assert chunks[0].start == 0.0
    assert chunks[0].end == pytest.approx(5.0)


def test_chunks_are_contiguous_and_ordered() -> None:
    samples = _pattern([(30.0, 0.3)])
    chunks = plan_chunks(samples, RATE, target_seconds=10, max_upload_bytes=10_000_000)
    assert len(chunks) >= 3
    assert chunks[0].start == 0.0
    assert chunks[-1].end == pytest.approx(30.0, abs=0.01)
    for previous, following in zip(chunks, chunks[1:], strict=False):
        assert following.start == pytest.approx(previous.end, abs=0.01)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_cut_prefers_silence() -> None:
    samples = _pattern([(19.0, 0.3), (3.0, 0.0), (18.0, 0.3)])
    chunks = plan_chunks(samples, RATE, target_seconds=20, max_upload_bytes=10_000_000)
    assert 19.0 <= chunks[0].end <= 22.5


def test_provider_cap_limits_chunk_length() -> None:
    samples = _pattern([(40.0, 0.3)])
    cap_bytes = int(8 * BYTES_PER_SECOND)
    chunks = plan_chunks(samples, RATE, target_seconds=45, max_upload_bytes=cap_bytes)
    assert chunks
    for chunk in chunks:
        assert chunk.duration <= 8.5


def test_max_chunk_seconds_converts_bytes() -> None:
    assert max_chunk_seconds(BYTES_PER_SECOND) == pytest.approx(1.0)
    assert max_chunk_seconds(0) == 0.0


def test_slice_and_write_chunk(tmp_path) -> None:
    samples = _pattern([(4.0, 0.3)])
    chunks = plan_chunks(samples, RATE, target_seconds=2, max_upload_bytes=10_000_000)
    piece = slice_chunk(samples, RATE, chunks[0])
    assert piece.size > 0
    target = write_chunk(tmp_path / "chunk.wav", piece, RATE)
    assert target.exists()
    assert target.stat().st_size > 44


def test_empty_audio_has_no_chunks() -> None:
    assert (
        plan_chunks(np.zeros(0, dtype=np.float32), RATE, target_seconds=10, max_upload_bytes=1000)
        == []
    )
