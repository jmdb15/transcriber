"""Energy-based voice activity detection and silence-aligned cutting.

The reviewed plan named Silero VAD. Silero needs an extra ONNX model download and
``onnxruntime`` at runtime for a decision that, on 16 kHz speech capture, a plain RMS
threshold makes well enough: where is the quietest moment to cut? Recording-level
precision is not needed for chunk boundaries, and an energy measure is deterministic,
dependency-free and directly testable. This is recorded as a deviation in the plan.

Everything here works on mono float32 samples at a known sample rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_MS = 30


def frame_db(samples: np.ndarray, sample_rate: int, frame_ms: int = FRAME_MS) -> np.ndarray:
    """Root-mean-square level of each frame, in dBFS (-100 floor)."""
    data = np.asarray(samples, dtype=np.float32).ravel()
    frame = max(1, int(sample_rate * frame_ms / 1000))
    usable = (data.size // frame) * frame
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = data[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    return np.clip(db, -100.0, 0.0)


@dataclass(frozen=True)
class SpeechSpan:
    """A contiguous stretch of audio judged to contain speech."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def speech_spans(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -45.0,
    min_silence_seconds: float = 0.35,
    min_speech_seconds: float = 0.20,
) -> list[SpeechSpan]:
    """Group loud frames into speech spans, merging short gaps."""
    db = frame_db(samples, sample_rate)
    if db.size == 0:
        return []
    frame_seconds = FRAME_MS / 1000.0
    loud = db > threshold_db
    spans: list[SpeechSpan] = []
    index = 0
    while index < loud.size:
        if not loud[index]:
            index += 1
            continue
        start = index
        while index < loud.size and loud[index]:
            index += 1
        spans.append(SpeechSpan(start * frame_seconds, index * frame_seconds))

    merged: list[SpeechSpan] = []
    for span in spans:
        if merged and span.start - merged[-1].end < min_silence_seconds:
            previous = merged[-1]
            merged[-1] = SpeechSpan(previous.start, span.end)
        else:
            merged.append(span)
    return [span for span in merged if span.duration >= min_speech_seconds]


def speech_ratio(samples: np.ndarray, sample_rate: int, *, threshold_db: float = -45.0) -> float:
    """Fraction of frames above the threshold (0.0-1.0)."""
    db = frame_db(samples, sample_rate)
    if db.size == 0:
        return 0.0
    return float(np.count_nonzero(db > threshold_db)) / float(db.size)


def has_speech(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -45.0,
    min_ratio: float = 0.05,
) -> bool:
    """True when enough of the buffer is above the noise floor to be worth sending."""
    return speech_ratio(samples, sample_rate, threshold_db=threshold_db) >= min_ratio


def trim_bounds(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -45.0,
    pad_seconds: float = 0.1,
) -> tuple[int, int]:
    """Sample indices of the first and last frame above the threshold, plus padding."""
    data = np.asarray(samples, dtype=np.float32).ravel()
    if data.size == 0:
        return 0, 0
    db = frame_db(data, sample_rate)
    if db.size == 0:
        return 0, 0
    loud = np.where(db > threshold_db)[0]
    if loud.size == 0:
        return 0, 0
    frame = max(1, int(sample_rate * FRAME_MS / 1000))
    pad = int(pad_seconds * sample_rate)
    start = max(0, int(loud[0]) * frame - pad)
    end = min(data.size, (int(loud[-1]) + 1) * frame + pad)
    return start, end


def find_silence_cut(
    samples: np.ndarray,
    sample_rate: int,
    *,
    earliest_seconds: float,
    latest_seconds: float,
    threshold_db: float = -45.0,
) -> float | None:
    """Return the best cut point (seconds) in ``[earliest, latest]``, or ``None``.

    The best point is the end of the longest quiet run in the window; ties go to the
    run closest to ``latest`` so chunks stay near the target duration.

    Cutting at the end of a pause rather than in its middle keeps the whole pause in
    the window its sentence belongs to and leaves the next window starting on speech,
    so fewer sentences are split across two windows. When the speaker has stopped, the
    longest quiet run ends at the buffer end, which also means the window is emitted
    straight away instead of waiting for a chunk limit.
    """
    db = frame_db(samples, sample_rate)
    if db.size == 0:
        return None
    frame_seconds = FRAME_MS / 1000.0
    first = max(0, int(earliest_seconds / frame_seconds))
    last = min(db.size, int(latest_seconds / frame_seconds))
    if last - first < 2:
        return None

    window = db[first:last]
    quiet = window <= threshold_db
    best: tuple[int, int] | None = None
    index = 0
    while index < quiet.size:
        if not quiet[index]:
            index += 1
            continue
        start = index
        while index < quiet.size and quiet[index]:
            index += 1
        if best is None or (index - start) >= (best[1] - best[0]):
            best = (start, index)
    if best is None:
        return None
    _, end = best
    cut_frames = first + end
    return cut_frames * frame_seconds
