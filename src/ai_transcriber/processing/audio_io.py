"""Decode any container PyAV understands into 16 kHz mono float32.

FFmpeg is not installed on the target machine, but ``av`` bundles the FFmpeg
libraries, so MP3/M4A/FLAC/OGG/WAV/MP4 all decode without an external binary.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..core.exceptions import AudioFileError, UnsupportedAudioFormatError
from ..core.logging import get_logger
from ..transcription.schemas import AudioInfo

logger = get_logger("processing.audio")

TARGET_RATE = 16000


def _open_container(path: Path):
    import av

    if not path.exists():
        raise AudioFileError(
            f"audio file does not exist: {path}", user_message="The file is missing."
        )
    if path.stat().st_size == 0:
        raise AudioFileError(f"audio file is empty: {path}", user_message="The file is empty.")
    try:
        return av.open(str(path))
    except Exception as exc:
        raise UnsupportedAudioFormatError(
            f"PyAV could not open {path.name}: {exc}",
            user_message=f"“{path.name}” is not a supported audio file.",
        ) from exc


def iter_audio(path: Path, *, target_rate: int = TARGET_RATE) -> Iterator[np.ndarray]:
    """Yield mono float32 blocks at ``target_rate`` without loading the whole file."""
    import av

    container = _open_container(path)
    try:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise AudioFileError(
                f"{path.name} has no audio stream", user_message="This file has no audio track."
            )
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_rate)
        try:
            for frame in container.decode(stream):
                for converted in resampler.resample(frame):
                    yield np.asarray(converted.to_ndarray(), dtype=np.float32).reshape(-1)
            for converted in resampler.resample(None):
                yield np.asarray(converted.to_ndarray(), dtype=np.float32).reshape(-1)
        except AudioFileError:
            raise
        except Exception as exc:
            raise AudioFileError(
                f"decoding {path.name} failed: {exc}",
                user_message=f"“{path.name}” could not be decoded.",
            ) from exc
    finally:
        container.close()


def decode_audio(path: Path, *, target_rate: int = TARGET_RATE) -> np.ndarray:
    """Decode a file to one mono float32 array at ``target_rate``."""
    blocks = [block for block in iter_audio(path, target_rate=target_rate) if block.size]
    if not blocks:
        raise AudioFileError(
            f"no audio samples decoded from {path.name}",
            user_message="This file contains no audio.",
        )
    data = np.concatenate(blocks)
    logger.debug("Decoded %s: %.1f s", path.name, data.size / target_rate)
    return data


def probe_audio(path: Path) -> AudioInfo:
    """Read format facts without decoding the whole file."""
    container = _open_container(path)
    try:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise AudioFileError(
                f"{path.name} has no audio stream", user_message="This file has no audio track."
            )
        duration = 0.0
        if stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        elif container.duration:
            duration = float(container.duration) / 1_000_000
        return AudioInfo(
            path=path,
            duration_seconds=max(0.0, duration),
            sample_rate=int(stream.rate or TARGET_RATE),
            channels=int(stream.channels or 1),
            format=path.suffix.lstrip(".").lower() or "unknown",
            size_bytes=path.stat().st_size,
        )
    finally:
        container.close()


def write_audio(path: Path, samples: np.ndarray, *, sample_rate: int = TARGET_RATE) -> Path:
    """Write mono float32 samples to a 16-bit WAV file."""
    from ..audio.wav import WavWriter

    writer = WavWriter(path, sample_rate=sample_rate)
    try:
        writer.write(samples)
    finally:
        writer.close()
    return path


def trim_silence(
    samples: np.ndarray,
    sample_rate: int = TARGET_RATE,
    *,
    threshold_db: float = -45.0,
    pad_seconds: float = 0.1,
) -> np.ndarray:
    """Drop leading/trailing silence so providers do not invent words on quiet audio."""
    from ..transcription.vad import trim_bounds

    data = np.asarray(samples, dtype=np.float32).ravel()
    if data.size == 0:
        return data
    start, end = trim_bounds(data, sample_rate, threshold_db=threshold_db, pad_seconds=pad_seconds)
    if start == end:
        return np.zeros(0, dtype=np.float32)
    return data[start:end]
