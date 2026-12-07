"""Audio decoding, resampling and probing built on PyAV."""

from .audio_io import (
    decode_audio,
    probe_audio,
    trim_silence,
    write_audio,
)

__all__ = ["decode_audio", "probe_audio", "trim_silence", "write_audio"]
