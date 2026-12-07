"""Microphone and system-audio capture behind one backend protocol."""

from .backends import (
    CaptureBackend,
    DeviceInfo,
    MicBackend,
    SoundCardLoopbackBackend,
    backend_for,
    list_loopbacks,
    list_microphones,
)
from .recorder import Recorder, RecordingInfo
from .wav import SAMPLE_RATE, WavWriter, to_pcm16

__all__ = [
    "SAMPLE_RATE",
    "CaptureBackend",
    "DeviceInfo",
    "MicBackend",
    "Recorder",
    "RecordingInfo",
    "SoundCardLoopbackBackend",
    "WavWriter",
    "backend_for",
    "list_loopbacks",
    "list_microphones",
    "to_pcm16",
]
