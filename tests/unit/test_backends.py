"""Capture backends: device resolution, COM setup, and honest failure messages."""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest

from ai_transcriber.audio import backends
from ai_transcriber.audio.backends import SoundCardLoopbackBackend
from ai_transcriber.core.config import CaptureSource
from ai_transcriber.core.exceptions import AudioDeviceError


class _FakeRecorder:
    def __init__(self, samplerate: int) -> None:
        self.samplerate = samplerate

    def __enter__(self) -> _FakeRecorder:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def record(self, numframes: int) -> np.ndarray:
        return np.full((numframes, 1), 0.25, dtype=np.float32)


class _FakeMicrophone:
    name = "Speakers (Test Device)"
    isloopback = True

    def recorder(self, samplerate: int, channels: int = 1) -> _FakeRecorder:
        return _FakeRecorder(samplerate)


def _install_fake_soundcard(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.SimpleNamespace(
        get_microphone=lambda id, include_loopback=True: _FakeMicrophone(),
        all_microphones=lambda include_loopback=True: [_FakeMicrophone()],
    )
    monkeypatch.setitem(sys.modules, "soundcard", module)


def test_loopback_backend_opens_the_named_device_when_enumeration_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COM on a worker thread once failed with 0x800401F0, leaving the device list empty."""
    _install_fake_soundcard(monkeypatch)
    monkeypatch.setattr(backends, "list_loopbacks", lambda: [])
    initialised: list[bool] = []
    monkeypatch.setattr(backends, "_com_initialize", lambda: initialised.append(True))

    frames: list[np.ndarray] = []
    backend = SoundCardLoopbackBackend(device="Speakers (Test Device)")
    backend.start(frames.append)
    time.sleep(0.2)
    backend.stop()

    assert initialised, "COM must be initialised before talking to WASAPI"
    assert backend.device_name == "Speakers (Test Device)"
    assert frames, "frames from the opened device should reach the sink"


def test_missing_loopback_device_reports_a_helpful_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_soundcard(monkeypatch)
    monkeypatch.setattr(backends, "list_loopbacks", lambda: [])

    backend = SoundCardLoopbackBackend()
    with pytest.raises(AudioDeviceError) as error:
        backend.start(lambda frames: None)
    assert error.value.user_message == "No system audio device is available."


def test_com_initialize_is_safe_to_call_twice() -> None:
    """A thread that already owns an apartment must not be initialised again."""
    backends._com_initialize()
    assert backends._com_initialize() is False
    if sys.platform != "win32":  # pragma: no cover - Windows only application
        assert backends._com_initialize() is False


def test_backend_for_selects_the_loopback_backend() -> None:
    backend = backends.backend_for(CaptureSource.SYSTEM)
    assert isinstance(backend, SoundCardLoopbackBackend)
    assert backends.backend_for(CaptureSource.MICROPHONE).kind is CaptureSource.MICROPHONE
