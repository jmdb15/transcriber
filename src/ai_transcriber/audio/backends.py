"""Capture backends: microphone via sounddevice, system audio via SoundCard.

Windows only offers loopback capture through WASAPI loopback devices. sounddevice's
``WasapiSettings`` has no loopback flag, so system audio uses SoundCard, which exposes
loopback endpoints as "microphones" when ``include_loopback=True``. Both backends
implement :class:`CaptureBackend`, so the recorder and the live session never import a
capture library directly and either library can be replaced on its own.

Backends always deliver mono ``float32`` frames at :data:`SAMPLE_RATE`.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.config import CaptureSource
from ..core.exceptions import AudioDeviceError
from ..core.logging import get_logger
from .wav import SAMPLE_RATE

logger = get_logger("audio.backends")

FrameSink = Callable[[np.ndarray], None]
ErrorHandler = Callable[[BaseException], None]


@dataclass(frozen=True)
class DeviceInfo:
    """A selectable capture endpoint."""

    id: str
    name: str
    kind: CaptureSource
    is_default: bool = False

    def __str__(self) -> str:
        suffix = " (default)" if self.is_default else ""
        return f"{self.name}{suffix}"


@runtime_checkable
class CaptureBackend(Protocol):
    """Anything that can push mono float32 frames at 16 kHz into a sink."""

    name: str

    def start(self, sink: FrameSink) -> None: ...

    def stop(self) -> None: ...


def resample(samples: np.ndarray, source_rate: int, target_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Linear resample of mono float32 audio. Good enough for speech capture."""
    if source_rate == target_rate:
        return np.asarray(samples, dtype=np.float32)
    data = np.asarray(samples, dtype=np.float32).ravel()
    if data.size == 0:
        return data
    duration = data.size / source_rate
    target_count = max(1, int(round(duration * target_rate)))
    source_positions = np.linspace(0.0, data.size - 1, num=data.size, dtype=np.float64)
    target_positions = np.linspace(0.0, data.size - 1, num=target_count, dtype=np.float64)
    resampled = np.interp(target_positions, source_positions, data)
    return resampled.astype(np.float32)


def _com_initialize() -> bool:
    """Initialise COM on the calling thread.

    SoundCard talks to WASAPI through COM, and a COM call from a thread that never
    initialised an apartment fails with ``CO_E_NOTINITIALIZED`` (0x800401F0). Capture is
    started from the UI's worker thread, so every thread that enumerates devices or
    records must initialise COM itself rather than relying on the window's thread.

    Returns True when this call initialised the apartment (S_FALSE and
    RPC_E_CHANGED_MODE mean it was already initialised, which is equally usable).
    """
    if not sys.platform == "win32":  # pragma: no cover - Windows only application
        return False
    try:
        import ctypes

        ole32 = ctypes.WinDLL("ole32", use_last_error=True)  # type: ignore[attr-defined]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        return ole32.CoInitializeEx(None, 0x2) == 0  # COINIT_MULTITHREADED
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("CoInitializeEx failed: %s", exc)
        return False


# --------------------------------------------------------------------- discovery


def list_microphones() -> list[DeviceInfo]:
    """Input devices reported by PortAudio. Empty when sounddevice is unusable."""
    try:
        import sounddevice as sd

        default_index = None
        try:
            default_index = sd.default.device[0]
        except Exception:
            default_index = None

        devices: list[DeviceInfo] = []
        for index, device in enumerate(sd.query_devices()):
            if int(device.get("max_input_channels", 0)) <= 0:
                continue
            devices.append(
                DeviceInfo(
                    id=str(index),
                    name=str(device.get("name", f"Input {index}")),
                    kind=CaptureSource.MICROPHONE,
                    is_default=(index == default_index),
                )
            )
        return devices
    except Exception as exc:  # pragma: no cover - machine dependent
        logger.warning("Could not list microphones: %s", exc)
        return []


def list_loopbacks() -> list[DeviceInfo]:
    """WASAPI loopback endpoints (what the speakers are currently playing)."""
    _com_initialize()
    try:
        import soundcard as sc

        microphones = sc.all_microphones(include_loopback=True)
        default_speaker_name = ""
        try:
            speaker = sc.default_speaker()
            default_speaker_name = speaker.name if speaker is not None else ""
        except Exception:
            default_speaker_name = ""

        found: list[DeviceInfo] = []
        for mic in microphones:
            name = str(mic.name)
            is_loopback = getattr(mic, "isloopback", False) or "<" in name
            if not is_loopback:
                continue
            found.append(
                DeviceInfo(
                    id=name,
                    name=name,
                    kind=CaptureSource.SYSTEM,
                    is_default=bool(default_speaker_name) and default_speaker_name in name,
                )
            )
        return found
    except Exception as exc:  # pragma: no cover - machine dependent
        logger.warning("Could not list loopback devices: %s", exc)
        return []


def default_device(kind: CaptureSource) -> DeviceInfo | None:
    devices = list_microphones() if kind is CaptureSource.MICROPHONE else list_loopbacks()
    if not devices:
        return None
    for device in devices:
        if device.is_default:
            return device
    return devices[0]


def _match(devices: list[DeviceInfo], wanted: str | None) -> DeviceInfo | None:
    """Resolve a configured device by exact id, index, or case-insensitive substring."""
    if not devices:
        return None
    if wanted:
        needle = wanted.strip().lower()
        for device in devices:
            if device.id.lower() == needle or device.name.lower() == needle:
                return device
        for device in devices:
            if needle in device.name.lower():
                return device
    return next((device for device in devices if device.is_default), None) or devices[0]


# ---------------------------------------------------------------------- backends


class MicBackend:
    """Microphone capture through sounddevice/PortAudio."""

    kind = CaptureSource.MICROPHONE

    def __init__(
        self,
        device: str | None = None,
        *,
        block_ms: int = 30,
        error_handler: ErrorHandler | None = None,
    ) -> None:
        self.name = f"microphone:{device or 'default'}"
        self._wanted = device
        self._block_ms = block_ms
        self._error_handler = error_handler
        self._sink: FrameSink | None = None
        self._stream: object | None = None
        self._rate = SAMPLE_RATE
        self._device_index: int | None = None
        self.device_name: str | None = None

    def start(self, sink: FrameSink) -> None:
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover - import guard
            raise AudioDeviceError(f"sounddevice unavailable: {exc}") from exc

        self._sink = sink
        chosen = _match(list_microphones(), self._wanted)
        if chosen is None and self._wanted:
            # Enumeration can fail while the audio service is busy; the UI always passes
            # a concrete selection, so fall back to that name instead of giving up.
            logger.warning("Microphone enumeration empty; opening %r directly", self._wanted)
            chosen = DeviceInfo(id=self._wanted, name=self._wanted, kind=CaptureSource.MICROPHONE)
        if chosen is None:
            raise AudioDeviceError(
                "No microphone was found. Connect one, or select another source.",
                user_message="No microphone is available.",
            )
        try:
            self._device_index = int(chosen.id)
        except ValueError:
            self._device_index = None

        last_error: BaseException | None = None
        for rate in (SAMPLE_RATE, 48000, 44100):
            try:
                stream = sd.InputStream(
                    device=self._device_index,
                    channels=1,
                    samplerate=rate,
                    dtype="float32",
                    blocksize=max(64, int(rate * self._block_ms / 1000)),
                    callback=self._callback,
                )
                stream.start()
                self._stream = stream
                self._rate = rate
                self.device_name = chosen.name
                logger.info("Microphone capture started: %s @ %s Hz", chosen.name, rate)
                return
            except Exception as exc:
                last_error = exc
        raise AudioDeviceError(
            f"Could not open microphone {chosen.name!r}: {last_error}",
            user_message=f"The microphone “{chosen.name}” could not be opened.",
        ) from last_error

    def _callback(self, indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        if status:
            logger.debug("sounddevice status: %s", status)
        if self._sink is None:
            return
        try:
            data = np.asarray(indata, dtype=np.float32)
            if data.ndim == 2:
                data = data[:, 0]
            self._sink(resample(data, self._rate))
        except Exception as exc:  # pragma: no cover - audio callback must not raise
            logger.exception("Frame sink failed")
            if self._error_handler is not None:
                self._error_handler(exc)

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        self._sink = None
        if stream is not None:
            try:
                stream.stop()  # type: ignore[attr-defined]
                stream.close()  # type: ignore[attr-defined]
            except Exception as exc:  # pragma: no cover
                logger.warning("Closing microphone stream failed: %s", exc)


class SoundCardLoopbackBackend:
    """System-audio capture through a WASAPI loopback device (SoundCard)."""

    kind = CaptureSource.SYSTEM

    def __init__(
        self,
        device: str | None = None,
        *,
        block_ms: int = 30,
        error_handler: ErrorHandler | None = None,
    ) -> None:
        self.name = f"system:{device or 'default'}"
        self._wanted = device
        self._block_ms = block_ms
        self._error_handler = error_handler
        self._recorder: object | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._rate = SAMPLE_RATE
        self._block = 480
        self.device_name: str | None = None

    def start(self, sink: FrameSink) -> None:
        _com_initialize()
        try:
            import soundcard as sc
        except Exception as exc:  # pragma: no cover - import guard
            raise AudioDeviceError(f"SoundCard unavailable: {exc}") from exc

        chosen = _match(list_loopbacks(), self._wanted)
        if chosen is None and self._wanted:
            # WASAPI enumeration can fail on a fresh thread; a name is enough to open.
            logger.warning("Loopback enumeration empty; opening %r directly", self._wanted)
            chosen = DeviceInfo(id=self._wanted, name=self._wanted, kind=CaptureSource.SYSTEM)
        if chosen is None:
            raise AudioDeviceError(
                "No system-audio (loopback) device was found. On Windows this needs an "
                "active output device.",
                user_message="No system audio device is available.",
            )

        try:
            microphone = sc.get_microphone(id=chosen.id, include_loopback=True)
        except Exception as exc:
            raise AudioDeviceError(
                f"Could not resolve loopback device {chosen.name!r}: {exc}",
                user_message=f"The output device “{chosen.name}” could not be opened.",
            ) from exc
        self._rate = SAMPLE_RATE
        self._block = max(128, int(SAMPLE_RATE * self._block_ms / 1000))
        try:
            recorder = microphone.recorder(samplerate=self._rate, channels=1)
            recorder.__enter__()
        except Exception as exc:
            raise AudioDeviceError(
                f"Could not open loopback device {chosen.name!r}: {exc}",
                user_message=f"The output device “{chosen.name}” could not be captured.",
            ) from exc

        self._recorder = recorder
        self.device_name = chosen.name
        self._stop.clear()
        self._sink = sink
        self._thread = threading.Thread(target=self._loop, name="ait-loopback", daemon=True)
        self._thread.start()
        logger.info("System capture started: %s @ %s Hz", chosen.name, self._rate)

    _sink: FrameSink | None = None

    def _loop(self) -> None:
        _com_initialize()
        recorder = self._recorder
        assert recorder is not None
        while not self._stop.is_set():
            try:
                block = recorder.record(numframes=self._block)  # type: ignore[attr-defined]
            except Exception as exc:  # device unplugged / output disabled
                logger.warning("Loopback read failed: %s", exc)
                self._stop.set()
                if self._error_handler is not None:
                    self._error_handler(
                        AudioDeviceError(
                            f"System audio capture stopped: {exc}",
                            user_message="System audio capture stopped; the output device "
                            "changed or was disconnected.",
                        )
                    )
                return
            if self._sink is None:
                continue
            data = np.asarray(block, dtype=np.float32)
            if data.ndim == 2:
                data = data.mean(axis=1)
            try:
                self._sink(resample(data, self._rate))
            except Exception as exc:  # pragma: no cover
                logger.exception("Frame sink failed")
                if self._error_handler is not None:
                    self._error_handler(exc)

    def stop(self) -> None:
        self._stop.set()
        self._sink = None
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        recorder = self._recorder
        self._recorder = None
        if recorder is not None:
            try:
                recorder.__exit__(None, None, None)  # type: ignore[attr-defined]
            except Exception as exc:  # pragma: no cover
                logger.warning("Closing loopback recorder failed: %s", exc)


def backend_for(
    source: CaptureSource,
    *,
    device: str | None = None,
    block_ms: int = 30,
    error_handler: ErrorHandler | None = None,
) -> CaptureBackend:
    """Build the backend for a capture source."""
    if source is CaptureSource.SYSTEM:
        return SoundCardLoopbackBackend(device, block_ms=block_ms, error_handler=error_handler)
    return MicBackend(device, block_ms=block_ms, error_handler=error_handler)
