"""Continuous transcription of microphone or system audio.

The session owns three loops and nothing else:

1. The audio backend pushes 16 kHz frames into a sink (audio thread).
2. A worker cuts the growing buffer at silence once it is long enough, transcribes
   that window with the configured provider, and emits timestamped segments.
3. Finalized text is optionally handed to a :class:`Typewriter`, which types it into
   whatever application currently has focus.

Timestamps are absolute seconds since the session started, and they stay aligned with
the recording because paused audio is never appended to the buffer.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np

from ..audio.backends import CaptureBackend, backend_for
from ..audio.recorder import Recorder
from ..audio.wav import SAMPLE_RATE
from ..core.config import CaptureSource, Settings, TranscriptionMode
from ..core.exceptions import AITranscriberError, AudioDeviceError, OutputError
from ..core.logging import get_logger
from ..output.typewriter import TextSink
from ..transcription.schemas import Segment
from ..transcription.vad import find_silence_cut, has_speech, trim_bounds

logger = get_logger("live.session")

MIN_PIECE_SECONDS = 0.30
#: A window may be cut this early when the speaker has already paused, so a spoken
#: sentence is transcribed as soon as it ends instead of waiting for a full chunk.
EARLY_CUT_SECONDS = 1.5
#: How much of the previous window's text is handed back as decoding context. Enough
#: for the last phrase, small enough to stay well inside Whisper's 224-token prompt.
PROMPT_TAIL_CHARACTERS = 160
MAX_WORKER_FAILURES = 3
# How long to listen before telling the user that nothing is arriving.
CAPTURE_WARNING_SECONDS = 8.0
SILENT_WINDOWS_BEFORE_WARNING = 2


class LiveState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True)
class LiveEvent:
    """Something the UI should display. Emitted from background threads."""

    kind: str  # started | level | transcript | warning | error | stopped | state
    text: str = ""
    segments: tuple[Segment, ...] = ()
    level: float = 0.0
    detail: str = ""
    elapsed: float = 0.0
    backlog: float = 0.0
    provider: str = ""


@dataclass
class SessionStats:
    pieces: int = 0
    failures: int = 0
    characters: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started_at


def describe_engine(settings: Settings) -> str:
    """The engine label shown while capturing, so cloud use is never hidden."""
    mode = settings.transcription_mode
    if mode is TranscriptionMode.LOCAL or not settings.cloud_configured:
        return f"local · {settings.local_model_size.value}"
    if not settings.cloud_consent:
        return f"local · {settings.local_model_size.value} (cloud not enabled)"
    if mode is TranscriptionMode.HYBRID:
        return f"cloud · {settings.cloud_transcription_model} (local fallback)"
    return f"cloud · {settings.cloud_transcription_model}"


class LiveSession:
    """Capture-to-text loop with start/stop/pause and optional auto-typing."""

    def __init__(
        self,
        settings: Settings,
        manager,
        *,
        on_event,
        backend: CaptureBackend | None = None,
        sink: TextSink | None = None,
        recording_path: Path | None = None,
        language: str | None = None,
    ) -> None:
        self.settings = settings
        self.manager = manager
        self.on_event = on_event
        self.language = language
        self.state = LiveState.IDLE
        self.stats = SessionStats()

        self._backend = backend
        self._recorder = Recorder(recording_path) if recording_path is not None else None
        self._last_recording_path: Path | None = recording_path
        self._sink = sink
        self._sink_failures = 0

        self._lock = threading.Lock()
        self._pending = np.zeros(0, dtype=np.float32)
        self._stream_seconds = 0.0
        self._level = 0.0
        self._last_level_emit = 0.0
        self._paused = False

        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._backlog_warned_at = 0.0
        self._engine_label = describe_engine(settings)
        self._started_at = time.perf_counter()
        self._windows_inspected = 0
        self._speech_seen = False
        self._capture_warned = False
        self._prompt_tail = ""

    # -- lifecycle ------------------------------------------------------
    def start(self) -> None:
        if self.state is LiveState.RUNNING:
            return
        if not self._engine_available():
            raise AITranscriberError(
                "no transcription engine is configured",
                user_message="No transcription engine is available; check the settings.",
            )

        sink_target = self._sink
        if self._backend is None:
            self._backend = backend_for(
                self.settings.capture_source,
                device=(
                    self.settings.input_device
                    if self.settings.capture_source.value == "microphone"
                    else self.settings.loopback_device
                ),
                block_ms=self.settings.capture_block_ms,
                error_handler=self._on_backend_error,
            )

        self._stop.clear()
        self._started_at = time.perf_counter()
        self._windows_inspected = 0
        self._speech_seen = False
        self._capture_warned = False
        self._prompt_tail = ""
        self.state = LiveState.RUNNING
        try:
            self._backend.start(self._on_frames)
        except AudioDeviceError as exc:
            self.state = LiveState.ERROR
            self._emit(LiveEvent("error", detail=exc.user_message, provider=self._engine_label))
            raise

        self._worker = threading.Thread(target=self._run, name="ait-live", daemon=True)
        self._worker.start()
        self._emit(
            LiveEvent(
                "started",
                detail=f"Listening via {self._source_label()}",
                provider=self._engine_label,
            )
        )
        logger.info(
            "Live session started: source=%s engine=%s typing=%s",
            self.settings.capture_source.value,
            self._engine_label,
            sink_target is not None,
        )

    def stop(self) -> None:
        if self.state in (LiveState.IDLE, LiveState.STOPPING):
            return
        self.state = LiveState.STOPPING
        self._stop.set()
        backend = self._backend
        if backend is not None:
            try:
                backend.stop()
            except Exception as exc:  # pragma: no cover - shutdown best effort
                logger.warning("Stopping capture failed: %s", exc)
        worker = self._worker
        self._worker = None
        if worker is not None and worker.is_alive():
            worker.join(timeout=30.0)
        self._paused = False
        self.state = LiveState.IDLE
        self._emit(
            LiveEvent(
                "stopped",
                detail=f"{self.stats.pieces} segment window(s), {self.stats.characters} characters",
                elapsed=self.stats.elapsed,
                provider=self._engine_label,
            )
        )
        logger.info("Live session stopped after %.1f s", self.stats.elapsed)

    def pause(self) -> None:
        if self.state is not LiveState.RUNNING:
            return
        with self._lock:
            self._paused = True
        if self._recorder is not None:
            self._recorder.pause()
        # The paused audio is never transcribed, so the previous sentence is no longer
        # the context the next window continues.
        self._prompt_tail = ""
        self.state = LiveState.PAUSED
        self._emit(LiveEvent("state", detail="paused"))

    def resume(self) -> None:
        if self.state is not LiveState.PAUSED:
            return
        with self._lock:
            self._paused = False
        if self._recorder is not None:
            self._recorder.resume()
        self.state = LiveState.RUNNING
        self._emit(LiveEvent("state", detail="running"))

    @property
    def engine_label(self) -> str:
        return self._engine_label

    @property
    def recording_path(self) -> Path | None:
        if self._recorder is not None:
            return self._recorder.path
        return self._last_recording_path

    # -- audio thread ---------------------------------------------------
    def _on_frames(self, frames: np.ndarray) -> None:
        data = np.asarray(frames, dtype=np.float32).ravel()
        if data.size == 0:
            return
        with self._lock:
            if self._paused or self._stop.is_set():
                return
            self._pending = (
                data.copy() if self._pending.size == 0 else np.concatenate([self._pending, data])
            )
            self._stream_seconds += data.size / SAMPLE_RATE
            self._level = float(np.max(np.abs(data)))
            emit_level = (time.perf_counter() - self._last_level_emit) >= 0.1
            if emit_level:
                self._last_level_emit = time.perf_counter()
                level = self._level
        if self._recorder is not None:
            self._recorder.write(data)
        if emit_level:
            self._emit(LiveEvent("level", level=level, elapsed=self._stream_seconds))

    def _on_backend_error(self, error: BaseException) -> None:
        message = getattr(error, "user_message", None) or str(error)
        logger.warning("Capture backend error: %s", error)
        self._emit(LiveEvent("error", detail=message, provider=self._engine_label))
        self._stop.set()

    # -- worker ---------------------------------------------------------
    def _run(self) -> None:
        while True:
            stopping = self._stop.is_set()
            self._check_capture()
            piece, start_seconds, hard_cut = self._take_piece(stopping=stopping)
            if piece is None:
                if stopping:
                    break
                time.sleep(0.05)
                continue
            try:
                self._process(piece, start_seconds, hard_cut=hard_cut)
            except Exception as exc:  # noqa: BLE001 - keep the session alive
                self.stats.failures += 1
                logger.warning("Live chunk failed: %s", exc)
                message = getattr(exc, "user_message", None) or str(exc)
                self._emit(LiveEvent("warning", detail=message, provider=self._engine_label))
                if self.stats.failures >= MAX_WORKER_FAILURES:
                    self._fail(message)
                    return
                time.sleep(0.5)
        self._close_recording()

    def _check_capture(self) -> None:
        """Warn once when the selected device delivers nothing usable.

        Without this the window looks like it is listening while the endpoint is silent
        (a browser playing to another output device, a muted microphone), which is the
        most common reason nothing ever appears.
        """
        if self._capture_warned or self._speech_seen or self.state is not LiveState.RUNNING:
            return
        elapsed = time.perf_counter() - self._started_at
        inspected = self._windows_inspected >= SILENT_WINDOWS_BEFORE_WARNING
        stalled = self._stream_seconds <= 0.0 and elapsed >= CAPTURE_WARNING_SECONDS
        if not (inspected or stalled):
            return
        self._capture_warned = True
        logger.warning("No speech from %s", self._source_label())
        self._emit(
            LiveEvent(
                "warning",
                detail=self._capture_message(),
                provider=self._engine_label,
            )
        )

    def _source_label(self) -> str:
        name = getattr(self._backend, "device_name", None)
        if name:
            return f"“{name}”"
        if self.settings.capture_source is CaptureSource.SYSTEM:
            return "the system audio device"
        return "the microphone"

    def _capture_message(self) -> str:
        source = self._source_label()
        if self._stream_seconds <= 0.0:
            return (
                f"No audio is arriving from {source}. If sound is playing, choose the device it "
                "plays to in the Source and Device menus, then press Refresh."
            )
        if self.settings.capture_source is CaptureSource.SYSTEM:
            return (
                f"Only silence is arriving from {source}. Playing sound is most likely going to "
                "a different output device: pick that device above (or make it the Windows "
                "default output) and start listening again."
            )
        return (
            f"Only silence is arriving from {source}. Check that this microphone is the one you "
            "are speaking into and that Windows is not muting it."
        )

    def _take_piece(self, *, stopping: bool) -> tuple[np.ndarray | None, float, bool]:
        with self._lock:
            if self._paused:
                return None, 0.0, False
            duration = self._pending.size / SAMPLE_RATE
            if duration <= 0.0:
                return None, 0.0, False
            if duration < MIN_PIECE_SECONDS:
                return None, 0.0, False

            chunk_seconds = self.settings.live_chunk_seconds
            hard_cut = False
            if stopping:
                cut = duration
            elif duration > chunk_seconds * 3:
                # Transcription is far behind: cut immediately and warn, rather than
                # letting memory and latency grow without bound.
                cut = chunk_seconds
                hard_cut = True
            else:
                # Waiting for a full chunk before transcribing is what made dictation
                # feel 5-10 s late: a finished sentence sat in the buffer until six
                # seconds of mostly silence had collected. Cutting at the first pause
                # after a sentence starts returns the words about a second after the
                # speaker stops, and a mid-sentence cut is only used at the chunk limit.
                cut = find_silence_cut(
                    self._pending,
                    SAMPLE_RATE,
                    earliest_seconds=max(
                        MIN_PIECE_SECONDS, min(EARLY_CUT_SECONDS, chunk_seconds * 0.5)
                    ),
                    latest_seconds=min(duration, chunk_seconds * 1.3),
                    threshold_db=self.settings.live_silence_db,
                )
                if cut is None:
                    if duration < chunk_seconds:
                        return None, 0.0, False
                    cut = chunk_seconds

            count = int(cut * SAMPLE_RATE)
            if count <= 0:
                return None, 0.0, False
            start_seconds = self._stream_seconds - self._pending.size / SAMPLE_RATE
            piece = self._pending[:count].copy()
            self._pending = self._pending[count:]
        return piece, start_seconds, hard_cut

    def _process(self, piece: np.ndarray, start_seconds: float, *, hard_cut: bool) -> None:
        trim_start, trim_end = trim_bounds(
            piece,
            SAMPLE_RATE,
            threshold_db=self.settings.live_silence_db,
            pad_seconds=0.15,
        )
        self._windows_inspected += 1
        if trim_end - trim_start < int(MIN_PIECE_SECONDS * SAMPLE_RATE):
            logger.debug("Skipping silent window at %.2f s", start_seconds)
            return
        window = piece[trim_start:trim_end]
        absolute_start = start_seconds + trim_start / SAMPLE_RATE
        if not has_speech(window, SAMPLE_RATE, threshold_db=-55.0, min_ratio=0.02):
            return
        self._speech_seen = True
        if hard_cut and time.perf_counter() - self._backlog_warned_at > 30.0:
            self._backlog_warned_at = time.perf_counter()
            self._emit(
                LiveEvent(
                    "warning",
                    detail="Transcription is behind the live audio; the queue was cut short.",
                    provider=self._engine_label,
                )
            )

        result, warnings = self.manager.transcribe_samples(
            window,
            offset_seconds=absolute_start,
            language=self.language,
            prompt_context=self._prompt_tail or None,
        )
        for warning in warnings:
            self._emit(LiveEvent("warning", detail=warning, provider=self._engine_label))
        if not result.text.strip():
            return
        self._prompt_tail = result.text.strip()[-PROMPT_TAIL_CHARACTERS:]

        segments = result.segments or [
            Segment(
                start=absolute_start,
                end=absolute_start + len(window) / SAMPLE_RATE,
                text=result.text,
            )
        ]
        self.stats.pieces += 1
        self.stats.characters += len(result.text)
        backlog = self._pending.size / SAMPLE_RATE
        self._emit(
            LiveEvent(
                "transcript",
                text=result.text,
                segments=tuple(segments),
                elapsed=absolute_start,
                backlog=backlog,
                provider=self._engine_label,
            )
        )
        self._type_out(segments)

    def _type_out(self, segments: list[Segment]) -> None:
        if self._sink is None:
            return
        separator = "\n" if self.settings.auto_type_newline else " "
        for segment in segments:
            if not segment.text:
                continue
            try:
                self._sink.send(segment.text + separator)
                self._sink_failures = 0
            except OutputError as exc:
                self._sink_failures += 1
                self._emit(LiveEvent("warning", detail=exc.user_message))
                if self._sink_failures >= 2:
                    logger.warning("Auto-type disabled after repeated focus errors")
                    self._sink = None
                    self._emit(
                        LiveEvent(
                            "warning",
                            detail=(
                                "Typing stopped: the text could not be sent to the focused "
                                "window. Click the window you want, then resume."
                            ),
                            provider=self._engine_label,
                        )
                    )
                    return

    def _fail(self, message: str) -> None:
        self.state = LiveState.ERROR
        self._emit(LiveEvent("error", detail=message, provider=self._engine_label))
        try:
            if self._backend is not None:
                self._backend.stop()
        except Exception:  # pragma: no cover
            pass
        self._close_recording()

    def _close_recording(self) -> None:
        recorder = self._recorder
        self._recorder = None
        if recorder is not None:
            try:
                info = recorder.close()
                self._last_recording_path = info.path
                self._emit(LiveEvent("state", detail=f"recording saved: {info.path}"))
            except Exception as exc:  # pragma: no cover
                logger.warning("Closing recording failed: %s", exc)

    def _emit(self, event: LiveEvent) -> None:
        try:
            self.on_event(event)
        except Exception:  # pragma: no cover - UI callback must not kill capture
            logger.exception("Live event handler failed")

    def _engine_available(self) -> bool:
        try:
            primary, _ = self.manager._providers_for_mode([])
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not resolve a provider: %s", exc)
            return False
        return primary is not None
