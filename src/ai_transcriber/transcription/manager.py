"""Provider selection, retries, fallback and chunk orchestration.

One place decides which engine runs, how many times a failed chunk is retried, and
when a cloud failure is allowed to hand the audio to the local engine. The UI and the
live session call this module and never touch a provider directly.
"""

from __future__ import annotations

import inspect
import random
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..audio.wav import SAMPLE_RATE
from ..core.config import TranscriptionMode
from ..core.exceptions import (
    AITranscriberError,
    ProviderError,
    ProviderUnavailableError,
    TranscriptionError,
    is_fallback_eligible,
    is_retryable,
)
from ..core.logging import get_logger
from ..processing.audio_io import decode_audio
from .base import BaseTranscriptionProvider
from .chunking import plan_chunks, slice_chunk, write_chunk
from .merge import merge_pieces
from .providers.faster_whisper import FasterWhisperProvider
from .providers.freellmapi import FreeLLMAPIProvider
from .schemas import TranscriptResult
from .vad import has_speech

logger = get_logger("transcription.manager")

ProgressCallback = Callable[[float], None]
BACKOFF_BASE_SECONDS = 1.5
BACKOFF_MAX_SECONDS = 20.0


def _accepts_keyword(func: Callable[..., object], keyword: str) -> bool:
    """Whether a provider's live method takes an optional keyword we want to pass."""
    try:
        return keyword in inspect.signature(func).parameters
    except (TypeError, ValueError):  # pragma: no cover - C callables
        return False


@dataclass
class ChunkStatus:
    """Outcome of one chunk, shown in the UI and logged on failure."""

    index: int
    start: float
    end: float
    provider: str
    ok: bool = True
    skipped: bool = False
    error: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class JobResult:
    """Everything a finished job produced, including how it got there."""

    result: TranscriptResult
    provider: str
    model: str | None = None
    fallback_from: str | None = None
    chunks: list[ChunkStatus] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    audio_path: Path | None = None

    @property
    def used_cloud(self) -> bool:
        return self.provider == "freellmapi" or self.result.provider == "freellmapi"


class TranscriptionManager:
    """Runs a job end to end with one primary provider and an optional fallback."""

    def __init__(
        self,
        settings,
        *,
        local: BaseTranscriptionProvider | None = None,
        cloud: BaseTranscriptionProvider | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int | None = None,
    ) -> None:
        self.settings = settings
        self._local = local
        self._cloud = cloud
        self._sleep = sleep
        self._max_retries = settings.max_retries if max_retries is None else max_retries

    # -- provider construction ------------------------------------------
    @property
    def local(self) -> BaseTranscriptionProvider:
        if self._local is None:
            self._local = FasterWhisperProvider(
                model_size=self.settings.local_model_size.value,
                device=self.settings.local_device.value,
                compute_type=self.settings.local_compute_type,
                models_dir=self.settings.models_path,
            )
        return self._local

    @property
    def cloud(self) -> BaseTranscriptionProvider:
        if self._cloud is None:
            key = self.settings.freellmapi_api_key
            self._cloud = FreeLLMAPIProvider(
                base_url=self.settings.freellmapi_base_url,
                api_key=key.get_secret_value() if key is not None else None,
                model=self.settings.cloud_transcription_model,
                timeout=self.settings.request_timeout_seconds,
                max_upload_bytes=int(self.settings.chunk_max_upload_mb * 1024 * 1024),
            )
        return self._cloud

    def provider_status(self) -> dict[str, tuple[bool, str]]:
        """Availability of each engine, for ``--check`` and the settings panel."""
        status: dict[str, tuple[bool, str]] = {}
        try:
            status[self.local.name] = self.local.is_available()
        except Exception as exc:  # pragma: no cover - defensive
            status["faster-whisper"] = (False, str(exc))
        if self.settings.cloud_configured:
            status[self.cloud.name] = self.cloud.is_available()
        else:
            status["freellmapi"] = (False, "no API key configured")
        return status

    def _providers_for_mode(
        self, warnings: list[str]
    ) -> tuple[BaseTranscriptionProvider, BaseTranscriptionProvider | None]:
        mode = self.settings.transcription_mode
        if mode is TranscriptionMode.LOCAL:
            return self.local, None

        cloud_ready = self.settings.cloud_configured and self.settings.cloud_consent
        if not cloud_ready:
            reason = (
                "cloud uploads are not enabled (AIT_CLOUD_CONSENT=false)"
                if self.settings.cloud_configured
                else "no cloud API key is configured"
            )
            warnings.append(f"{reason}; transcribing locally instead.")
            return self.local, None

        fallback = None if mode is TranscriptionMode.CLOUD else self.local
        return self.cloud, fallback

    # -- retries --------------------------------------------------------
    def _transcribe_with_retries(
        self,
        provider: BaseTranscriptionProvider,
        audio: Path | np.ndarray,
        *,
        offset_seconds: float,
        cancel: threading.Event | None,
        language: str | None = None,
        progress: ProgressCallback | None = None,
        prompt_context: str | None = None,
    ) -> TranscriptResult:
        attempt = 0
        while True:
            self._raise_if_cancelled(cancel)
            try:
                if isinstance(audio, np.ndarray):
                    transcribe = getattr(provider, "transcribe_samples", None)
                    if transcribe is None:
                        raise TranscriptionError(
                            f"{provider.name} cannot transcribe an in-memory buffer"
                        )
                    kwargs: dict[str, object] = {
                        "offset_seconds": offset_seconds,
                        "language": language,
                        "progress": progress,
                        "cancel": cancel,
                    }
                    if prompt_context is not None and _accepts_keyword(
                        transcribe, "prompt_context"
                    ):
                        kwargs["prompt_context"] = prompt_context
                    return transcribe(audio, **kwargs)
                return provider.transcribe(
                    audio,
                    offset_seconds=offset_seconds,
                    language=language,
                    progress=progress,
                    cancel=cancel,
                )
            except AITranscriberError as exc:
                if attempt >= self._max_retries or not is_retryable(exc):
                    raise
                delay = min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * (2**attempt))
                delay += random.uniform(0, delay / 4)
                attempt += 1
                logger.warning(
                    "%s failed (%s); retry %d/%d in %.1fs",
                    provider.name,
                    exc,
                    attempt,
                    self._max_retries,
                    delay,
                )
                self._sleep(delay)

    @staticmethod
    def _raise_if_cancelled(cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.is_set():
            raise TranscriptionError("job cancelled", user_message="Transcription was cancelled.")

    # -- file jobs ------------------------------------------------------
    def transcribe_file(
        self,
        path: Path,
        *,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
        language: str | None = None,
    ) -> JobResult:
        started = time.perf_counter()
        path = Path(path)
        warnings: list[str] = []
        primary, fallback = self._providers_for_mode(warnings)
        logger.info("Transcribing %s with %s", path.name, primary.name)

        self._notify(progress, 0.02)
        samples = decode_audio(path)
        duration = samples.size / float(SAMPLE_RATE)
        self._raise_if_cancelled(cancel)
        self._notify(progress, 0.08)

        chunks = plan_chunks(
            samples,
            SAMPLE_RATE,
            target_seconds=self.settings.chunk_target_seconds,
            max_upload_bytes=primary.max_upload_bytes,
            threshold_db=-45.0,
        )
        if not chunks:
            raise TranscriptionError(
                f"{path.name} produced no audio chunks",
                user_message="This file contains no usable audio.",
            )

        statuses: list[ChunkStatus] = []
        pieces: list[tuple[float, float, TranscriptResult]] = []
        active: BaseTranscriptionProvider = primary
        fallback_from: str | None = None

        with tempfile.TemporaryDirectory(prefix="ait-chunks-", dir=self._tmp_dir()) as workdir:
            for position, chunk in enumerate(chunks):
                self._raise_if_cancelled(cancel)
                status = ChunkStatus(
                    index=chunk.index,
                    start=chunk.start,
                    end=chunk.end,
                    provider=active.name,
                )
                chunk_samples = slice_chunk(samples, SAMPLE_RATE, chunk)
                if not has_speech(chunk_samples, SAMPLE_RATE, threshold_db=-50.0):
                    status.skipped = True
                    statuses.append(status)
                    pieces.append(
                        (chunk.start, chunk.end, TranscriptResult(text="", provider=active.name))
                    )
                    self._notify(progress, self._chunk_progress(position, len(chunks)))
                    continue

                chunk_path = write_chunk(
                    Path(workdir) / f"chunk-{chunk.index:05d}.wav", chunk_samples, SAMPLE_RATE
                )
                try:
                    result = self._transcribe_with_retries(
                        active,
                        chunk_path,
                        offset_seconds=chunk.start,
                        cancel=cancel,
                        language=language,
                    )
                except AITranscriberError as exc:
                    if fallback is None or not is_fallback_eligible(exc):
                        status.ok = False
                        status.error = str(exc)
                        statuses.append(status)
                        raise
                    fallback_from = active.name
                    message = (
                        f"{active.name} failed ({exc.user_message}); "
                        f"continuing with {fallback.name}."
                    )
                    logger.warning(message)
                    warnings.append(message)
                    active = fallback
                    status.provider = active.name
                    result = self._transcribe_with_retries(
                        active,
                        chunk_path,
                        offset_seconds=chunk.start,
                        cancel=cancel,
                        language=language,
                    )
                statuses.append(status)
                pieces.append((chunk.start, chunk.end, result))
                self._notify(progress, self._chunk_progress(position, len(chunks)))

        merged = merge_pieces(
            pieces,
            provider=active.name,
            model=getattr(active, "model", None),
            language=next((r.language for _, _, r in pieces if r.language), None),
            audio_duration=duration,
        )
        if not merged.text:
            warnings.append("No speech was detected in this file.")
        self._notify(progress, 1.0)

        return JobResult(
            result=merged,
            provider=primary.name,
            model=getattr(active, "model", None),
            fallback_from=fallback_from,
            chunks=statuses,
            warnings=warnings,
            elapsed_seconds=time.perf_counter() - started,
            audio_path=path,
        )

    # -- live chunks ----------------------------------------------------
    def transcribe_samples(
        self,
        samples: np.ndarray,
        *,
        offset_seconds: float = 0.0,
        language: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
        prompt_context: str | None = None,
    ) -> tuple[TranscriptResult, list[str]]:
        """Transcribe one live window. Returns the result and any warnings.

        ``prompt_context`` (the previous window's text) is handed to providers that can
        use it to keep sentence boundaries continuous across windows.
        """
        warnings: list[str] = []
        primary, fallback = self._providers_for_mode(warnings)
        buffer = np.asarray(samples, dtype=np.float32)
        try:
            result = self._transcribe_with_retries(
                primary,
                buffer,
                offset_seconds=offset_seconds,
                cancel=cancel,
                language=language,
                progress=progress,
                prompt_context=prompt_context,
            )
        except AITranscriberError as exc:
            if fallback is None or not is_fallback_eligible(exc):
                raise
            warnings.append(f"{primary.name} failed ({exc.user_message}); used {fallback.name}.")
            logger.warning(warnings[-1])
            result = self._transcribe_with_retries(
                fallback,
                buffer,
                offset_seconds=offset_seconds,
                cancel=cancel,
                language=language,
                progress=progress,
                prompt_context=prompt_context,
            )
        return result, warnings

    # -- helpers --------------------------------------------------------
    def _tmp_dir(self) -> str | None:
        try:
            path = self.settings.tmp_path
            path.mkdir(parents=True, exist_ok=True)
            return str(path)
        except Exception:  # pragma: no cover - fall back to system temp
            return None

    @staticmethod
    def _notify(progress: ProgressCallback | None, value: float) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, value)))

    @staticmethod
    def _chunk_progress(position: int, total: int) -> float:
        if total <= 0:
            return 1.0
        return 0.08 + 0.9 * ((position + 1) / total)

    def ensure_provider_ready(self) -> None:
        """Raise a clear error before a job starts if the local model cannot load."""
        primary, fallback = self._providers_for_mode([])
        if isinstance(primary, FasterWhisperProvider):
            try:
                primary.warm_up()
            except ProviderError as exc:
                if fallback is None:
                    raise ProviderUnavailableError(str(exc)) from exc


def describe_chunk_plan(
    duration_seconds: float, *, target_seconds: float, max_upload_bytes: int
) -> tuple[int, float]:
    """Rough chunk count and effective length, for an estimate shown before starting."""
    from .chunking import max_chunk_seconds

    cap = max_chunk_seconds(max_upload_bytes)
    effective = max(1.0, min(target_seconds, cap)) if cap else target_seconds
    count = max(1, int(-(-duration_seconds // effective)))
    return count, effective
