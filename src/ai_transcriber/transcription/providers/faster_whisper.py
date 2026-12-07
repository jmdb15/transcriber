"""Local transcription with faster-whisper / CTranslate2.

Everything is CPU-friendly by default (``int8``), and the model is downloaded into the
application's own ``models`` folder on first use so it survives app updates and never
lands inside the repository or a packaged bundle.

The model object is created lazily and injectable, which keeps the provider testable
without a 500 MB download.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...core.exceptions import ProviderUnavailableError, TranscriptionError
from ...core.logging import get_logger
from ...processing.audio_io import decode_audio
from ..base import BaseTranscriptionProvider, ProgressCallback
from ..schemas import Segment, TranscriptResult

logger = get_logger("transcription.faster_whisper")

LOCAL_UPLOAD_LIMIT = 1 << 30  # no real limit: nothing is uploaded

#: Whisper copies the style of ``initial_prompt``. Short live windows come back as
#: lowercase run-on text when the decoder is primed with nothing, so every call is
#: primed with ordinary punctuated prose. It costs no decoding time.
PUNCTUATION_PROMPT = (
    "Hello, and welcome back. Today we're going to review the plan, then take "
    "questions. Okay? Great. Let's begin."
)

#: How much of the previous live window's text is offered back as context. Whisper's
#: prompt budget is 224 tokens; 200 characters leaves room for ``PUNCTUATION_PROMPT``
#: and keeps the last phrase or two, which is all a sentence boundary needs.
PROMPT_CONTEXT_CHARACTERS = 200


class FasterWhisperProvider(BaseTranscriptionProvider):
    """Runs Whisper locally through faster-whisper."""

    name = "faster-whisper"
    is_cloud = False
    supports_timestamps = True
    max_upload_bytes = LOCAL_UPLOAD_LIMIT

    def __init__(
        self,
        *,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        models_dir: Path | None = None,
        model_factory: Callable[..., Any] | None = None,
        download_root: Path | None = None,
        initial_prompt: str | None = PUNCTUATION_PROMPT,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.models_dir = models_dir or download_root
        self.initial_prompt = initial_prompt
        self._model_factory = model_factory
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def model(self) -> str | None:
        return self.model_size

    # -- setup ----------------------------------------------------------
    def _resolve_device(self) -> tuple[str, str]:
        """Pick a device/compute type pair that CTranslate2 will accept."""
        device = (self.device or "auto").lower()
        compute = (self.compute_type or "int8").lower()
        if device == "auto":
            device = "cpu"
            compute = "int8" if compute in {"int8", "auto"} else compute
        if device == "cuda" and compute in {"int8", "auto"}:
            compute = "float16"
        return device, compute

    def _load_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            if self._model_factory is not None:
                factory = self._model_factory
            else:
                try:
                    from faster_whisper import WhisperModel
                except Exception as exc:  # pragma: no cover - import guard
                    raise ProviderUnavailableError(
                        f"faster-whisper could not be imported: {exc}",
                        user_message="The local transcription engine is not installed correctly.",
                    ) from exc
                factory = WhisperModel

            device, compute = self._resolve_device()
            logger.info(
                "Loading faster-whisper model %s on %s (%s)", self.model_size, device, compute
            )
            try:
                self._model = factory(
                    self.model_size,
                    device=device,
                    compute_type=compute,
                    download_root=str(self.models_dir) if self.models_dir else None,
                )
            except Exception as exc:
                raise ProviderUnavailableError(
                    f"could not load faster-whisper model {self.model_size!r}: {exc}",
                    user_message=(
                        f"The local model “{self.model_size}” could not be loaded. "
                        "Check the internet connection for the first download."
                    ),
                ) from exc
            return self._model

    def warm_up(self) -> None:
        """Load the model ahead of the first chunk."""
        self._load_model()

    def is_available(self) -> tuple[bool, str]:
        try:
            import faster_whisper  # noqa: F401
        except Exception as exc:  # pragma: no cover - import guard
            return False, f"faster-whisper not importable: {exc}"
        if self._model is None and not self._model_downloaded():
            return True, f"model {self.model_size!r} downloads on first use"
        return True, f"model {self.model_size!r} ready"

    def _model_downloaded(self) -> bool:
        if self.models_dir is None:
            return False
        return any(self.models_dir.glob(f"*{self.model_size}*")) or any(
            self.models_dir.glob("models--*")
        )

    def _compose_prompt(self, context: str | None) -> str | None:
        """Style primer plus the tail of the previous window, within the token budget."""
        base = self.initial_prompt or ""
        context = " ".join((context or "").split())
        if len(context) > PROMPT_CONTEXT_CHARACTERS:
            context = context[-PROMPT_CONTEXT_CHARACTERS:]
            boundary = context.find(" ")
            if 0 <= boundary < 20:
                context = context[boundary + 1 :]
        if not context:
            return base or None
        return f"{base} {context}".strip() if base else context

    # -- transcription --------------------------------------------------
    def transcribe(
        self,
        audio_path: Path,
        *,
        offset_seconds: float = 0.0,
        language: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> TranscriptResult:
        audio_path = Path(audio_path)
        self._report(progress, 0.05)
        samples = decode_audio(audio_path)
        self._check_cancel(cancel)
        self._report(progress, 0.25)
        return self.transcribe_samples(
            samples,
            offset_seconds=offset_seconds,
            language=language,
            progress=(lambda value: self._report(progress, 0.25 + 0.7 * value))
            if progress
            else None,
            cancel=cancel,
        )

    def transcribe_samples(
        self,
        samples: Any,
        *,
        offset_seconds: float = 0.0,
        language: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
        prompt_context: str | None = None,
    ) -> TranscriptResult:
        """Transcribe an in-memory 16 kHz mono array (used by live capture).

        ``prompt_context`` is the tail of the previous window's transcript. Windows are
        decoded independently, so without it Whisper starts every sentence with no idea
        where the last one ended: a sentence split across two windows came back as
        ``…evidence in text`` / ``Photos and notes…``, which reads as broken punctuation.
        """
        model = self._load_model()
        self._check_cancel(cancel)
        started = time.perf_counter()
        try:
            segment_iter, info = model.transcribe(
                samples,
                language=language,
                initial_prompt=self._compose_prompt(prompt_context),
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
                word_timestamps=False,
            )
        except Exception as exc:
            raise TranscriptionError(
                f"faster-whisper failed: {exc}",
                user_message="The local engine could not transcribe this audio.",
            ) from exc

        duration = float(getattr(info, "duration", 0.0) or 0.0)
        detected_language = getattr(info, "language", language)
        segments: list[Segment] = []
        for item in segment_iter:
            self._check_cancel(cancel)
            text = str(getattr(item, "text", "") or "").strip()
            start = float(getattr(item, "start", 0.0)) + offset_seconds
            end = float(getattr(item, "end", start)) + offset_seconds
            no_speech = float(getattr(item, "no_speech_prob", 0.0) or 0.0)
            logprob = float(getattr(item, "avg_logprob", 0.0) or 0.0)
            if text:
                segments.append(
                    Segment(
                        start=max(0.0, start),
                        end=max(start, end),
                        text=text,
                        uncertain=(no_speech > 0.6 and logprob < -1.0),
                    )
                )
            if duration > 0:
                self._report(progress, min(1.0, max(0.0, (end - offset_seconds) / duration)))
        elapsed = time.perf_counter() - started
        audio_seconds = len(samples) / 16000.0 if hasattr(samples, "__len__") else duration
        if audio_seconds and elapsed > 0:
            logger.info(
                "faster-whisper %s: %.1f s audio in %.1f s (%.2fx realtime)",
                self.model_size,
                audio_seconds,
                elapsed,
                audio_seconds / elapsed,
            )
        self._report(progress, 1.0)
        return TranscriptResult.from_segments(
            segments,
            provider=self.name,
            model=self.model_size,
            language=detected_language,
            audio_duration=duration or None,
        )
