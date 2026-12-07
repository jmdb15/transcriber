"""The provider contract every engine implements.

The interfaces here exist to keep three promises the manager depends on:

* ``max_upload_bytes`` is a real number, so chunking can stay under a provider's cap
  before a request is sent rather than after it is rejected.
* ``offset_seconds`` is applied by the adapter, so merged results carry timestamps
  from the start of the source recording without the manager rewriting them.
* ``cancel`` and ``progress`` are optional and never required, so a provider that
  cannot report progress still works.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from .schemas import TranscriptResult

ProgressCallback = Callable[[float], None]


class BaseTranscriptionProvider(ABC):
    """A speech-to-text engine."""

    name: str = "provider"
    model: str | None = None
    #: Largest request body the provider accepts. Local engines use a high value.
    max_upload_bytes: int = 25 * 1024 * 1024
    supports_timestamps: bool = True
    #: True when audio leaves this computer.
    is_cloud: bool = False

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        *,
        offset_seconds: float = 0.0,
        language: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> TranscriptResult:
        """Transcribe one audio file and return normalized, offset segments."""

    def is_available(self) -> tuple[bool, str]:
        """Whether the provider can run right now, with a reason when it cannot."""
        return True, "ready"

    @staticmethod
    def _differs(audio_path: Path, limit: int) -> bool:
        return audio_path.stat().st_size > limit

    @staticmethod
    def _report(progress: ProgressCallback | None, value: float) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, value)))

    @staticmethod
    def _check_cancel(cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.is_set():
            from ..core.exceptions import TranscriptionError

            raise TranscriptionError(
                "transcription cancelled", user_message="Transcription was cancelled."
            )
