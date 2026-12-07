"""Application services shared by the UI and the command line.

One object wires the pieces together so neither entry point has to know how a
transcript gets from a provider into SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .ai.cleanup import CleanupManager
from .core.config import Settings
from .core.logging import get_logger
from .storage.database import HistoryDatabase
from .transcription.manager import TranscriptionManager
from .transcription.schemas import TranscriptResult

logger = get_logger("services")


@dataclass
class ApplicationServices:
    """Everything a running application instance owns."""

    settings: Settings
    manager: TranscriptionManager
    history: HistoryDatabase
    cleanup: CleanupManager

    @classmethod
    def build(cls, settings: Settings) -> ApplicationServices:
        settings.ensure_dirs()
        return cls(
            settings=settings,
            manager=TranscriptionManager(settings),
            history=HistoryDatabase(settings.history_db_path),
            cleanup=CleanupManager(settings),
        )

    def save_result(
        self,
        result: TranscriptResult,
        *,
        title: str | None = None,
        source: str = "file",
        audio_path: Path | None = None,
        cleaned_text: str | None = None,
        cleanup_mode: str | None = None,
    ) -> int:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        resolved_title = title or (audio_path.stem if audio_path else f"Transcript {stamp}")
        transcript_id = self.history.save(
            title=resolved_title,
            raw_text=result.text,
            provider=result.provider,
            model=result.model,
            language=result.language,
            duration=result.audio_duration,
            audio_path=audio_path,
            source=source,
            segments=result.segments,
            cleaned_text=cleaned_text,
            cleanup_mode=cleanup_mode,
        )
        logger.info("Saved transcript %s (%s)", transcript_id, resolved_title)
        return transcript_id

    def close(self) -> None:
        self.history.close()
        self.cleanup.close()
        cloud = getattr(self.manager, "_cloud", None)
        if cloud is not None and hasattr(cloud, "close"):
            cloud.close()
