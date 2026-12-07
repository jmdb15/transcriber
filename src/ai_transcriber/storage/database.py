"""Transcript history in SQLite.

One row per transcript holds the raw text (never rewritten by cleanup), the cleaned
text, and enough provenance to answer "which engine produced this?". Segments are kept
in their own table so SRT export still works after a restart.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ..core.exceptions import StorageError
from ..core.logging import get_logger
from ..transcription.schemas import Segment, TranscriptResult

logger = get_logger("storage.database")

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT    NOT NULL,
    audio_path    TEXT,
    source        TEXT    NOT NULL DEFAULT 'file',
    provider      TEXT    NOT NULL,
    model         TEXT,
    language      TEXT,
    duration      REAL,
    raw_text      TEXT    NOT NULL,
    cleaned_text  TEXT,
    cleanup_mode  TEXT,
    uncertain     INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT    NOT NULL,
    updated_at    TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    transcript_id INTEGER NOT NULL REFERENCES transcripts(id) ON DELETE CASCADE,
    idx           INTEGER NOT NULL,
    start         REAL    NOT NULL,
    end           REAL    NOT NULL,
    text          TEXT    NOT NULL,
    speaker       TEXT,
    uncertain     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (transcript_id, idx)
);
CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    transcript_id INTEGER REFERENCES transcripts(id) ON DELETE SET NULL,
    kind          TEXT    NOT NULL,
    state         TEXT    NOT NULL,
    error         TEXT,
    started_at    TEXT    NOT NULL,
    finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_transcripts_created ON transcripts(created_at DESC);
"""


@dataclass
class StoredTranscript:
    """A transcript as it lives in the database."""

    id: int
    title: str
    raw_text: str
    provider: str
    created_at: str
    audio_path: str | None = None
    source: str = "file"
    model: str | None = None
    language: str | None = None
    duration: float | None = None
    cleaned_text: str | None = None
    cleanup_mode: str | None = None
    uncertain: bool = False
    segments: list[Segment] = field(default_factory=list)

    @property
    def display_text(self) -> str:
        return self.cleaned_text or self.raw_text

    def as_result(self) -> TranscriptResult:
        return (
            TranscriptResult.from_segments(
                self.segments,
                provider=self.provider,
                model=self.model,
                language=self.language,
                audio_duration=self.duration,
            )
            if self.segments
            else TranscriptResult(
                text=self.raw_text,
                provider=self.provider,
                model=self.model,
                language=self.language,
                audio_duration=self.duration,
            )
        )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class HistoryDatabase:
    """Thread-safe wrapper around ``history.db``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        try:
            self._connection = sqlite3.connect(str(self.path), check_same_thread=False)
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(SCHEMA)
            self._connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self._connection.commit()
        except sqlite3.Error as exc:
            raise StorageError(
                f"could not open {self.path}: {exc}",
                user_message="The transcript history could not be opened.",
            ) from exc
        logger.debug("History database ready at %s", self.path)

    # -- writes ---------------------------------------------------------
    def save(
        self,
        *,
        title: str,
        raw_text: str,
        provider: str,
        model: str | None = None,
        language: str | None = None,
        duration: float | None = None,
        audio_path: Path | str | None = None,
        source: str = "file",
        segments: list[Segment] | None = None,
        cleaned_text: str | None = None,
        cleanup_mode: str | None = None,
    ) -> int:
        segments = segments or []
        uncertain = 1 if any(segment.uncertain for segment in segments) else 0
        now = _now()
        with self._lock:
            try:
                cursor = self._connection.execute(
                    """
                    INSERT INTO transcripts
                        (title, audio_path, source, provider, model, language, duration,
                         raw_text, cleaned_text, cleanup_mode, uncertain, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        title,
                        str(audio_path) if audio_path else None,
                        source,
                        provider,
                        model,
                        language,
                        duration,
                        raw_text,
                        cleaned_text,
                        cleanup_mode,
                        uncertain,
                        now,
                        now,
                    ),
                )
                transcript_id = int(cursor.lastrowid or 0)
                self._connection.executemany(
                    "INSERT INTO segments "
                    "(transcript_id, idx, start, end, text, speaker, uncertain)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            transcript_id,
                            index,
                            segment.start,
                            segment.end,
                            segment.text,
                            segment.speaker,
                            1 if segment.uncertain else 0,
                        )
                        for index, segment in enumerate(segments)
                    ],
                )
                self._connection.commit()
            except sqlite3.Error as exc:
                self._connection.rollback()
                raise StorageError(
                    f"could not save transcript: {exc}",
                    user_message="The transcript could not be saved to history.",
                ) from exc
        return transcript_id

    def update_cleaned(self, transcript_id: int, cleaned_text: str, *, cleanup_mode: str) -> None:
        with self._lock:
            try:
                self._connection.execute(
                    "UPDATE transcripts SET cleaned_text = ?, cleanup_mode = ?, updated_at = ?"
                    " WHERE id = ?",
                    (cleaned_text, cleanup_mode, _now(), transcript_id),
                )
                self._connection.commit()
            except sqlite3.Error as exc:
                raise StorageError(f"could not update transcript: {exc}") from exc

    def delete(self, transcript_id: int) -> None:
        with self._lock:
            self._connection.execute("DELETE FROM transcripts WHERE id = ?", (transcript_id,))
            self._connection.commit()

    # -- reads ----------------------------------------------------------
    def list(self, *, limit: int = 200, search: str | None = None) -> list[StoredTranscript]:
        query = (
            "SELECT id, title, audio_path, source, provider, model, language, duration,"
            " raw_text, cleaned_text, cleanup_mode, uncertain, created_at"
            " FROM transcripts"
        )
        parameters: list[object] = []
        if search:
            query += " WHERE title LIKE ? OR raw_text LIKE ? OR cleaned_text LIKE ?"
            needle = f"%{search}%"
            parameters.extend([needle, needle, needle])
        query += " ORDER BY created_at DESC, id DESC LIMIT ?"
        parameters.append(limit)
        with self._lock:
            rows = self._connection.execute(query, parameters).fetchall()
        return [self._row_to_transcript(row) for row in rows]

    def get(self, transcript_id: int) -> StoredTranscript | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT id, title, audio_path, source, provider, model, language, duration,"
                " raw_text, cleaned_text, cleanup_mode, uncertain, created_at"
                " FROM transcripts WHERE id = ?",
                (transcript_id,),
            ).fetchone()
            if row is None:
                return None
            segment_rows = self._connection.execute(
                "SELECT start, end, text, speaker, uncertain FROM segments"
                " WHERE transcript_id = ? ORDER BY idx",
                (transcript_id,),
            ).fetchall()
        transcript = self._row_to_transcript(row)
        transcript.segments = [
            Segment(
                start=float(segment["start"]),
                end=float(segment["end"]),
                text=str(segment["text"]),
                speaker=segment["speaker"],
                uncertain=bool(segment["uncertain"]),
            )
            for segment in segment_rows
        ]
        return transcript

    def count(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT COUNT(*) AS total FROM transcripts").fetchone()
        return int(row["total"]) if row else 0

    def log_job(
        self,
        *,
        kind: str,
        state: str,
        error: str | None = None,
        transcript_id: int | None = None,
    ) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT INTO jobs (transcript_id, kind, state, error, started_at, finished_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (transcript_id, kind, state, error, _now(), _now()),
            )
            self._connection.commit()

    @staticmethod
    def _row_to_transcript(row: sqlite3.Row) -> StoredTranscript:
        return StoredTranscript(
            id=int(row["id"]),
            title=str(row["title"]),
            raw_text=str(row["raw_text"]),
            provider=str(row["provider"]),
            created_at=str(row["created_at"]),
            audio_path=row["audio_path"],
            source=str(row["source"]),
            model=row["model"],
            language=row["language"],
            duration=row["duration"],
            cleaned_text=row["cleaned_text"],
            cleanup_mode=row["cleanup_mode"],
            uncertain=bool(row["uncertain"]),
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> HistoryDatabase:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
