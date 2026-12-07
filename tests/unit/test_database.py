"""SQLite history: round-trip, listing, updates, deletion."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_transcriber.storage.database import HistoryDatabase
from ai_transcriber.transcription.schemas import Segment


@pytest.fixture
def database(tmp_path: Path):
    db = HistoryDatabase(tmp_path / "history.db")
    yield db
    db.close()


def _save(db: HistoryDatabase, title: str = "Meeting") -> int:
    return db.save(
        title=title,
        raw_text="hello world",
        provider="faster-whisper",
        model="small",
        language="en",
        duration=12.5,
        audio_path=Path("meeting.wav"),
        source="file",
        segments=[Segment(start=0.0, end=6.0, text="hello", uncertain=True)],
    )


def test_save_and_read_back(database: HistoryDatabase) -> None:
    transcript_id = _save(database)
    stored = database.get(transcript_id)
    assert stored is not None
    assert stored.title == "Meeting"
    assert stored.raw_text == "hello world"
    assert stored.provider == "faster-whisper"
    assert stored.uncertain is True
    assert len(stored.segments) == 1
    assert stored.segments[0].text == "hello"


def test_display_text_prefers_cleaned(database: HistoryDatabase) -> None:
    transcript_id = _save(database)
    database.update_cleaned(transcript_id, "Hello, world.", cleanup_mode="clean_verbatim")
    stored = database.get(transcript_id)
    assert stored is not None
    assert stored.raw_text == "hello world"
    assert stored.display_text == "Hello, world."
    assert stored.cleanup_mode == "clean_verbatim"


def test_list_is_newest_first_and_searchable(database: HistoryDatabase) -> None:
    _save(database, "First")
    _save(database, "Second")
    entries = database.list()
    assert len(entries) == 2
    assert entries[0].title == "Second"
    assert [entry.title for entry in database.list(search="Fir")] == ["First"]


def test_count_and_delete(database: HistoryDatabase) -> None:
    transcript_id = _save(database)
    assert database.count() == 1
    database.delete(transcript_id)
    assert database.count() == 0
    assert database.get(transcript_id) is None


def test_as_result_rebuilds_segments(database: HistoryDatabase) -> None:
    transcript_id = _save(database)
    stored = database.get(transcript_id)
    result = stored.as_result()
    assert result.provider == "faster-whisper"
    assert result.segments[0].end == 6.0
    assert result.audio_duration == 12.5


def test_missing_transcript_returns_none(database: HistoryDatabase) -> None:
    assert database.get(999) is None


def test_jobs_are_logged(database: HistoryDatabase) -> None:
    database.log_job(kind="transcribe", state="ok")
    with database._lock:
        rows = database._connection.execute("SELECT kind, state FROM jobs").fetchall()
    assert rows[0]["kind"] == "transcribe"
