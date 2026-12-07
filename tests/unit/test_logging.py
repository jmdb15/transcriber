"""Logging: writes to the data folder, honours the level, never duplicates handlers."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from ai_transcriber.core.config import Settings
from ai_transcriber.core.logging import LOGGER_NAME, configure_logging, get_logger


@pytest.fixture(autouse=True)
def restore_logger() -> Iterator[None]:
    """Leave the ai_transcriber logger exactly as found."""
    logger = logging.getLogger(LOGGER_NAME)
    handlers = list(logger.handlers)
    level = logger.level
    propagate = logger.propagate
    yield
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = propagate


def _owned(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if getattr(h, "_ai_transcriber_handler", False)]


def test_log_file_is_written(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    configure_logging(settings)

    get_logger("test").info("transcript ready")
    for handler in _owned(logging.getLogger(LOGGER_NAME)):
        handler.flush()

    content = settings.log_file.read_text(encoding="utf-8")
    assert "transcript ready" in content
    assert f"{LOGGER_NAME}.test" in content


def test_reconfiguration_does_not_duplicate_handlers(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    configure_logging(settings)
    configure_logging(settings)
    configure_logging(settings)
    assert len(_owned(logging.getLogger(LOGGER_NAME))) == 2  # console + file


def test_level_filters_messages(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", log_level="WARNING")
    configure_logging(settings)

    logger = get_logger("test")
    logger.info("should not appear")
    logger.warning("should appear")
    for handler in _owned(logging.getLogger(LOGGER_NAME)):
        handler.flush()

    content = settings.log_file.read_text(encoding="utf-8")
    assert "should not appear" not in content
    assert "should appear" in content


def test_file_logging_can_be_disabled(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", log_to_file=False)
    configure_logging(settings)
    assert len(_owned(logging.getLogger(LOGGER_NAME))) == 1
    assert not settings.log_file.exists()


def test_explicit_log_file_wins(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    custom = tmp_path / "custom" / "run.log"
    configure_logging(settings, log_file=custom)

    get_logger("test").info("hello file")
    for handler in _owned(logging.getLogger(LOGGER_NAME)):
        handler.flush()

    assert "hello file" in custom.read_text(encoding="utf-8")
