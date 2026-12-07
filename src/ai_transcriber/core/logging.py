"""Application logging.

``configure_logging`` is called once from the entry point. It is idempotent: the
handlers it owns are tagged, removed and rebuilt on every call, so a reconfiguration
(e.g. after the user changes the log level) never duplicates console or file output.

Secrets never reach a log record: callers hold API keys as ``SecretStr`` and the
formatter prints only what it is given.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import Settings

LOGGER_NAME = "ai_transcriber"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_HANDLER_MARKER = "_ai_transcriber_handler"


def _owned_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if getattr(h, _HANDLER_MARKER, False)]


def configure_logging(settings: Settings, *, log_file: Path | None = None) -> logging.Logger:
    """Configure console and rotating-file logging, and return the app logger."""
    level = logging.getLevelName(settings.log_level)
    if not isinstance(level, int):  # defensive: settings validates this already
        level = logging.INFO

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    for handler in _owned_handlers(logger):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(formatter)
    console.setLevel(level)
    setattr(console, _HANDLER_MARKER, True)
    logger.addHandler(console)

    if settings.log_to_file:
        target = log_file or settings.log_file
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target,
            maxBytes=settings.log_max_bytes,
            backupCount=settings.log_backup_count,
            encoding="utf-8",
            delay=True,
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        setattr(file_handler, _HANDLER_MARKER, True)
        logger.addHandler(file_handler)
        logger.debug("Logging to %s", target)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a namespaced child logger (``ai_transcriber.<name>``)."""
    if name is None:
        return logging.getLogger(LOGGER_NAME)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")
