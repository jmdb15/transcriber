"""Small pure helpers used by the window.

They live apart from the widgets so they can be tested without a display.
"""

from __future__ import annotations

from datetime import UTC, datetime

_TERMINAL = ".!?…"


def format_clock(seconds: float) -> str:
    """``MM:SS`` (``HH:MM:SS`` past an hour) for timers and durations."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_size(megabytes: float) -> str:
    """File size in the compact form used by the queue table."""
    if megabytes >= 1024:
        return f"{megabytes / 1024:.1f} GB"
    return f"{megabytes:.1f} MB"


def count_words(text: str) -> int:
    return len(text.split())


def auto_punctuate(text: str) -> str:
    """Capitalise a segment start and make sure it ends with punctuation.

    Whisper usually punctuates already; this only fills the obvious gaps and never
    rewrites the words themselves.
    """
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    if cleaned[0].isalpha():
        cleaned = cleaned[0].upper() + cleaned[1:]
    if cleaned[-1] not in _TERMINAL + "\"')]":
        cleaned += "."
    return cleaned


def history_source_label(source: str, audio_path: str | None) -> str:
    """Map the stored source/recording name to the History filter labels."""
    raw = (source or "").lower()
    path = (audio_path or "").lower()
    if raw.startswith("live-system") or "live-system" in path:
        return "System audio"
    if raw.startswith("live-microphone") or "live-mic" in path:
        return "Microphone"
    if raw == "file":
        return "File"
    if raw == "edited":
        return "Edited"
    if raw == "live":
        return "Live"
    return source or "Unknown"


def local_timestamp(value: str) -> str:
    """A stored UTC ISO timestamp as the local ``Dec 07, 2026 · 13:21`` form."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value[:16].replace("T", " ")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone().strftime("%b %d, %Y · %H:%M")
