"""Sending finalized text into whichever application has focus (Notepad, a browser…)."""

from .typewriter import (
    KeyStroke,
    TextSink,
    Typewriter,
    WindowsPasteTypingSink,
    WindowsUnicodeTypingSink,
    build_key_strokes,
    typing_sink,
    typing_supported,
)

__all__ = [
    "KeyStroke",
    "TextSink",
    "Typewriter",
    "WindowsPasteTypingSink",
    "WindowsUnicodeTypingSink",
    "build_key_strokes",
    "typing_sink",
    "typing_supported",
]
