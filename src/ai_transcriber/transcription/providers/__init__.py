"""Concrete transcription engines.

Nothing outside this package imports ``faster_whisper`` or ``httpx``.
"""

from .faster_whisper import FasterWhisperProvider
from .freellmapi import FreeLLMAPIProvider

__all__ = ["FasterWhisperProvider", "FreeLLMAPIProvider"]
