"""Validated models shared by providers, the transcript editor and the exporters.

Providers normalize their own response into these models before anything else in the
application sees it, so the rest of the code never touches a provider-shaped dict.

Timestamps are absolute seconds from the start of the *source recording*: a provider
transcribing chunk *n* is expected to have its segments shifted by the chunk offset
before the result is merged (Phase 4).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Segment(BaseModel):
    """One timed piece of speech."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    start: float = Field(ge=0.0, description="Start offset in seconds from the source audio.")
    end: float = Field(ge=0.0, description="End offset in seconds from the source audio.")
    text: str = ""
    speaker: str | None = None
    uncertain: bool = Field(
        default=False,
        description="Set when the speech is unclear and needs human review before delivery.",
    )

    @model_validator(mode="after")
    def _end_not_before_start(self) -> Segment:
        if self.end < self.start:
            raise ValueError(f"segment end ({self.end}) precedes start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class TranscriptResult(BaseModel):
    """A normalized transcription, with whatever timing the provider could supply."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str
    language: str | None = None
    segments: list[Segment] = Field(default_factory=list)
    provider: str
    model: str | None = None
    audio_duration: float | None = Field(default=None, ge=0.0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_segments(
        cls,
        segments: list[Segment],
        *,
        provider: str,
        model: str | None = None,
        language: str | None = None,
        audio_duration: float | None = None,
    ) -> TranscriptResult:
        """Build a result whose text is derived from the segments."""
        kept = list(segments)
        text = " ".join(segment.text for segment in kept if segment.text)
        return cls(
            text=text,
            language=language,
            segments=kept,
            provider=provider,
            model=model,
            audio_duration=audio_duration,
        )

    @property
    def has_timestamps(self) -> bool:
        return bool(self.segments)

    @property
    def srt_ready(self) -> bool:
        """SRT needs timed segments with text; plain-text results cannot produce it."""
        return any(segment.text and segment.duration >= 0 for segment in self.segments)

    @property
    def uncertain_segments(self) -> list[Segment]:
        return [segment for segment in self.segments if segment.uncertain]


class AudioInfo(BaseModel):
    """Facts about an audio file, used for validation and chunk planning."""

    model_config = ConfigDict(frozen=True)

    path: Path
    duration_seconds: float = Field(ge=0.0)
    sample_rate: int = Field(gt=0)
    channels: int = Field(gt=0)
    format: str
    size_bytes: int = Field(ge=0)

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    @property
    def is_empty(self) -> bool:
        return self.size_bytes == 0 or self.duration_seconds <= 0.0
