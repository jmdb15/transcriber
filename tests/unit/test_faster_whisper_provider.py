"""The local adapter's normalization, offsets and confidence flags (fake model)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ai_transcriber.transcription.providers.faster_whisper import (
    PROMPT_CONTEXT_CHARACTERS,
    PUNCTUATION_PROMPT,
    FasterWhisperProvider,
)


class FakeModel:
    def __init__(self, segments: list[SimpleNamespace]) -> None:
        self._segments = segments
        self.calls: list[object] = []

    def transcribe(self, samples, **kwargs):
        self.calls.append((samples, kwargs))
        info = SimpleNamespace(language="en", duration=3.0)
        return iter(self._segments), info


def _segment(text: str, start: float, end: float, **kwargs) -> SimpleNamespace:
    defaults = {
        "text": text,
        "start": start,
        "end": end,
        "no_speech_prob": 0.0,
        "avg_logprob": -0.2,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _provider(model: FakeModel, models_dir: Path) -> FasterWhisperProvider:
    return FasterWhisperProvider(
        model_size="tiny",
        device="cpu",
        compute_type="int8",
        models_dir=models_dir,
        model_factory=lambda *args, **kwargs: model,
    )


def test_segments_are_normalized_and_shifted(tone_factory, tmp_path: Path) -> None:
    audio = tone_factory(3.0)
    model = FakeModel([_segment("  hello  ", 0.5, 1.5), _segment("world", 1.5, 2.5)])
    result = _provider(model, tmp_path).transcribe(audio, offset_seconds=20.0)

    assert result.text == "hello world"
    assert result.provider == "faster-whisper"
    assert result.model == "tiny"
    assert result.language == "en"
    assert [round(segment.start, 2) for segment in result.segments] == [20.5, 21.5]
    assert result.audio_duration == pytest.approx(3.0)


def test_low_confidence_segments_are_flagged(tone_factory, tmp_path: Path) -> None:
    audio = tone_factory(2.0)
    model = FakeModel([_segment("mumble", 0.0, 1.0, no_speech_prob=0.9, avg_logprob=-1.5)])
    result = _provider(model, tmp_path).transcribe(audio)
    assert result.uncertain_segments


def test_empty_segments_are_dropped(tone_factory, tmp_path: Path) -> None:
    audio = tone_factory(2.0)
    model = FakeModel([_segment("   ", 0.0, 1.0), _segment("real", 1.0, 2.0)])
    result = _provider(model, tmp_path).transcribe(audio)
    assert result.text == "real"


def test_model_is_loaded_once(tone_factory, tmp_path: Path) -> None:
    audio = tone_factory(1.0)
    created = {"n": 0}

    def factory(*args, **kwargs):
        created["n"] += 1
        return FakeModel([_segment("x", 0.0, 1.0)])

    provider = FasterWhisperProvider(model_factory=factory, models_dir=tmp_path)
    provider.transcribe(audio)
    provider.transcribe(audio)
    assert created["n"] == 1


def test_transcription_is_primed_with_punctuated_prose(tone_factory, tmp_path: Path) -> None:
    """Whisper copies the prompt's style; unprimed live windows come back as run-on text."""
    audio = tone_factory(1.0)
    model = FakeModel([_segment("hello.", 0.0, 1.0)])
    _provider(model, tmp_path).transcribe(audio)

    _, kwargs = model.calls[0]
    assert kwargs["initial_prompt"] == PUNCTUATION_PROMPT
    assert "," in PUNCTUATION_PROMPT and "?" in PUNCTUATION_PROMPT


def test_previous_window_text_is_added_to_the_prompt(tone_factory, tmp_path: Path) -> None:
    """Live windows decode independently; the previous tail keeps sentences joined."""
    audio = tone_factory(1.0)
    model = FakeModel([_segment("hello.", 0.0, 1.0)])
    provider = _provider(model, tmp_path)
    provider.transcribe_samples(audio, prompt_context="we were talking about the plan,")

    _, kwargs = model.calls[0]
    prompt = kwargs["initial_prompt"]
    assert prompt.startswith(PUNCTUATION_PROMPT)
    assert prompt.endswith("we were talking about the plan,")


def test_prompt_context_is_capped_to_the_token_budget(tone_factory, tmp_path: Path) -> None:
    audio = tone_factory(1.0)
    model = FakeModel([_segment("hello.", 0.0, 1.0)])
    provider = _provider(model, tmp_path)
    provider.transcribe_samples(audio, prompt_context="sentence " * 80)

    _, kwargs = model.calls[0]
    prompt = kwargs["initial_prompt"]
    assert len(prompt) <= len(PUNCTUATION_PROMPT) + PROMPT_CONTEXT_CHARACTERS + 1
    assert prompt.startswith(PUNCTUATION_PROMPT)  # the style primer always survives


def test_is_available_reports_download_on_first_use(tmp_path: Path) -> None:
    provider = _provider(FakeModel([]), tmp_path)
    ready, detail = provider.is_available()
    assert ready is True
    assert "tiny" in detail


def test_auto_device_resolves_to_cpu() -> None:
    provider = FasterWhisperProvider(device="auto", compute_type="auto")
    assert provider._resolve_device() == ("cpu", "int8")

    cuda = FasterWhisperProvider(device="cuda", compute_type="auto")
    assert cuda._resolve_device() == ("cuda", "float16")
