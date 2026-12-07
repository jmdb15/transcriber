"""Provider selection, retries and fallback in the transcription manager."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_transcriber.audio.wav import WavWriter
from ai_transcriber.core.config import Settings, TranscriptionMode
from ai_transcriber.core.exceptions import (
    AuthenticationError,
    ProviderUnavailableError,
)
from ai_transcriber.transcription.base import BaseTranscriptionProvider
from ai_transcriber.transcription.manager import TranscriptionManager
from ai_transcriber.transcription.schemas import Segment, TranscriptResult


class FakeProvider(BaseTranscriptionProvider):
    max_upload_bytes = 5_000_000
    supports_timestamps = True

    def __init__(
        self,
        name: str = "fake",
        *,
        text: str = "hello world",
        error: BaseException | None = None,
        fail_times: int = 0,
    ) -> None:
        self.name = name
        self.model = f"{name}-model"
        self._text = text
        self._error = error
        self._fail_times = fail_times
        self.calls = 0

    def transcribe(
        self, audio_path, *, offset_seconds=0.0, language=None, progress=None, cancel=None
    ) -> TranscriptResult:
        self.calls += 1
        if self.calls <= self._fail_times and self._error is not None:
            raise self._error
        if progress is not None:
            progress(1.0)
        return TranscriptResult.from_segments(
            [Segment(start=0.0, end=1.0, text=self._text)],
            provider=self.name,
            model=self.model,
        )


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "max_retries": 0,
        "chunk_target_seconds": 45.0,
    }
    base.update(overrides)
    return Settings(**base)


def test_local_mode_uses_local_provider(tmp_path: Path, tone_factory) -> None:
    audio = tone_factory(3.0)
    local = FakeProvider("local")
    manager = TranscriptionManager(
        _settings(tmp_path, transcription_mode=TranscriptionMode.LOCAL),
        local=local,
        sleep=lambda _: None,
    )
    job = manager.transcribe_file(audio)
    assert job.result.text == "hello world"
    assert job.provider == "local"
    assert job.fallback_from is None
    assert local.calls == 1


def test_retryable_error_is_retried(tmp_path: Path, tone_factory) -> None:
    audio = tone_factory(3.0)
    local = FakeProvider("local", error=ProviderUnavailableError("down"), fail_times=2)
    manager = TranscriptionManager(
        _settings(tmp_path), local=local, sleep=lambda _: None, max_retries=3
    )
    job = manager.transcribe_file(audio)
    assert local.calls == 3
    assert job.result.text == "hello world"


def test_retries_are_bounded(tmp_path: Path, tone_factory) -> None:
    audio = tone_factory(3.0)
    local = FakeProvider("local", error=ProviderUnavailableError("down"), fail_times=99)
    manager = TranscriptionManager(
        _settings(tmp_path, max_retries=2), local=local, sleep=lambda _: None
    )
    with pytest.raises(ProviderUnavailableError):
        manager.transcribe_file(audio)
    assert local.calls == 3


def test_hybrid_falls_back_to_local(tmp_path: Path, tone_factory) -> None:
    audio = tone_factory(3.0)
    cloud = FakeProvider("cloud", error=ProviderUnavailableError("router down"), fail_times=99)
    local = FakeProvider("local", text="local words")
    settings = _settings(
        tmp_path,
        transcription_mode=TranscriptionMode.HYBRID,
        cloud_consent=True,
        freellmapi_api_key="sk-test",
    )
    manager = TranscriptionManager(settings, local=local, cloud=cloud, sleep=lambda _: None)
    job = manager.transcribe_file(audio)
    assert job.fallback_from == "cloud"
    assert job.result.provider == "local"
    assert job.result.text == "local words"
    assert any("continuing with local" in warning for warning in job.warnings)


def test_authentication_error_is_not_a_fallback(tmp_path: Path, tone_factory) -> None:
    audio = tone_factory(3.0)
    cloud = FakeProvider("cloud", error=AuthenticationError("bad key"), fail_times=99)
    local = FakeProvider("local")
    settings = _settings(
        tmp_path,
        transcription_mode=TranscriptionMode.HYBRID,
        cloud_consent=True,
        freellmapi_api_key="sk-test",
    )
    manager = TranscriptionManager(settings, local=local, cloud=cloud, sleep=lambda _: None)
    with pytest.raises(AuthenticationError):
        manager.transcribe_file(audio)
    assert local.calls == 0


def test_cloud_without_consent_falls_back_with_a_warning(tmp_path: Path, tone_factory) -> None:
    audio = tone_factory(3.0)
    cloud = FakeProvider("cloud")
    local = FakeProvider("local")
    settings = _settings(
        tmp_path,
        transcription_mode=TranscriptionMode.CLOUD,
        cloud_consent=False,
        freellmapi_api_key="sk-test",
    )
    manager = TranscriptionManager(settings, local=local, cloud=cloud, sleep=lambda _: None)
    job = manager.transcribe_file(audio)
    assert job.provider == "local"
    assert cloud.calls == 0
    assert any("not enabled" in warning for warning in job.warnings)


def test_silent_chunks_are_skipped(tmp_path: Path) -> None:
    silent = tmp_path / "silent.wav"
    writer = WavWriter(silent)
    writer.write(np.zeros(16000 * 3, dtype=np.float32))
    writer.close()

    local = FakeProvider("local")
    manager = TranscriptionManager(_settings(tmp_path), local=local, sleep=lambda _: None)
    job = manager.transcribe_file(silent)
    assert local.calls == 0
    assert job.chunks[0].skipped is True
    assert job.result.text == ""


def test_transcribe_samples_applies_offset(tmp_path: Path) -> None:
    import numpy as np

    class OffsetProvider(FakeProvider):
        def transcribe_samples(
            self, samples, *, offset_seconds=0.0, language=None, progress=None, cancel=None
        ):
            return TranscriptResult.from_segments(
                [Segment(start=offset_seconds, end=offset_seconds + 1.0, text="live")],
                provider=self.name,
            )

    settings = _settings(tmp_path)
    manager = TranscriptionManager(settings, local=OffsetProvider("local"), sleep=lambda _: None)
    samples = np.zeros(16000, dtype=np.float32)
    result, warnings = manager.transcribe_samples(samples, offset_seconds=42.0)
    assert result.segments[0].start == pytest.approx(42.0)
    assert warnings == []
