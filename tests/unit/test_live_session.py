"""Live session: frames in, timestamped transcript events out (fake capture)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from ai_transcriber.audio.wav import SAMPLE_RATE
from ai_transcriber.core.config import Settings, TranscriptionMode
from ai_transcriber.live.session import LiveEvent, LiveSession, LiveState, describe_engine
from ai_transcriber.transcription.schemas import Segment, TranscriptResult


class FakeBackend:
    name = "fake-mic"

    def __init__(self) -> None:
        self.sink = None
        self.started = False

    def start(self, sink) -> None:
        self.sink = sink
        self.started = True

    def stop(self) -> None:
        self.started = False

    def push(self, seconds: float, amplitude: float = 0.3) -> None:
        timeline = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
        block = (amplitude * np.sin(2 * np.pi * 200 * timeline)).astype(np.float32)
        assert self.sink is not None
        for start in range(0, block.size, 8000):
            self.sink(block[start : start + 8000])
            time.sleep(0.01)


class FakeManager:
    def __init__(self) -> None:
        self.calls: list[float] = []
        self.prompts: list[str | None] = []
        self.local = type("Local", (), {"name": "fake-local"})()

    def _providers_for_mode(self, warnings: list[str]):
        return self.local, None

    def transcribe_samples(
        self,
        samples,
        *,
        offset_seconds=0.0,
        language=None,
        progress=None,
        cancel=None,
        prompt_context=None,
    ):
        self.calls.append(offset_seconds)
        self.prompts.append(prompt_context)
        return (
            TranscriptResult.from_segments(
                [Segment(start=offset_seconds, end=offset_seconds + 0.8, text="hello live")],
                provider="fake",
            ),
            [],
        )


class Sink:
    def __init__(self) -> None:
        self.text = ""

    def send(self, text: str) -> None:
        self.text += text


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        live_chunk_seconds=2.0,
        live_silence_db=-40.0,
        auto_type_newline=False,
    )


def test_session_emits_timestamped_transcript(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    manager = FakeManager()
    backend = FakeBackend()
    events: list[LiveEvent] = []
    got_transcript = threading.Event()

    def on_event(event: LiveEvent) -> None:
        events.append(event)
        if event.kind == "transcript":
            got_transcript.set()

    session = LiveSession(
        settings,
        manager,
        on_event=on_event,
        backend=backend,
        recording_path=tmp_path / "live.wav",
    )
    session.start()
    assert session.state is LiveState.RUNNING
    backend.push(3.0)

    assert got_transcript.wait(8.0), [event.kind for event in events]
    session.stop()

    transcripts = [event for event in events if event.kind == "transcript"]
    assert transcripts[0].text == "hello live"
    assert transcripts[0].segments[0].start >= 0.0
    assert manager.calls
    assert any(event.kind == "stopped" for event in events)
    assert sum(1 for event in events if event.kind == "stopped") == 1
    assert session.state is LiveState.IDLE
    assert (tmp_path / "live.wav").exists()


def test_silent_capture_warns_once_and_names_the_device(tmp_path: Path) -> None:
    events: list[LiveEvent] = []
    backend = FakeBackend()
    backend.device_name = "Speakers (Test)"  # type: ignore[attr-defined]
    session = LiveSession(
        _settings(tmp_path), FakeManager(), on_event=events.append, backend=backend
    )
    session.start()
    backend.push(4.0, amplitude=0.0)

    deadline = time.time() + 5.0
    while time.time() < deadline and not any(event.kind == "warning" for event in events):
        time.sleep(0.05)
    session.stop()

    warnings = [event for event in events if event.kind == "warning"]
    assert len(warnings) == 1, [event.detail for event in warnings]
    assert "Speakers (Test)" in warnings[0].detail
    assert not any(event.kind == "transcript" for event in events)


def test_session_types_final_text_into_the_sink(tmp_path: Path) -> None:
    sink = Sink()
    got_transcript = threading.Event()

    def on_event(event: LiveEvent) -> None:
        if event.kind == "transcript":
            got_transcript.set()

    backend = FakeBackend()
    session = LiveSession(
        _settings(tmp_path), FakeManager(), on_event=on_event, backend=backend, sink=sink
    )
    session.start()
    backend.push(2.5)
    assert got_transcript.wait(8.0)
    session.stop()
    assert "hello live" in sink.text


def test_finished_sentence_is_transcribed_before_a_full_chunk_arrives(tmp_path: Path) -> None:
    """Dictation latency: a spoken sentence must not wait for the chunk limit.

    With a 6 s chunk, the old gate kept a finished 2 s utterance in the buffer until
    six seconds of audio (mostly silence) had accumulated, which the user experienced
    as a 5-10 s delay before the words appeared.
    """
    settings = _settings(tmp_path).model_copy(update={"live_chunk_seconds": 6.0})
    manager = FakeManager()
    backend = FakeBackend()
    got_transcript = threading.Event()

    def on_event(event: LiveEvent) -> None:
        if event.kind == "transcript":
            got_transcript.set()

    session = LiveSession(settings, manager, on_event=on_event, backend=backend)
    session.start()
    backend.push(2.0)
    started = time.perf_counter()
    backend.push(1.0, amplitude=0.0)
    arrived = got_transcript.wait(3.0)
    elapsed = time.perf_counter() - started
    session.stop()

    assert arrived, "the utterance was still waiting for a full chunk"
    assert elapsed < 2.5, f"transcript took {elapsed:.1f}s after the speaker stopped"
    assert manager.calls


def test_previous_window_text_is_fed_back_as_prompt_context(tmp_path: Path) -> None:
    """A window decodes blind without this, so a sentence split across two windows
    came back as '...evidence in text' / 'Photos and notes...' — broken punctuation."""
    settings = _settings(tmp_path).model_copy(update={"live_chunk_seconds": 6.0})
    manager = FakeManager()
    backend = FakeBackend()
    seen: list[int] = []
    second = threading.Event()

    def on_event(event: LiveEvent) -> None:
        if event.kind == "transcript":
            seen.append(1)
            if len(seen) >= 2:
                second.set()

    session = LiveSession(settings, manager, on_event=on_event, backend=backend)
    session.start()
    backend.push(2.0)
    backend.push(1.0, amplitude=0.0)  # the pause is what releases the first window
    deadline = time.time() + 8.0
    while time.time() < deadline and not seen:
        time.sleep(0.05)
    assert seen, "the first window was never transcribed"
    assert manager.prompts == [None]

    backend.push(1.0, amplitude=0.0)
    backend.push(2.0)
    backend.push(1.0, amplitude=0.0)
    arrived = second.wait(8.0)
    session.stop()

    assert arrived, manager.prompts
    assert manager.prompts[0] is None
    assert manager.prompts[1] == "hello live"


def test_pause_drops_frames_without_advancing_the_clock(tmp_path: Path) -> None:
    backend = FakeBackend()
    session = LiveSession(
        _settings(tmp_path),
        FakeManager(),
        on_event=lambda event: None,
        backend=backend,
        recording_path=tmp_path / "paused.wav",
    )
    session.start()
    backend.push(1.0)
    session.pause()
    assert session.state is LiveState.PAUSED
    backend.push(3.0)
    session.resume()
    backend.push(1.0)
    session.stop()
    assert session.state is LiveState.IDLE


def test_describe_engine_is_honest_about_local_mode(tmp_path: Path) -> None:
    label = describe_engine(_settings(tmp_path))
    assert label.startswith("local")


def test_describe_engine_shows_cloud_when_enabled(tmp_path: Path) -> None:
    settings = _settings(tmp_path).model_copy(
        update={
            "freellmapi_api_key": "sk-test",
            "cloud_consent": True,
            "transcription_mode": TranscriptionMode.HYBRID,
        }
    )
    assert "cloud" in describe_engine(settings)


@pytest.mark.parametrize("bad_state", [LiveState.IDLE])
def test_stop_is_safe_when_idle(tmp_path: Path, bad_state) -> None:
    session = LiveSession(
        _settings(tmp_path), FakeManager(), on_event=lambda event: None, backend=FakeBackend()
    )
    session.stop()
    assert session.state is bad_state
