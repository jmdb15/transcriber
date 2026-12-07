"""Shared test fixtures."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from ai_transcriber.audio.wav import SAMPLE_RATE, WavWriter
from ai_transcriber.core.config import Settings


@pytest.fixture(autouse=True)
def clean_ait_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's real environment out of the tests."""
    for key in list(os.environ):
        if key.startswith("AIT_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(os.getcwd())
    yield


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings isolated to a temporary data folder, ignoring any local .env file."""
    return Settings(_env_file=None, data_dir=tmp_path / "data")


def write_tone(
    path: Path,
    *,
    seconds: float = 3.0,
    amplitude: float = 0.25,
    frequency: float = 220.0,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Write a mono sine WAV that stands in for speech in pipeline tests."""
    timeline = np.arange(int(sample_rate * seconds)) / sample_rate
    samples = (amplitude * np.sin(2 * np.pi * frequency * timeline)).astype(np.float32)
    writer = WavWriter(path, sample_rate=sample_rate)
    try:
        writer.write(samples)
    finally:
        writer.close()
    return path


@pytest.fixture
def tone_factory(tmp_path: Path) -> Callable[..., Path]:
    counter = {"n": 0}

    def make(seconds: float = 3.0, **kwargs: object) -> Path:
        counter["n"] += 1
        return write_tone(tmp_path / f"tone-{counter['n']}.wav", seconds=seconds, **kwargs)

    return make
