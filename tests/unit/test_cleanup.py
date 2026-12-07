"""LLM cleanup: skip paths, batching, and the insertion check."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from ai_transcriber.ai.cleanup import (
    CleanupManager,
    find_insertions,
    find_new_numbers,
    split_batches,
)
from ai_transcriber.core.config import CleanupMode, Settings


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    base: dict[str, object] = {
        "_env_file": None,
        "data_dir": tmp_path,
        "llm_base_url": "http://llm.local/v1",
        "llm_model": "cleaner-1",
        "llm_api_key": "sk-test",
    }
    base.update(overrides)
    return Settings(**base)


def _handler(transform):
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompt = payload["messages"][1]["content"]
        raw = prompt.split("Transcript:\n", 1)[1]
        return httpx.Response(200, json={"choices": [{"message": {"content": transform(raw)}}]})

    return handler


def test_raw_mode_makes_no_request(tmp_path: Path) -> None:
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, json={})

    manager = CleanupManager(_settings(tmp_path), transport=httpx.MockTransport(handler))
    outcome = manager.clean("um hello there", mode=CleanupMode.RAW)
    assert outcome.skipped is True
    assert outcome.text == "um hello there"
    assert called["n"] == 0


def test_missing_llm_keeps_raw_text(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    outcome = CleanupManager(settings).clean("raw words")
    assert outcome.text == "raw words"
    assert outcome.changed is False
    assert outcome.warnings


def test_verbatim_cleanup_returns_output(tmp_path: Path) -> None:
    manager = CleanupManager(
        _settings(tmp_path),
        transport=httpx.MockTransport(_handler(lambda raw: raw.replace("um ", ""))),
    )
    outcome = manager.clean("um Hello there. um We start now.")
    assert outcome.text == "Hello there. We start now."
    assert outcome.changed is True
    assert outcome.flagged_tokens == []


def test_inserted_words_are_flagged(tmp_path: Path) -> None:
    manager = CleanupManager(
        _settings(tmp_path),
        transport=httpx.MockTransport(_handler(lambda raw: raw + " Chengdu office")),
    )
    outcome = manager.clean("we met in the office")
    assert "chengdu" in outcome.flagged_tokens
    assert outcome.needs_review is True
    assert any("added content" in warning for warning in outcome.warnings)


def test_invented_numbers_are_flagged(tmp_path: Path) -> None:
    manager = CleanupManager(
        _settings(tmp_path),
        transport=httpx.MockTransport(_handler(lambda raw: raw + " on 2024-03-15")),
    )
    outcome = manager.clean("the meeting moved")
    assert "2024" in outcome.flagged_numbers


def test_http_failure_keeps_the_raw_batch(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    manager = CleanupManager(_settings(tmp_path), transport=httpx.MockTransport(handler))
    outcome = manager.clean("keep me")
    assert outcome.text == "keep me"
    assert outcome.warnings


def test_split_batches_respects_sentences() -> None:
    text = " ".join(f"Sentence number {index} is here." for index in range(400))
    batches = split_batches(text, max_characters=500)
    assert len(batches) > 3
    assert all(len(batch) <= 520 for batch in batches)
    assert "".join(batches).replace(" ", "") == text.replace(" ", "")


def test_find_insertions_ignores_reordering() -> None:
    raw = "the cat sat on the mat"
    assert find_insertions(raw, "On the mat, the cat sat.") == []


def test_find_new_numbers() -> None:
    assert find_new_numbers("total 45 units", "total 45 units") == []
    assert find_new_numbers("total 45 units", "total 46 units") == ["46"]


@pytest.mark.parametrize("mode", [CleanupMode.CLEAN_VERBATIM, CleanupMode.EDITED])
def test_modes_hit_the_endpoint(tmp_path: Path, mode: CleanupMode) -> None:
    manager = CleanupManager(
        _settings(tmp_path), transport=httpx.MockTransport(_handler(lambda raw: raw))
    )
    outcome = manager.clean("fine text", mode=mode)
    assert outcome.mode is mode
    assert outcome.text == "fine text"
