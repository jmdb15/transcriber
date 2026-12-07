"""The cloud adapter's payload, error mapping and size guard (no real network)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from ai_transcriber.core.exceptions import (
    AuthenticationError,
    InvalidRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExceededError,
    RateLimitError,
    TransientProviderError,
)
from ai_transcriber.transcription.providers.freellmapi import FreeLLMAPIProvider


def _provider(handler, **kwargs) -> FreeLLMAPIProvider:
    return FreeLLMAPIProvider(
        base_url="http://router.local/v1",
        api_key="sk-test",
        model="whisper-large-v3-turbo",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_successful_verbose_json(tone_factory, monkeypatch) -> None:
    audio = tone_factory(1.0)
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.content[:400]
        return httpx.Response(
            200,
            json={
                "text": "hello there",
                "language": "en",
                "duration": 1.0,
                "segments": [
                    {"start": 0.0, "end": 0.6, "text": "hello"},
                    {"start": 0.6, "end": 1.0, "text": "there"},
                ],
            },
        )

    provider = _provider(handler)
    result = provider.transcribe(audio, offset_seconds=10.0)

    assert str(seen["url"]).endswith("/audio/transcriptions")
    assert seen["auth"] == "Bearer sk-test"
    assert b"whisper-large-v3-turbo" in seen["body"]
    assert result.text == "hello there"
    assert result.language == "en"
    assert [segment.start for segment in result.segments] == [10.0, 10.6]


def test_plain_text_response_has_no_segments(tone_factory) -> None:
    audio = tone_factory(1.0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "just text"})

    result = _provider(handler).transcribe(audio)
    assert result.text == "just text"
    assert result.segments == []
    assert result.srt_ready is False


def test_oversized_chunk_is_refused_before_sending(tmp_path: Path) -> None:
    audio = tmp_path / "big.wav"
    audio.write_bytes(b"\0" * 500)
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, json={"text": "x"})

    provider = _provider(handler, max_upload_bytes=100)
    with pytest.raises(InvalidRequestError):
        provider.transcribe(audio)
    assert called["n"] == 0


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, "unauthorized", AuthenticationError),
        (403, "forbidden", AuthenticationError),
        (413, "too large", InvalidRequestError),
        (400, "bad model", InvalidRequestError),
        (500, "server error", TransientProviderError),
        (503, "unavailable", TransientProviderError),
        (429, "slow down", RateLimitError),
        (429, "quota exceeded", QuotaExceededError),
    ],
)
def test_status_codes_map_to_typed_errors(tone_factory, status, body, expected) -> None:
    audio = tone_factory(1.0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=body)

    with pytest.raises(expected):
        _provider(handler).transcribe(audio)


def test_connection_error_is_unavailable(tone_factory) -> None:
    audio = tone_factory(1.0)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderUnavailableError) as excinfo:
        _provider(handler).transcribe(audio)
    assert "router" in excinfo.value.user_message.lower()


def test_timeout_is_reported_as_timeout(tone_factory) -> None:
    audio = tone_factory(1.0)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(ProviderTimeoutError):
        _provider(handler).transcribe(audio)


def test_non_json_body_is_a_transcription_error(tone_factory) -> None:
    audio = tone_factory(1.0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    from ai_transcriber.core.exceptions import TranscriptionError

    with pytest.raises(TranscriptionError):
        _provider(handler).transcribe(audio)


def test_missing_key_makes_provider_unavailable() -> None:
    provider = FreeLLMAPIProvider(base_url="http://x/v1", api_key=None)
    ready, detail = provider.is_available()
    assert ready is False
    assert "key" in detail.lower()
