"""Cloud transcription through a self-hosted FreeLLMAPI router.

The router speaks the OpenAI audio API at ``POST {base_url}/audio/transcriptions``.
Everything HTTP-shaped is confined to this module: the rest of the application only
ever sees ``core.exceptions`` and ``TranscriptResult``.

A request larger than ``max_upload_bytes`` is refused locally, before it is sent, so a
provider's 25 MB cap cannot silently truncate a chunk.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ...core.exceptions import (
    AuthenticationError,
    InvalidRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExceededError,
    RateLimitError,
    TranscriptionError,
    TransientProviderError,
)
from ...core.logging import get_logger
from ..base import BaseTranscriptionProvider, ProgressCallback
from ..schemas import Segment, TranscriptResult

logger = get_logger("transcription.freellmapi")

DEFAULT_UPLOAD_LIMIT = 25 * 1024 * 1024
QUOTA_MARKERS = ("quota", "insufficient", "credit", "billing", "exceeded your")


def _segment_from_payload(raw: Any) -> Segment | None:
    if not isinstance(raw, dict):
        return None
    text = str(raw.get("text", "") or "").strip()
    if not text:
        return None
    try:
        start = float(raw.get("start", 0.0) or 0.0)
        end = float(raw.get("end", start) or start)
    except (TypeError, ValueError):
        start = end = 0.0
    return Segment(start=max(0.0, start), end=max(start, end), text=text)


class FreeLLMAPIProvider(BaseTranscriptionProvider):
    """Talks to an OpenAI-compatible ``/audio/transcriptions`` endpoint."""

    name = "freellmapi"
    is_cloud = True
    supports_timestamps = True

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None,
        model: str = "whisper-large-v3-turbo",
        timeout: float = 180.0,
        max_upload_bytes: int = DEFAULT_UPLOAD_LIMIT,
        client: Any | None = None,
        transport: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_upload_bytes = max_upload_bytes
        self._client = client
        self._transport = transport

    # -- transport ------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import httpx

        self._client = httpx.Client(
            timeout=self.timeout,
            transport=self._transport,
            headers={"User-Agent": "ai-transcriber/0.1"},
        )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def is_available(self) -> tuple[bool, str]:
        if not self._api_key:
            return False, "no API key configured (AIT_FREELLMAPI_API_KEY)"
        return True, f"router at {self.base_url}"

    def check_health(self) -> tuple[bool, str]:
        """Quick reachability probe used by settings/--check; never raises."""
        try:
            response = self._get_client().get(f"{self.base_url}/models", timeout=5.0)
        except Exception as exc:
            return False, f"not reachable ({exc.__class__.__name__})"
        if response.status_code >= 400:
            return False, f"HTTP {response.status_code}"
        return True, "reachable"

    # -- transcription --------------------------------------------------
    def transcribe(
        self,
        audio_path: Path,
        *,
        offset_seconds: float = 0.0,
        language: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: threading.Event | None = None,
    ) -> TranscriptResult:
        audio_path = Path(audio_path)
        self._check_cancel(cancel)
        size = audio_path.stat().st_size
        if size > self.max_upload_bytes:
            raise InvalidRequestError(
                f"chunk {audio_path.name} is {size} bytes, above the "
                f"{self.max_upload_bytes} byte limit",
                user_message=(
                    "A chunk is larger than the provider allows; lower "
                    "AIT_CHUNK_MAX_UPLOAD_MB or the chunk length."
                ),
            )

        data: dict[str, str] = {"model": self.model, "response_format": "verbose_json"}
        if language:
            data["language"] = language

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        self._report(progress, 0.1)
        try:
            with audio_path.open("rb") as handle:
                response = self._get_client().post(
                    f"{self.base_url}/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files={"file": (audio_path.name, handle, "audio/wav")},
                )
        except Exception as exc:
            raise self._map_transport_error(exc) from exc

        self._check_cancel(cancel)
        self._report(progress, 0.8)
        if response.status_code >= 400:
            raise self._map_status_error(response)

        payload = self._parse_json(response)
        text = str(payload.get("text", "") or "")
        if not text and payload.get("segments"):
            text = " ".join(
                str(item.get("text", "")).strip()
                for item in payload["segments"]
                if isinstance(item, dict)
            ).strip()

        segments = [
            segment
            for segment in (_segment_from_payload(item) for item in payload.get("segments") or [])
            if segment is not None
        ]
        if segments:
            segments = [
                Segment(
                    start=segment.start + offset_seconds,
                    end=segment.end + offset_seconds,
                    text=segment.text,
                )
                for segment in segments
            ]
        self._report(progress, 1.0)
        return TranscriptResult(
            text=text.strip(),
            language=payload.get("language") if isinstance(payload, dict) else None,
            segments=segments,
            provider=self.name,
            model=self.model,
            audio_duration=payload.get("duration") if isinstance(payload, dict) else None,
        )

    # -- error mapping --------------------------------------------------
    @staticmethod
    def _parse_json(response: Any) -> dict[str, Any]:
        try:
            payload = response.json()
        except Exception as exc:
            body = getattr(response, "text", "") or ""
            raise TranscriptionError(
                f"provider returned non-JSON body: {body[:200]!r}",
                user_message="The transcription service returned an unexpected response.",
            ) from exc
        if not isinstance(payload, dict):
            raise TranscriptionError(
                f"provider returned {type(payload).__name__}, expected an object",
                user_message="The transcription service returned an unexpected response.",
            )
        return payload

    @staticmethod
    def _map_transport_error(exc: BaseException) -> BaseException:
        name = exc.__class__.__name__.lower()
        if "timeout" in name:
            return ProviderTimeoutError(f"request timed out: {exc}")
        if "connect" in name or "network" in name or "refused" in str(exc).lower():
            return ProviderUnavailableError(
                f"could not reach the router: {exc}",
                user_message=(
                    "The FreeLLMAPI router is not reachable. Is the Docker container running?"
                ),
            )
        return TransientProviderError(f"transport error: {exc}")

    def _map_status_error(self, response: Any) -> BaseException:
        status = int(response.status_code)
        body = (getattr(response, "text", "") or "")[:400]
        lowered = body.lower()

        if status in (401, 403):
            return AuthenticationError(
                f"HTTP {status}: {body}",
                user_message="The router rejected the API key (HTTP 401/403).",
            )
        if status == 413:
            return InvalidRequestError(
                f"HTTP 413: {body}",
                user_message="The audio is too large for the provider (HTTP 413).",
            )
        if status == 429:
            if any(marker in lowered for marker in QUOTA_MARKERS):
                return QuotaExceededError(f"HTTP 429 quota: {body}")
            return RateLimitError(f"HTTP 429: {body}")
        if status in (400, 404, 405, 422):
            if any(marker in lowered for marker in QUOTA_MARKERS):
                return QuotaExceededError(f"HTTP {status} quota: {body}")
            return InvalidRequestError(f"HTTP {status}: {body}")
        if status >= 500:
            return TransientProviderError(f"HTTP {status}: {body}")
        return InvalidRequestError(f"HTTP {status}: {body}")
