"""LLM transcript cleanup, with a check that flags invented content.

The raw transcript is never modified. Cleanup runs in token-budgeted batches, and each
batch's output is compared against its input: words and numbers that appear in the
output but not in the input are reported so a human can review them. A failed batch
returns the raw text for that batch and a warning, never an exception that loses work.
"""

from __future__ import annotations

import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..core.config import CleanupMode, Settings
from ..core.exceptions import AITranscriberError
from ..core.logging import get_logger
from .prompts import PromptMode, build_messages

logger = get_logger("ai.cleanup")

MAX_BATCH_CHARACTERS = 3000
TOKEN_RE = re.compile(r"[A-Za-z0-9''\-]+")
NUMBER_RE = re.compile(r"\b\d[\d,.]*\b")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")

MODE_MAP = {
    CleanupMode.RAW: PromptMode.RAW,
    CleanupMode.CLEAN_VERBATIM: PromptMode.CLEAN_VERBATIM,
    CleanupMode.EDITED: PromptMode.EDITED,
}


@dataclass
class CleanupOutcome:
    """Cleaned text plus everything a reviewer needs to trust it."""

    text: str
    mode: CleanupMode
    changed: bool
    flagged_tokens: list[str] = field(default_factory=list)
    flagged_numbers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    batches: int = 0
    skipped: bool = False

    @property
    def needs_review(self) -> bool:
        return bool(self.flagged_tokens or self.flagged_numbers or self.warnings)


def tokenise(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def find_insertions(raw: str, cleaned: str, *, limit: int = 20) -> list[str]:
    """Words present in ``cleaned`` more often than in ``raw``."""
    raw_counts = Counter(tokenise(raw))
    cleaned_counts = Counter(tokenise(cleaned))
    inserted: list[str] = []
    for token, count in cleaned_counts.items():
        surplus = count - raw_counts.get(token, 0)
        if surplus > 0:
            inserted.extend([token] * surplus)
    return inserted[:limit]


def find_new_numbers(raw: str, cleaned: str, *, limit: int = 20) -> list[str]:
    """Numbers in ``cleaned`` that never appear in ``raw``."""
    raw_numbers = Counter(NUMBER_RE.findall(raw))
    cleaned_numbers = Counter(NUMBER_RE.findall(cleaned))
    return [
        number for number, count in cleaned_numbers.items() if count > raw_numbers.get(number, 0)
    ][:limit]


def split_batches(text: str, *, max_characters: int = MAX_BATCH_CHARACTERS) -> list[str]:
    """Split text into batches on sentence or paragraph boundaries."""
    if len(text) <= max_characters:
        return [text]
    batches: list[str] = []
    current = ""
    for piece in SENTENCE_BREAK.split(text):
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) > max_characters and current:
            batches.append(current)
            current = piece
        elif len(candidate) > max_characters:
            # A single enormous run-on sentence: hard split.
            for start in range(0, len(piece), max_characters):
                batches.append(piece[start : start + max_characters])
            current = ""
        else:
            current = candidate
    if current:
        batches.append(current)
    return [batch for batch in batches if batch.strip()]


class CleanupManager:
    """Calls an OpenAI-compatible chat endpoint to tidy a transcript."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        transport: Any | None = None,
        timeout: float | None = None,
    ) -> None:
        self.settings = settings
        self._client = client
        self._transport = transport
        self.timeout = timeout or settings.request_timeout_seconds

    @property
    def available(self) -> bool:
        return bool(
            self.settings.llm_base_url
            and self.settings.llm_api_key is not None
            and self.settings.llm_model
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import httpx

        self._client = httpx.Client(timeout=self.timeout, transport=self._transport)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def clean(
        self,
        raw_text: str,
        *,
        mode: CleanupMode | None = None,
        cancel: threading.Event | None = None,
    ) -> CleanupOutcome:
        target = mode or self.settings.cleanup_mode
        if target is CleanupMode.RAW:
            return CleanupOutcome(text=raw_text, mode=target, changed=False, skipped=True)

        if not self.available:
            return CleanupOutcome(
                text=raw_text,
                mode=target,
                changed=False,
                skipped=True,
                warnings=[
                    "Cleanup was skipped: set AIT_LLM_BASE_URL, AIT_LLM_MODEL and "
                    "AIT_LLM_API_KEY to enable it."
                ],
            )

        prompt_mode = MODE_MAP[target]
        batches = split_batches(raw_text)
        outputs: list[str] = []
        flagged_tokens: list[str] = []
        flagged_numbers: list[str] = []
        warnings: list[str] = []

        for index, batch in enumerate(batches):
            if cancel is not None and cancel.is_set():
                warnings.append("Cleanup was cancelled; the remaining text is raw.")
                outputs.extend(batches[index:])
                break
            try:
                cleaned = self._clean_batch(batch, prompt_mode)
            except AITranscriberError as exc:
                warnings.append(f"Cleanup failed for one section: {exc.user_message}")
                outputs.append(batch)
                continue
            except Exception as exc:  # noqa: BLE001 - network, JSON, anything
                logger.warning("Cleanup batch failed: %s", exc)
                warnings.append(f"Cleanup failed for one section: {exc}")
                outputs.append(batch)
                continue

            inserted = find_insertions(batch, cleaned)
            new_numbers = find_new_numbers(batch, cleaned)
            if inserted:
                flagged_tokens.extend(inserted)
            if new_numbers:
                flagged_numbers.extend(new_numbers)
            outputs.append(cleaned)

        cleaned_text = "\n\n".join(outputs).strip() or raw_text
        if flagged_tokens or flagged_numbers:
            warnings.append(
                "Cleanup added content that was not in the raw transcript "
                "(words: "
                + ", ".join(sorted(set(flagged_tokens))[:10])
                + ("; numbers: " + ", ".join(flagged_numbers[:10]) if flagged_numbers else "")
                + "). Review before delivery."
            )
        return CleanupOutcome(
            text=cleaned_text,
            mode=target,
            changed=cleaned_text.strip() != raw_text.strip(),
            flagged_tokens=flagged_tokens,
            flagged_numbers=flagged_numbers,
            warnings=warnings,
            batches=len(batches),
        )

    def _clean_batch(self, batch: str, mode: PromptMode) -> str:
        key = self.settings.llm_api_key
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
        payload = {
            "model": self.settings.llm_model,
            "temperature": 0,
            "messages": build_messages(batch, mode),
        }
        base = (self.settings.llm_base_url or "").rstrip("/")
        response = self._get_client().post(
            f"{base}/chat/completions", headers=headers, json=payload
        )
        if response.status_code >= 400:
            body = (getattr(response, "text", "") or "")[:300]
            raise AITranscriberError(
                f"cleanup HTTP {response.status_code}: {body}",
                user_message=f"The LLM rejected the cleanup request (HTTP {response.status_code}).",
            )
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise AITranscriberError(
                f"unexpected cleanup response: {exc}",
                user_message="The LLM returned an unexpected response.",
            ) from exc
        text = str(content or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[1] if "\n" in text else text
        return text.strip() or batch
