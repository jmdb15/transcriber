"""Error taxonomy: the retry/fallback rules the hybrid strategy relies on."""

from __future__ import annotations

import pytest

from ai_transcriber.core.exceptions import (
    AITranscriberError,
    AuthenticationError,
    ConfigurationError,
    InvalidRequestError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    QuotaExceededError,
    RateLimitError,
    TransientProviderError,
    UnsupportedAudioFormatError,
    is_fallback_eligible,
    is_retryable,
)


@pytest.mark.parametrize(
    "error",
    [
        TransientProviderError(),
        ProviderTimeoutError(),
        ProviderUnavailableError(),
        RateLimitError(),
    ],
)
def test_transient_failures_are_retryable(error: BaseException) -> None:
    assert is_retryable(error) is True
    assert is_fallback_eligible(error) is True


@pytest.mark.parametrize(
    "error",
    [AuthenticationError(), InvalidRequestError(), UnsupportedAudioFormatError()],
)
def test_permanent_failures_are_not_retried_or_handed_to_fallback(error: BaseException) -> None:
    assert is_retryable(error) is False
    assert is_fallback_eligible(error) is False


def test_quota_exhaustion_falls_back_without_retrying() -> None:
    error = QuotaExceededError()
    assert is_retryable(error) is False
    assert is_fallback_eligible(error) is True


def test_unknown_exceptions_are_neither_retried_nor_fallback_eligible() -> None:
    assert is_retryable(ValueError("boom")) is False
    assert is_fallback_eligible(ValueError("boom")) is False


def test_user_message_defaults_to_class_value() -> None:
    assert ConfigurationError().user_message == "The application configuration is invalid."


def test_user_message_can_be_overridden() -> None:
    error = ConfigurationError("bad AIT_LOG_LEVEL", user_message="Check your environment file.")
    assert str(error) == "bad AIT_LOG_LEVEL"
    assert error.user_message == "Check your environment file."


def test_every_error_shares_the_base_class() -> None:
    for error in (ConfigurationError(), AuthenticationError(), UnsupportedAudioFormatError()):
        assert isinstance(error, AITranscriberError)
