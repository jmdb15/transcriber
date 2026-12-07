"""Error taxonomy shared by every layer.

Two questions the rest of the application asks about a failure:

* ``is_retryable``          — is it worth sending the same request again?
* ``is_fallback_eligible``  — should a cloud failure hand the audio to the local engine?

Encoding both here keeps the transcription manager and the UI from each inventing
their own list of "bad" exceptions, and keeps the hybrid rules in one testable place.

Every exception carries ``user_message``, which is safe to display in the UI; the
exception text itself is for logs.
"""

from __future__ import annotations


class AITranscriberError(Exception):
    """Base class for every error this application raises deliberately."""

    user_message: str = "Something went wrong."

    def __init__(self, message: str | None = None, *, user_message: str | None = None) -> None:
        super().__init__(message or user_message or self.user_message)
        if user_message is not None:
            self.user_message = user_message


# --------------------------------------------------------------------------- config


class ConfigurationError(AITranscriberError):
    """Settings are invalid or incomplete in a way that prevents startup."""

    user_message = "The application configuration is invalid."


# ---------------------------------------------------------------------------- audio


class AudioError(AITranscriberError):
    """Base class for audio input and processing failures."""

    user_message = "The audio could not be processed."


class AudioFileError(AudioError):
    """A recording could not be opened, decoded, or is empty."""

    user_message = "This audio file could not be read."


class UnsupportedAudioFormatError(AudioFileError):
    """The container or codec is not supported by the available decoders."""

    user_message = "This audio format is not supported."


class AudioDeviceError(AudioError):
    """An output or input device is missing, disconnected, or unusable."""

    user_message = "The selected audio device is unavailable."


class RecordingError(AudioError):
    """Capture started but could not be completed."""

    user_message = "Recording stopped because of an error."


# ----------------------------------------------------------------------- providers


class ProviderError(AITranscriberError):
    """Base class for cloud and local provider failures.

    ``retryable`` is False by default: a subclass must opt in, so a new provider
    error cannot accidentally become an infinite retry loop.
    """

    user_message = "The transcription service failed."
    retryable: bool = False


class TransientProviderError(ProviderError):
    """Recoverable: timeouts, connection resets, 5xx responses."""

    user_message = "The transcription service is temporarily unavailable."
    retryable = True


class ProviderTimeoutError(TransientProviderError):
    """The request exceeded the configured timeout."""

    user_message = "The transcription service did not answer in time."


class ProviderUnavailableError(TransientProviderError):
    """The endpoint cannot be reached at all.

    This is the normal case when the self-hosted FreeLLMAPI router is not running.
    """

    user_message = "The transcription service is not reachable."


class RateLimitError(TransientProviderError):
    """The provider asked us to slow down."""

    user_message = "The transcription service is rate limiting this machine."


class QuotaExceededError(ProviderError):
    """The free allowance is spent. Not worth retrying, but local fallback is."""

    user_message = "The transcription service quota has been used up."
    retryable = False


class AuthenticationError(ProviderError):
    """Invalid or missing credentials. Never retried, never falls back silently."""

    user_message = "The transcription service rejected the API key."
    retryable = False


class InvalidRequestError(ProviderError):
    """The provider rejected the payload: bad format, too large, unknown model."""

    user_message = "The transcription service rejected this request."
    retryable = False


class TranscriptionError(AITranscriberError):
    """A provider answered, but the result could not be normalized."""

    user_message = "The transcript could not be produced."


# --------------------------------------------------------------------------- later


class CleanupError(AITranscriberError):
    """Transcript cleanup failed. The raw transcript is always kept."""

    user_message = "The transcript could not be cleaned; the raw version was kept."


class ExportError(AITranscriberError):
    """Writing DOCX, TXT, or SRT failed."""

    user_message = "The transcript could not be exported."


class StorageError(AITranscriberError):
    """The history database could not be read or written."""

    user_message = "The transcript history could not be saved."


class OutputError(AITranscriberError):
    """Typing into the focused application failed."""

    user_message = "The text could not be typed into the active window."


class LiveSessionError(AITranscriberError):
    """A live capture/transcription session could not start or continue."""

    user_message = "Live transcription stopped because of an error."


# ------------------------------------------------------------------------ helpers

_FALLBACK_ELIGIBLE: tuple[type[BaseException], ...] = (
    TransientProviderError,
    RateLimitError,
    QuotaExceededError,
    ProviderUnavailableError,
)


def is_retryable(error: BaseException) -> bool:
    """True when the same request may succeed if sent again."""
    return isinstance(error, ProviderError) and error.retryable


def is_fallback_eligible(error: BaseException) -> bool:
    """True when a cloud failure should hand the audio to the local engine.

    Credentials and malformed requests are excluded: falling back would mask a
    misconfiguration the user has to fix.
    """
    return isinstance(error, _FALLBACK_ELIGIBLE)
