"""Typed application settings.

Loaded from ``AIT_*`` environment variables and an optional ``.env`` file.

Two rules shape this module:

* Missing cloud credentials never prevent startup. The defaults are local-only, and
  anything the user still has to fix is reported through :meth:`Settings.startup_warnings`
  rather than raised.
* Paths are derived from a single ``data_dir`` (``%LOCALAPPDATA%\\AITranscriber`` by
  default) so recordings, transcripts and models survive an executable update and
  never land inside the repository or the packaged bundle.
"""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .exceptions import ConfigurationError

APP_DIR_NAME = "AITranscriber"
LOG_FILE_NAME = "ai_transcriber.log"
FREE_TIER_UPLOAD_CAP_MB = 25.0


class TranscriptionMode(StrEnum):
    """Which engine may transcribe audio."""

    LOCAL = "local"
    CLOUD = "cloud"
    HYBRID = "hybrid"


class CleanupMode(StrEnum):
    """How aggressively the LLM may rewrite the transcript."""

    RAW = "raw"
    CLEAN_VERBATIM = "clean_verbatim"
    EDITED = "edited"


class RetentionPolicy(StrEnum):
    """What happens to source recordings once the work is done."""

    KEEP = "keep"
    DELETE_AFTER_EXPORT = "delete_after_export"


class LocalModelSize(StrEnum):
    """faster-whisper model sizes offered in settings."""

    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V3 = "large-v3"


class Device(StrEnum):
    """Inference device for local transcription."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class CaptureSource(StrEnum):
    """Where live audio comes from."""

    MICROPHONE = "microphone"
    SYSTEM = "system"


def default_data_dir() -> Path:
    """Per-user writable location for recordings, transcripts, models and logs."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / APP_DIR_NAME
    return Path.home() / f".{APP_DIR_NAME.lower()}"


class Settings(BaseSettings):
    """Application settings. All fields are optional and have working defaults."""

    model_config = SettingsConfigDict(
        env_prefix="AIT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- application -----------------------------------------------------
    app_name: str = "AI Transcriber"
    data_dir: Path = Field(default_factory=default_data_dir)
    log_level: str = "INFO"
    log_to_file: bool = True
    log_max_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    log_backup_count: int = Field(default=3, ge=0)

    # --- overridable locations (default: under data_dir) ------------------
    recordings_dir: Path | None = None
    transcripts_dir: Path | None = None
    models_dir: Path | None = None
    retention: RetentionPolicy = RetentionPolicy.KEEP

    # --- transcription ---------------------------------------------------
    transcription_mode: TranscriptionMode = TranscriptionMode.LOCAL
    chunk_target_seconds: float = Field(default=45.0, ge=5.0, le=600.0)
    chunk_max_upload_mb: float = Field(default=20.0, gt=0.0, le=200.0)
    request_timeout_seconds: float = Field(default=180.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)

    # --- audio capture ---------------------------------------------------
    capture_source: CaptureSource = CaptureSource.MICROPHONE
    input_device: str | None = None
    loopback_device: str | None = None
    capture_block_ms: int = Field(default=30, ge=10, le=200)

    # --- live transcription ----------------------------------------------
    # Audio is cut at silence once this much has accumulated, then transcribed.
    live_chunk_seconds: float = Field(default=6.0, ge=2.0, le=60.0)
    live_silence_db: float = Field(default=-40.0, ge=-80.0, le=-10.0)
    live_max_backlog_seconds: float = Field(default=45.0, ge=5.0, le=600.0)

    # --- type into the focused application ------------------------------
    auto_type_enabled: bool = False
    auto_type_delay_seconds: float = Field(default=3.0, ge=0.0, le=30.0)
    auto_type_char_delay_ms: int = Field(default=4, ge=0, le=100)
    auto_type_newline: bool = True

    # --- local engine ----------------------------------------------------
    local_model_size: LocalModelSize = LocalModelSize.SMALL
    local_device: Device = Device.AUTO
    local_compute_type: str = "int8"

    # --- cloud engine (self-hosted FreeLLMAPI router) --------------------
    freellmapi_base_url: str = "http://localhost:3001/v1"
    freellmapi_api_key: SecretStr | None = None
    cloud_transcription_model: str = "whisper-large-v3-turbo"
    cloud_consent: bool = False

    # --- transcript cleanup (any OpenAI-compatible LLM) ------------------
    cleanup_mode: CleanupMode = CleanupMode.CLEAN_VERBATIM
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: SecretStr | None = None

    # --- validation ------------------------------------------------------
    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if level not in allowed:
            raise ValueError(f"unknown log level {value!r}; expected one of {sorted(allowed)}")
        return level

    @field_validator("freellmapi_base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        url = value.strip().rstrip("/")
        if not url:
            raise ValueError("AIT_FREELLMAPI_BASE_URL must not be empty")
        return url

    @field_validator("llm_base_url")
    @classmethod
    def _normalize_optional_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        url = value.strip().rstrip("/")
        return url or None

    @field_validator("llm_model", "local_compute_type", "input_device", "loopback_device")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @field_validator("freellmapi_api_key", "llm_api_key", mode="before")
    @classmethod
    def _blank_secret_is_none(cls, value: object) -> object:
        """An empty value in .env means "not configured", not an empty key."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    # --- derived locations ----------------------------------------------
    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def log_file(self) -> Path:
        return self.logs_dir / LOG_FILE_NAME

    @property
    def recordings_path(self) -> Path:
        return self.recordings_dir or self.data_dir / "recordings"

    @property
    def transcripts_path(self) -> Path:
        return self.transcripts_dir or self.data_dir / "transcripts"

    @property
    def models_path(self) -> Path:
        return self.models_dir or self.data_dir / "models"

    @property
    def tmp_path(self) -> Path:
        """Scratch space for chunk WAVs; never shown to the user as output."""
        return self.data_dir / "tmp"

    @property
    def history_db_path(self) -> Path:
        return self.data_dir / "history.db"

    def ensure_dirs(self) -> tuple[Path, ...]:
        """Create every directory the application writes to, and return them."""
        directories = (
            self.data_dir,
            self.logs_dir,
            self.recordings_path,
            self.transcripts_path,
            self.models_path,
            self.tmp_path,
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        return directories

    # --- capability checks ----------------------------------------------
    @property
    def cloud_configured(self) -> bool:
        return self.freellmapi_api_key is not None

    @property
    def llm_configured(self) -> bool:
        return self.llm_api_key is not None and self.llm_base_url is not None

    def startup_warnings(self) -> list[str]:
        """Human-readable notices about a valid but incomplete configuration."""
        warnings: list[str] = []

        if self.transcription_mode is not TranscriptionMode.LOCAL and not self.cloud_configured:
            warnings.append(
                "Cloud transcription is selected but AIT_FREELLMAPI_API_KEY is not set; "
                "only local transcription will work."
            )

        if self.transcription_mode is not TranscriptionMode.LOCAL and not self.cloud_consent:
            warnings.append(
                "Cloud uploads are not enabled (AIT_CLOUD_CONSENT=false); "
                "no audio will leave this computer."
            )

        if self.cleanup_mode is not CleanupMode.RAW and not self.llm_configured:
            warnings.append(
                "Transcript cleanup is enabled but no LLM is configured "
                "(AIT_LLM_BASE_URL / AIT_LLM_API_KEY); raw transcripts will be kept."
            )

        if self.chunk_max_upload_mb > FREE_TIER_UPLOAD_CAP_MB:
            warnings.append(
                f"AIT_CHUNK_MAX_UPLOAD_MB={self.chunk_max_upload_mb:g} exceeds the "
                f"{FREE_TIER_UPLOAD_CAP_MB:g} MB free-tier upload cap most FreeLLMAPI "
                "providers enforce; cloud requests may be rejected."
            )

        if self.retention is RetentionPolicy.DELETE_AFTER_EXPORT:
            warnings.append(
                "Recordings will be deleted after a successful export "
                "(AIT_RETENTION=delete_after_export)."
            )

        return warnings


def load_settings(**overrides: object) -> Settings:
    """Load settings, turning validation failures into a clear ConfigurationError."""
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or 'settings'}: {error['msg']}"
            for error in exc.errors()
        )
        raise ConfigurationError(
            f"Invalid configuration: {problems}",
            user_message=f"The configuration is invalid: {problems}",
        ) from exc
