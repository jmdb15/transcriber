"""Settings behaviour: local-only defaults, env overrides, warnings."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_transcriber.core.config import (
    CleanupMode,
    Device,
    LocalModelSize,
    RetentionPolicy,
    Settings,
    TranscriptionMode,
    default_data_dir,
    load_settings,
)
from ai_transcriber.core.exceptions import ConfigurationError


def test_local_only_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.transcription_mode is TranscriptionMode.LOCAL
    assert settings.cloud_consent is False
    assert settings.cloud_configured is False
    assert settings.freellmapi_api_key is None
    assert settings.local_model_size is LocalModelSize.SMALL
    assert settings.local_device is Device.AUTO
    assert settings.cleanup_mode is CleanupMode.CLEAN_VERBATIM
    assert settings.retention is RetentionPolicy.KEEP


def test_default_data_dir_is_per_user() -> None:
    path = default_data_dir()
    assert path.is_absolute()
    assert path.name == "AITranscriber"


def test_paths_are_derived_from_data_dir(settings: Settings) -> None:
    assert settings.logs_dir == settings.data_dir / "logs"
    assert settings.recordings_path == settings.data_dir / "recordings"
    assert settings.transcripts_path == settings.data_dir / "transcripts"
    assert settings.models_path == settings.data_dir / "models"
    assert settings.log_file == settings.logs_dir / "ai_transcriber.log"
    assert settings.tmp_path == settings.data_dir / "tmp"
    assert settings.history_db_path == settings.data_dir / "history.db"


def test_explicit_directories_win(settings: Settings, tmp_path: Path) -> None:
    custom = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        recordings_dir=tmp_path / "elsewhere" / "rec",
    )
    assert custom.recordings_path == tmp_path / "elsewhere" / "rec"
    assert custom.transcripts_path == custom.data_dir / "transcripts"


def test_ensure_dirs_creates_every_folder(settings: Settings) -> None:
    created = settings.ensure_dirs()
    assert len(created) == 6
    for directory in created:
        assert directory.is_dir()


def test_env_overrides_are_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AIT_TRANSCRIPTION_MODE", "hybrid")
    monkeypatch.setenv("AIT_CHUNK_TARGET_SECONDS", "30")
    monkeypatch.setenv("AIT_FREELLMAPI_API_KEY", "sk-test")
    monkeypatch.setenv("AIT_FREELLMAPI_BASE_URL", "http://localhost:3001/v1/")

    settings = Settings(_env_file=None, data_dir=tmp_path / "data")

    assert settings.transcription_mode is TranscriptionMode.HYBRID
    assert settings.chunk_target_seconds == 30.0
    assert settings.cloud_configured is True
    assert settings.freellmapi_api_key is not None
    assert settings.freellmapi_api_key.get_secret_value() == "sk-test"
    assert settings.freellmapi_base_url == "http://localhost:3001/v1"


def test_secret_never_appears_in_repr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AIT_FREELLMAPI_API_KEY", "sk-super-secret")
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")
    assert "sk-super-secret" not in repr(settings)
    assert "sk-super-secret" not in str(settings.model_dump())


def test_blank_secret_means_not_configured(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, freellmapi_api_key="   ")
    assert settings.freellmapi_api_key is None
    assert settings.cloud_configured is False


def test_missing_credentials_warn_but_do_not_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIT_TRANSCRIPTION_MODE", "hybrid")
    settings = Settings(_env_file=None)

    assert settings.cloud_configured is False
    joined = " ".join(settings.startup_warnings())
    assert "AIT_FREELLMAPI_API_KEY" in joined
    assert "AIT_CLOUD_CONSENT" in joined


def test_cloud_consent_removes_the_upload_warning(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        transcription_mode=TranscriptionMode.HYBRID,
        freellmapi_api_key="sk-test",
        cloud_consent=True,
    )
    warnings = " ".join(settings.startup_warnings())
    assert "AIT_CLOUD_CONSENT" not in warnings
    assert "AIT_FREELLMAPI_API_KEY" not in warnings


def test_cleanup_without_llm_warns(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert any("LLM" in warning for warning in settings.startup_warnings())

    configured = Settings(
        _env_file=None,
        data_dir=tmp_path,
        llm_base_url="http://localhost:3001/v1",
        llm_api_key="sk-test",
        llm_model="glm-5.2",
    )
    assert configured.llm_configured is True
    assert configured.startup_warnings() == []


def test_oversized_upload_cap_warns(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, chunk_max_upload_mb=40)
    assert any("25 MB" in warning for warning in settings.startup_warnings())


def test_delete_retention_is_announced(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, data_dir=tmp_path, retention=RetentionPolicy.DELETE_AFTER_EXPORT
    )
    assert any("deleted after" in warning for warning in settings.startup_warnings())


@pytest.mark.parametrize("chunk_seconds", [1.0, 4.9, 601.0])
def test_chunk_duration_must_be_sane(chunk_seconds: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_target_seconds=chunk_seconds)


def test_unknown_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="verbose")


def test_log_level_is_normalized() -> None:
    assert Settings(_env_file=None, log_level="debug").log_level == "DEBUG"


def test_empty_base_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, freellmapi_base_url="  ")


def test_load_settings_wraps_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIT_CHUNK_TARGET_SECONDS", "not-a-number")
    with pytest.raises(ConfigurationError) as excinfo:
        load_settings(_env_file=None)
    assert "chunk_target_seconds" in str(excinfo.value)
    assert excinfo.value.user_message.startswith("The configuration is invalid")


def test_load_settings_succeeds_with_overrides(tmp_path: Path) -> None:
    settings = load_settings(_env_file=None, data_dir=tmp_path / "data")
    assert settings.data_dir == tmp_path / "data"
