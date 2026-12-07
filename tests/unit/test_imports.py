"""Every module must import cleanly: that is the Phase 1 gate."""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

import pytest

import ai_transcriber


def _all_module_names() -> list[str]:
    names = [ai_transcriber.__name__]
    for module in pkgutil.walk_packages(
        ai_transcriber.__path__, prefix=f"{ai_transcriber.__name__}."
    ):
        names.append(module.name)
    return sorted(names)


@pytest.mark.parametrize("module_name", _all_module_names())
def test_module_imports(module_name: str) -> None:
    assert importlib.import_module(module_name) is not None


def test_package_exposes_version() -> None:
    assert isinstance(ai_transcriber.__version__, str)
    assert ai_transcriber.__version__.count(".") == 2


def test_entry_point_is_callable() -> None:
    entry = importlib.import_module("ai_transcriber.main")
    assert callable(entry.main)


def test_main_check_mode_exits_without_a_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AIT_DATA_DIR", str(tmp_path / "data"))
    main = importlib.import_module("ai_transcriber.main").main

    assert main(["--check"]) == 0
    output = capsys.readouterr().out
    assert "configuration OK" in output
    assert "transcription  : local" in output
    assert (tmp_path / "data" / "recordings").is_dir()
