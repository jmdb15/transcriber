"""Every module must import on a machine without credentials or audio devices."""

from __future__ import annotations

import importlib
import pkgutil

import ai_transcriber


def test_every_module_imports() -> None:
    failures: list[str] = []
    for module in pkgutil.walk_packages(ai_transcriber.__path__, ai_transcriber.__name__ + "."):
        try:
            importlib.import_module(module.name)
        except Exception as exc:  # noqa: BLE001 - reported as a list below
            failures.append(f"{module.name}: {exc.__class__.__name__}: {exc}")
    assert failures == []


def test_version_is_exposed() -> None:
    assert ai_transcriber.__version__.count(".") == 2
