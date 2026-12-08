"""Design tokens, fonts and shared CustomTkinter setup.

The palette mirrors ``ui_plan/ai-transcriber-ui-plan.md``: a near-black canvas, a
slightly darker control rail, a single card surface, one blue accent and three
semantic status colours. Font families are resolved from what Windows has installed;
no font files are bundled, so the plan's faces fall back to Segoe UI / Consolas.
"""

from __future__ import annotations

import tkinter.font as tkfont
from typing import Any

import customtkinter as ctk

# -- palette ----------------------------------------------------------------
CANVAS = "#0B0C0E"
RAIL = "#0E1013"
SURFACE = "#111317"
SURFACE_ALT = "#0F1115"
INPUT = "#15181E"
INPUT_HOVER = "#1A1D24"
BORDER = "#1F232B"

ACCENT = "#5E9EFF"
ACCENT_HOVER = "#78AEFF"
ON_ACCENT = "#07090D"

LISTENING = "#34D399"
PAUSED = "#FBBF24"
SAVED = "#C4B58D"
DANGER = "#F87171"

TEXT_PRIMARY = "#F3F4F6"
TEXT_SECONDARY = "#D1D5DB"
TEXT_MUTED = "#8B919E"
TEXT_DIM = "#6B7280"

# -- fonts ------------------------------------------------------------------
_FAMILIES: dict[str, tuple[str, ...]] = {
    "display": ("Plus Jakarta Sans", "Segoe UI"),
    "body": ("DM Sans", "Segoe UI"),
    "mono": ("JetBrains Mono", "Cascadia Mono", "Consolas"),
}

_ROLES: dict[str, tuple[str, int, str]] = {
    "display": ("display", 22, "bold"),
    "h1": ("display", 18, "bold"),
    "h2": ("display", 14, "bold"),
    "body": ("body", 12, "normal"),
    "body_bold": ("body", 12, "bold"),
    "small": ("body", 11, "normal"),
    "small_bold": ("body", 11, "bold"),
    "tiny": ("body", 10, "normal"),
    "mono": ("mono", 12, "normal"),
    "mono_small": ("mono", 11, "normal"),
    "mono_large": ("mono", 16, "bold"),
}

_resolved: dict[str, str] = {}


def apply_theme() -> None:
    """Force the dark shell before any widget is created."""
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")


def init_fonts(root: Any) -> None:
    """Resolve the preferred families once, against the installed font list."""
    try:
        installed = {name.lower(): name for name in tkfont.families(root)}
    except Exception:  # pragma: no cover - display-less environments
        installed = {}
    for role, preferences in _FAMILIES.items():
        _resolved[role] = next(
            (
                installed[preference.lower()]
                for preference in preferences
                if preference.lower() in installed
            ),
            preferences[-1],
        )


def font(role: str = "body") -> tuple[str, int, str]:
    """A Tk font tuple for a named role."""
    family_role, size, weight = _ROLES[role]
    family = _resolved.get(family_role) or _FAMILIES[family_role][-1]
    return (family, size, weight)
