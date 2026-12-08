"""Reusable presentation widgets for the dark window.

Nothing here owns application state: buttons and rows call back into :mod:`app`.
Drag-and-drop is optional; when ``tkinterdnd2`` is unavailable the dropzone still
opens the file picker on click.
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Iterable
from typing import Any

import customtkinter as ctk

from . import theme
from .format import format_clock

try:  # optional dependency
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:  # pragma: no cover - optional
    DND_FILES = None
    TkinterDnD = None


def init_dnd(root: Any) -> bool:
    """Load the Tk drag-and-drop package into an existing root, if installed."""
    if TkinterDnD is None:
        return False
    try:
        return bool(TkinterDnD._require(root))
    except Exception:  # pragma: no cover - optional
        return False


def register_drop(widget: Any, callback: Callable[[list[str]], None]) -> None:
    """Accept dropped files when the drag-and-drop package is present."""
    if DND_FILES is None:
        return
    try:
        widget.drop_target_register(DND_FILES)
        widget.dnd_bind(
            "<<Drop>>",
            lambda event: callback(list(widget.tk.splitlist(event.data))),
        )
    except Exception:  # pragma: no cover - optional
        return


# --------------------------------------------------------------------- buttons
def primary_button(
    master: Any, text: str, command: Callable[[], None], **kwargs: Any
) -> ctk.CTkButton:
    options: dict[str, Any] = {
        "height": 34,
        "corner_radius": 8,
        "fg_color": theme.ACCENT,
        "hover_color": theme.ACCENT_HOVER,
        "text_color": theme.ON_ACCENT,
        "font": theme.font("body_bold"),
    }
    options.update(kwargs)
    return ctk.CTkButton(master, text=text, command=command, **options)


def outline_button(
    master: Any, text: str, command: Callable[[], None], **kwargs: Any
) -> ctk.CTkButton:
    options: dict[str, Any] = {
        "height": 32,
        "corner_radius": 8,
        "fg_color": theme.INPUT,
        "hover_color": theme.INPUT_HOVER,
        "border_width": 1,
        "border_color": theme.BORDER,
        "text_color": theme.TEXT_SECONDARY,
        "font": theme.font("small"),
    }
    options.update(kwargs)
    return ctk.CTkButton(master, text=text, command=command, **options)


def quiet_button(
    master: Any, text: str, command: Callable[[], None], **kwargs: Any
) -> ctk.CTkButton:
    options: dict[str, Any] = {
        "height": 28,
        "corner_radius": 8,
        "fg_color": "transparent",
        "hover_color": theme.INPUT,
        "text_color": theme.TEXT_MUTED,
        "font": theme.font("small"),
    }
    options.update(kwargs)
    return ctk.CTkButton(master, text=text, command=command, **options)


# ---------------------------------------------------------------------- topbar
class TopBar(ctk.CTkFrame):
    """Brand, centered navigation and the global export action."""

    def __init__(
        self,
        master: Any,
        *,
        app_name: str,
        engine: str,
        pages: Iterable[str],
        on_nav: Callable[[str], None],
        on_export: Callable[[], None],
    ) -> None:
        super().__init__(master, fg_color=theme.RAIL, corner_radius=0, height=54)
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(2, weight=1)
        self._on_nav = on_nav
        self._tabs: dict[str, tuple[ctk.CTkButton, ctk.CTkFrame]] = {}
        self._export_job: str | None = None

        brand = ctk.CTkFrame(self, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="w", padx=18, pady=10)
        mark = ctk.CTkFrame(brand, fg_color="transparent")
        mark.pack(side="left", padx=(0, 9), pady=2)
        for height in (7, 14, 20, 10):
            bar = ctk.CTkFrame(
                mark,
                width=3,
                height=height,
                fg_color=theme.TEXT_PRIMARY,
                corner_radius=2,
            )
            bar.pack(side="left", padx=1, pady=(20 - height) // 2)
        ctk.CTkLabel(
            brand,
            text=app_name,
            font=theme.font("body_bold"),
            text_color=theme.TEXT_PRIMARY,
        ).pack(side="left")

        nav = ctk.CTkFrame(self, fg_color="transparent")
        nav.grid(row=0, column=1, pady=(6, 0))
        for page in pages:
            holder = ctk.CTkFrame(nav, fg_color="transparent")
            holder.pack(side="left", padx=2)
            button = ctk.CTkButton(
                holder,
                text=page,
                width=max(88, len(page) * 9 + 36),
                height=40,
                corner_radius=8,
                fg_color="transparent",
                hover_color=theme.INPUT,
                text_color=theme.TEXT_MUTED,
                font=theme.font("body"),
                command=lambda name=page: self._on_nav(name),
            )
            button.pack(fill="x")
            underline = ctk.CTkFrame(holder, height=2, fg_color="transparent", corner_radius=0)
            underline.pack(fill="x", padx=10)
            self._tabs[page] = (button, underline)

        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=0, column=2, sticky="e", padx=18)
        self.engine_label = ctk.CTkLabel(
            right,
            text=f"engine · {engine}",
            font=theme.font("tiny"),
            text_color=theme.TEXT_DIM,
        )
        self.engine_label.pack(side="left", padx=(0, 14))
        self.export_button = outline_button(right, "Export", on_export, width=92, height=30)
        self.export_button.configure(state="disabled")
        self.export_button.pack(side="left")

    def set_active(self, page: str) -> None:
        for name, (button, underline) in self._tabs.items():
            active = name == page
            button.configure(text_color=theme.TEXT_PRIMARY if active else theme.TEXT_MUTED)
            underline.configure(fg_color=theme.ACCENT if active else "transparent")

    def set_engine(self, label: str) -> None:
        self.engine_label.configure(text=f"engine · {label}")

    def set_export_enabled(self, enabled: bool) -> None:
        self.export_button.configure(state="normal" if enabled else "disabled")

    def flash_export(self) -> None:
        self.export_button.configure(text="Exported")
        if self._export_job is not None:
            self.after_cancel(self._export_job)
        self._export_job = self.after(1500, self._reset_export)

    def _reset_export(self) -> None:
        self._export_job = None
        self.export_button.configure(text="Export")


# ----------------------------------------------------------------------- cards
class Card(ctk.CTkFrame):
    def __init__(self, master: Any, **kwargs: Any) -> None:
        options: dict[str, Any] = {
            "fg_color": theme.SURFACE,
            "corner_radius": 12,
            "border_width": 1,
            "border_color": theme.BORDER,
        }
        options.update(kwargs)
        super().__init__(master, **options)


# ------------------------------------------------------------------ segmented
class Segmented(ctk.CTkFrame):
    """A small segmented control whose selected label stays readable on the accent."""

    def __init__(
        self,
        master: Any,
        values: Iterable[str],
        command: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, fg_color=theme.INPUT, corner_radius=8, **kwargs)
        self._command = command
        self._values = list(values)
        self._value = self._values[0] if self._values else ""
        self._buttons: dict[str, ctk.CTkButton] = {}
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="both", expand=True, padx=3, pady=3)
        for value in self._values:
            button = ctk.CTkButton(
                row,
                text=value,
                height=26,
                corner_radius=6,
                font=theme.font("small"),
                command=lambda item=value: self.set(item, notify=True),
            )
            button.pack(side="left", padx=1, fill="x", expand=True)
            self._buttons[value] = button
        self._paint()

    def _paint(self) -> None:
        for value, button in self._buttons.items():
            active = value == self._value
            button.configure(
                fg_color=theme.ACCENT if active else "transparent",
                hover_color=theme.ACCENT_HOVER if active else theme.INPUT_HOVER,
                text_color=theme.ON_ACCENT if active else theme.TEXT_MUTED,
            )

    def get(self) -> str:
        return self._value

    def set(self, value: str, *, notify: bool = False) -> None:
        if value not in self._buttons or value == self._value:
            return
        self._value = value
        self._paint()
        if notify and self._command is not None:
            self._command(value)

    def configure_state(self, state: str) -> None:
        for button in self._buttons.values():
            button.configure(state=state)


# -------------------------------------------------------------------- toggles
class ToggleRow(ctk.CTkFrame):
    def __init__(
        self,
        master: Any,
        label: str,
        *,
        description: str | None = None,
        command: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)
        self.grid_columnconfigure(0, weight=1)
        text = ctk.CTkFrame(self, fg_color="transparent")
        text.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            text,
            text=label,
            font=theme.font("body"),
            text_color=theme.TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        if description:
            ctk.CTkLabel(
                text,
                text=description,
                font=theme.font("small"),
                text_color=theme.TEXT_MUTED,
                anchor="w",
                justify="left",
                wraplength=420,
            ).pack(anchor="w", pady=(2, 0))
        self.switch = ctk.CTkSwitch(
            self,
            text="",
            width=44,
            height=22,
            switch_width=38,
            switch_height=20,
            corner_radius=10,
            border_width=0,
            fg_color=theme.INPUT_HOVER,
            progress_color=theme.ACCENT,
            button_color=theme.TEXT_PRIMARY,
            button_hover_color="#FFFFFF",
            command=command,
        )
        self.switch.grid(row=0, column=1, sticky="e", padx=(16, 0))

    def get(self) -> bool:
        return bool(self.switch.get())

    def set(self, value: bool) -> None:
        if value:
            self.switch.select()
        else:
            self.switch.deselect()


class Stepper(ctk.CTkFrame):
    def __init__(
        self,
        master: Any,
        *,
        minimum: int = 0,
        maximum: int = 15,
        value: int = 3,
        suffix: str = "s",
        command: Callable[[int], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, fg_color=theme.INPUT, corner_radius=8, **kwargs)
        self._minimum = minimum
        self._maximum = maximum
        self._value = max(minimum, min(maximum, int(value)))
        self._suffix = suffix
        self._command = command
        self._minus = ctk.CTkButton(
            self,
            text="−",
            width=26,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.INPUT_HOVER,
            text_color=theme.TEXT_SECONDARY,
            font=theme.font("body_bold"),
            command=lambda: self.set(self._value - 1),
        )
        self._minus.pack(side="left", padx=(3, 0), pady=3)
        self._label = ctk.CTkLabel(
            self,
            text=f"{self._value}{suffix}",
            width=40,
            font=theme.font("mono_small"),
            text_color=theme.TEXT_PRIMARY,
        )
        self._label.pack(side="left")
        self._plus = ctk.CTkButton(
            self,
            text="+",
            width=26,
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=theme.INPUT_HOVER,
            text_color=theme.TEXT_SECONDARY,
            font=theme.font("body_bold"),
            command=lambda: self.set(self._value + 1),
        )
        self._plus.pack(side="left", padx=(0, 3), pady=3)

    def get(self) -> int:
        return self._value

    def set(self, value: int) -> None:
        clamped = max(self._minimum, min(self._maximum, int(value)))
        if clamped == self._value:
            return
        self._value = clamped
        self._label.configure(text=f"{clamped}{self._suffix}")
        if self._command is not None:
            self._command(clamped)


# ------------------------------------------------------------------ level meter
class LevelMeter(tk.Canvas):
    """24 discrete bars, lit from the left as the input level rises."""

    BARS = 24

    def __init__(
        self,
        master: Any,
        *,
        width: int = 180,
        height: int = 18,
        background: str = theme.SURFACE,
    ) -> None:
        super().__init__(
            master,
            width=width,
            height=height,
            bg=background,
            highlightthickness=0,
            bd=0,
        )
        self._bars: list[int] = []
        self._level = 0.0
        self.bind("<Configure>", self._layout)
        self._layout()

    def _layout(self, _event: object = None) -> None:
        self.delete("all")
        self._bars = []
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1 or height <= 1:
            return
        gap = 3
        bar_width = max(2.0, (width - gap * (self.BARS - 1)) / self.BARS)
        for index in range(self.BARS):
            left = index * (bar_width + gap)
            self._bars.append(
                self.create_rectangle(
                    left,
                    0,
                    left + bar_width,
                    height,
                    fill=theme.INPUT_HOVER,
                    outline="",
                )
            )
        self._paint()

    def set_level(self, value: float) -> None:
        self._level = max(0.0, min(1.0, value))
        self._paint()

    def _paint(self) -> None:
        lit = int(self._level * self.BARS + 0.5)
        for index, item in enumerate(self._bars):
            self.itemconfigure(item, fill=theme.ACCENT if index < lit else theme.INPUT_HOVER)


# -------------------------------------------------------------------- dropzone
class DropZone(tk.Canvas):
    def __init__(
        self,
        master: Any,
        *,
        title: str,
        subtitle: str,
        command: Callable[[], None],
        height: int = 170,
    ) -> None:
        super().__init__(
            master,
            bg=theme.SURFACE,
            highlightthickness=0,
            bd=0,
            height=height,
            cursor="hand2",
        )
        self._title = title
        self._subtitle = subtitle
        self._hover = False
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", lambda _event: command())
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)

    def _enter(self, _event: object) -> None:
        self._hover = True
        self._draw()

    def _leave(self, _event: object) -> None:
        self._hover = False
        self._draw()

    def _draw(self) -> None:
        self.delete("all")
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 2 or height <= 2:
            return
        self.create_rectangle(
            2,
            2,
            width - 2,
            height - 2,
            outline=theme.ACCENT if self._hover else theme.BORDER,
            dash=(4, 4),
            width=1,
        )
        center = height / 2
        self.create_text(
            width / 2,
            center - 30,
            text="↑",
            fill=theme.TEXT_MUTED,
            font=theme.font("h1"),
        )
        self.create_text(
            width / 2,
            center + 2,
            text=self._title,
            fill=theme.TEXT_PRIMARY,
            font=theme.font("body_bold"),
        )
        self.create_text(
            width / 2,
            center + 24,
            text=self._subtitle,
            fill=theme.TEXT_MUTED,
            font=theme.font("small"),
        )


# ------------------------------------------------------------------ segment row
class SegmentRow(ctk.CTkFrame):
    """One editable transcript line: timestamp plus a borderless text field."""

    def __init__(
        self,
        master: Any,
        index: int,
        text: str,
        start: float,
        *,
        on_commit: Callable[[int, str], None],
        show_time: bool = True,
        on_split: Callable[[int, str, str], None] | None = None,
    ) -> None:
        super().__init__(master, fg_color=theme.SURFACE, corner_radius=6)
        self.index = index
        self._on_commit = on_commit
        self._on_split = on_split
        self._committed = text
        self._alive = True
        self._suppress = False

        self.time_label = ctk.CTkLabel(
            self,
            text=format_clock(start),
            width=58,
            anchor="w",
            font=theme.font("mono_small"),
            text_color=theme.TEXT_DIM,
        )
        if show_time:
            self.time_label.pack(side="left", padx=(8, 6), pady=2)

        self.variable = tk.StringVar(value=text)
        self.entry = tk.Entry(
            self,
            textvariable=self.variable,
            relief="flat",
            bd=0,
            highlightthickness=0,
            bg=theme.SURFACE,
            fg=theme.TEXT_PRIMARY,
            insertbackground=theme.TEXT_PRIMARY,
            selectbackground=theme.INPUT_HOVER,
            selectforeground=theme.TEXT_PRIMARY,
            font=theme.font("mono"),
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 10), pady=6)
        self.entry.bind("<Return>", self._on_return)
        self.entry.bind("<Escape>", self._on_escape)
        self.entry.bind("<FocusIn>", self._focus_in)
        self.entry.bind("<FocusOut>", self._focus_out)

    def _focus_in(self, _event: object) -> None:
        if self._alive:
            self.entry.configure(bg=theme.INPUT)

    def _focus_out(self, _event: object) -> None:
        if not self._alive:
            return
        self.entry.configure(bg=theme.SURFACE)
        self._commit()

    def _on_return(self, _event: object) -> str:
        if self._on_split is not None:
            self._split()
            return "break"
        self._commit()
        self.focus_set()
        return "break"

    def _split(self) -> None:
        """Split the line at the caret and hand both halves to the owner."""
        if not self._alive or self._suppress:
            return
        text = self.variable.get()
        caret = int(self.entry.index("insert"))
        before = text[:caret].strip()
        after = text[caret:].strip()
        self._committed = before
        self.variable.set(before)
        try:
            self._on_split(self.index, before, after)
        except Exception:
            return

    def _on_escape(self, _event: object) -> str:
        self._suppress = True
        self.variable.set(self._committed)
        self.focus_set()
        return "break"

    def _commit(self) -> None:
        if not self._alive or self._suppress:
            self._suppress = False
            return
        text = self.variable.get().strip()
        if text == self._committed:
            return
        self._committed = text
        try:
            self._on_commit(self.index, text)
        except Exception:
            return

    def set_text(self, text: str) -> None:
        self._committed = text
        self.variable.set(text)

    def set_time_visible(self, visible: bool) -> None:
        if visible:
            if not self.time_label.winfo_manager():
                self.time_label.pack(side="left", padx=(8, 6), pady=2, before=self.entry)
        elif self.time_label.winfo_manager():
            self.time_label.pack_forget()

    def destroy(self) -> None:
        self._alive = False
        super().destroy()
