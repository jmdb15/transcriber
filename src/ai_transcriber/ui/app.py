"""The desktop application window.

Views are thin: every long operation is submitted to :class:`TaskRunner`, which runs it
on a worker thread and delivers the result back here through ``widget.after``. Nothing
in this module imports a provider, a capture library or SQLite.

The Live page is still the one that matters for meetings and web videos: capture the
microphone or the system's output, transcribe continuously, and optionally type the
words into whichever window has focus. This module only changes how that is presented;
the session, file, cleanup, history and export processes are the same as before.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from ..audio.backends import list_loopbacks, list_microphones
from ..core.config import CaptureSource, LocalModelSize, Settings, TranscriptionMode
from ..core.logging import get_logger
from ..core.tasks import CancelToken, TaskRunner
from ..export.exporters import ExportFormat, export_transcript, suggested_filename
from ..live.session import LiveEvent, LiveSession, LiveState, describe_engine
from ..output.typewriter import typing_sink, typing_supported
from ..processing.audio_io import probe_audio
from ..processing.documents import document_kind, extract_document_text
from ..services import ApplicationServices
from ..transcription.manager import TranscriptionManager
from ..transcription.schemas import Segment, TranscriptResult
from . import theme
from .format import (
    auto_punctuate,
    count_words,
    format_clock,
    format_size,
    history_source_label,
    local_timestamp,
)
from .widgets import (
    Card,
    DropZone,
    LevelMeter,
    Segmented,
    SegmentRow,
    Stepper,
    ToggleRow,
    TopBar,
    init_dnd,
    outline_button,
    primary_button,
    quiet_button,
    register_drop,
)

logger = get_logger("ui")

WINDOW_SIZE = "1320x860"
MIN_SIZE = (1120, 720)
PAGES = ("Live", "Files", "Transcript", "History", "Settings")

FILE_FILETYPES = [
    (
        "Audio, video and documents",
        "*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.mp4 *.mkv *.webm "
        "*.docx *.pdf *.xlsx *.xlsm *.csv *.txt *.md",
    ),
    ("Audio and video files", "*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.mp4 *.mkv *.webm"),
    ("Documents", "*.docx *.pdf *.xlsx *.xlsm *.csv *.txt *.md"),
    ("All files", "*.*"),
]

LANGUAGES = {
    "Auto-detect": None,
    "English (US)": "en",
    "English (UK)": "en",
    "Japanese": "ja",
    "Spanish": "es",
    "German": "de",
    "French": "fr",
}

VAD_LEVELS = {"Low": -30.0, "Balanced": -40.0, "High": -50.0}

MODEL_CARDS = (
    (LocalModelSize.TINY, "Tiny", "75 MB · Fastest response"),
    (LocalModelSize.SMALL, "Small", "466 MB · Balanced accuracy"),
    (LocalModelSize.MEDIUM, "Medium", "1.5 GB · Higher accuracy"),
    (LocalModelSize.LARGE_V3, "Large v3", "2.9 GB · Maximum accuracy"),
)

CONTAINERS = ("WAV · 16 kHz Mono PCM", "FLAC · Lossless Compressed", "MP3 · 320 kbps")


@dataclass(eq=False)
class QueueItem:
    """One file in the batch queue."""

    path: Path
    duration: float = 0.0
    size_mb: float = 0.0
    kind: str = "audio"
    document_text: str | None = None
    status: str = "Queued"
    progress: float = 0.0
    result: TranscriptResult | None = None
    transcript_id: int | None = None
    error: str = ""
    row: QueueRow | None = None


class QueueRow(ctk.CTkFrame):
    """A table row for one queued file."""

    def __init__(
        self,
        master,
        item: QueueItem,
        *,
        on_open,
        on_remove,
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self.item = item
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, minsize=84)
        self.grid_columnconfigure(2, minsize=84)
        self.grid_columnconfigure(3, minsize=200)
        self.grid_columnconfigure(4, minsize=110)

        ctk.CTkLabel(
            self,
            text=item.path.name,
            font=theme.font("mono_small"),
            text_color=theme.TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=(10, 8), pady=12)
        ctk.CTkLabel(
            self,
            text=("—" if item.kind == "document" else format_clock(item.duration)),
            font=theme.font("mono_small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=1, sticky="w", pady=12)
        ctk.CTkLabel(
            self,
            text=format_size(item.size_mb),
            font=theme.font("mono_small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=2, sticky="w", pady=12)

        status_box = ctk.CTkFrame(self, fg_color="transparent")
        status_box.grid(row=0, column=3, sticky="w", padx=(8, 4), pady=10)
        self.status_label = ctk.CTkLabel(
            status_box,
            text=item.status,
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        )
        self.status_label.pack(anchor="w")
        self.progress = ctk.CTkProgressBar(
            status_box,
            width=140,
            height=4,
            corner_radius=2,
            fg_color=theme.INPUT,
            progress_color=theme.ACCENT,
        )
        self.progress.set(0.0)
        self.progress.pack(anchor="w", pady=(4, 0))
        self.progress.pack_forget()

        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.grid(row=0, column=4, sticky="e", padx=(4, 10), pady=8)
        self.open_button = quiet_button(actions, "Open", lambda: on_open(item), width=52)
        self.open_button.pack(side="left", padx=(0, 2))
        quiet_button(actions, "✕", lambda: on_remove(item), width=26).pack(side="left")

        ctk.CTkFrame(self, height=1, fg_color=theme.BORDER).grid(
            row=1, column=0, columnspan=5, sticky="ew", padx=10
        )
        self.refresh()

    def refresh(self) -> None:
        colours = {
            "Completed": theme.LISTENING,
            "Ready": theme.LISTENING,
            "Reading…": theme.PAUSED,
            "Failed": theme.DANGER,
            "Cancelled": theme.PAUSED,
            "Queued": theme.TEXT_DIM,
        }
        running = self.item.status.startswith("Transcribing")
        self.status_label.configure(
            text=self.item.status,
            text_color=colours.get(self.item.status, theme.TEXT_SECONDARY),
        )
        if running:
            self.progress.pack(anchor="w", pady=(4, 0))
            self.progress.set(self.item.progress)
        else:
            self.progress.pack_forget()
        self.open_button.configure(
            state="normal" if (self.item.result or self.item.document_text) else "disabled"
        )

    def set_progress(self, value: float) -> None:
        self.item.progress = value
        self.item.status = f"Transcribing… {value * 100:.0f}%"
        self.status_label.configure(text=self.item.status, text_color=theme.TEXT_SECONDARY)
        if not self.progress.winfo_manager():
            self.progress.pack(anchor="w", pady=(4, 0))
        self.progress.set(value)


class TranscriberApp(ctk.CTk):
    """Main window."""

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        theme.init_fonts(self)
        self.settings = settings
        self.services = ApplicationServices.build(settings)
        self.runner = TaskRunner(self)

        # live state
        self.live: LiveSession | None = None
        self._pending_session: LiveSession | None = None
        self._countdown_job: str | None = None
        self._live_segments: list[Segment] = []
        self._live_rows: list[SegmentRow] = []
        self._live_rendering = False
        self._session_source = settings.capture_source
        self._recording_path: Path | None = None
        self._show_live_timestamps = False

        # current transcript state
        self.current_result: TranscriptResult | None = None
        self.current_transcript_id: int | None = None
        self.current_title = "Live session"
        self._transcript_segments: list[Segment] = []
        self._transcript_rows: list[SegmentRow] = []
        self._transcript_rendering = False
        self._transcript_mode = "Timestamped"
        self._transcript_audio: Path | None = None
        self._prose_text: str | None = None

        # interface preferences applied to the running session
        self._auto_punctuation = True
        self._language_name = "Auto-detect"
        self._save_recordings = True
        self._output_dir = settings.recordings_path
        self._engine_choice = "Auto"

        # files queue
        self._queue: list[QueueItem] = []
        self._queue_running = False
        self._queue_job = None
        self._queue_token: CancelToken | None = None
        self._queue_manager: TranscriptionManager | None = None
        self._active_item: QueueItem | None = None

        # shell state
        self._active_page = "Live"
        self._devices: list[str] = []
        self._history_search_job: str | None = None
        self._type_job: str | None = None
        self._closing = False
        self._dnd = init_dnd(self)

        self.title(settings.app_name)
        self.geometry(WINDOW_SIZE)
        self.minsize(*MIN_SIZE)
        self.configure(fg_color=theme.CANVAS)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_shell()
        self._build_live_page()
        self._build_files_page()
        self._build_transcript_page()
        self._build_history_page()
        self._build_settings_page()
        self._show_page("Live")
        self._refresh_history()
        self._refresh_export_state()
        self._status("Ready.")
        logger.info("Window opened")

    # ------------------------------------------------------------------ shell
    def _build_shell(self) -> None:
        self.topbar = TopBar(
            self,
            app_name=self.settings.app_name,
            engine=describe_engine(self.settings),
            pages=PAGES,
            on_nav=self._show_page,
            on_export=self._export_active,
        )
        self.topbar.pack(fill="x")

        status_bar = ctk.CTkFrame(self, fg_color=theme.RAIL, corner_radius=0, height=26)
        status_bar.pack(side="bottom", fill="x")
        status_bar.pack_propagate(False)
        self.status_label = ctk.CTkLabel(
            status_bar,
            text="",
            font=theme.font("tiny"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self.status_label.pack(side="left", padx=18)

        self.page_host = ctk.CTkFrame(self, fg_color=theme.CANVAS, corner_radius=0)
        self.page_host.pack(fill="both", expand=True)
        self.page_host.grid_rowconfigure(0, weight=1)
        self.page_host.grid_columnconfigure(0, weight=1)

    def _show_page(self, page: str) -> None:
        frame = getattr(self, f"_page_{page.lower()}", None)
        if frame is None:
            return
        self._active_page = page
        frame.tkraise()
        self.topbar.set_active(page)
        self._refresh_export_state()

    def _status(self, message: str, *, tone: str = "muted") -> None:
        colours = {
            "muted": theme.TEXT_DIM,
            "ok": theme.LISTENING,
            "warn": theme.PAUSED,
            "error": theme.DANGER,
        }
        self.status_label.configure(text=message, text_color=colours.get(tone, theme.TEXT_DIM))

    def _refresh_export_state(self) -> None:
        result = self._active_result()
        self.topbar.set_export_enabled(bool(result and result.text.strip()))

    def _active_result(self) -> TranscriptResult | None:
        if self._active_page == "Live" and self._live_segments:
            return TranscriptResult.from_segments(
                list(self._live_segments), provider=self._live_provider()
            )
        if self._transcript_segments:
            return self._transcript_result()
        if self.current_result is not None and self.current_result.text.strip():
            return self.current_result
        if self._live_segments:
            return TranscriptResult.from_segments(
                list(self._live_segments), provider=self._live_provider()
            )
        return None

    def _live_provider(self) -> str:
        try:
            return self.services.manager.local.name
        except Exception:  # pragma: no cover - defensive
            return "local"

    def _export_active(self) -> None:
        result = self._active_result()
        if result is None or not result.text.strip():
            return
        title = self.current_title if self._active_page != "Live" else "Live session"
        initial = suggested_filename(title or "transcript", ExportFormat.TXT)
        path = filedialog.asksaveasfilename(
            title="Export transcript",
            defaultextension=".txt",
            initialdir=str(self.settings.transcripts_path),
            initialfile=initial,
            filetypes=[
                ("Text file", "*.txt"),
                ("Word document", "*.docx"),
                ("PDF document", "*.pdf"),
            ],
        )
        if not path:
            return
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix in (".docx", ".pdf"):
            try:
                export_transcript(result, target, fmt=suffix.lstrip("."), title=target.stem)
            except Exception as exc:  # noqa: BLE001 - reported to the user
                message = getattr(exc, "user_message", None) or str(exc)
                self._status(message, tone="error")
                return
        else:
            body = result.text.strip() + "\n"
            try:
                target.write_text(body, "utf-8")
            except OSError as exc:
                self._status(f"Could not write {target.name}: {exc}", tone="error")
                return
        self.topbar.flash_export()
        self._status(f"Exported to {target.name}", tone="ok")

    # ------------------------------------------------------------------- live
    def _build_live_page(self) -> None:
        page = ctk.CTkFrame(self.page_host, fg_color=theme.CANVAS, corner_radius=0)
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_columnconfigure(0, minsize=260)
        page.grid_columnconfigure(1, weight=1)
        page.grid_rowconfigure(0, weight=1)
        self._page_live = page

        rail = ctk.CTkFrame(page, fg_color=theme.RAIL, corner_radius=0, width=260)
        rail.grid(row=0, column=0, sticky="nsew")
        rail.grid_propagate(False)
        inner = ctk.CTkFrame(rail, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=18, pady=(18, 16))
        inner.grid_columnconfigure(0, weight=1)
        inner.grid_rowconfigure(8, weight=1)

        ctk.CTkLabel(
            inner,
            text="Audio source",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=0, sticky="ew")
        self.source_seg = Segmented(
            inner, ["Microphone", "System audio"], command=self._on_source_change
        )
        self.source_seg.grid(row=1, column=0, sticky="ew", pady=(6, 18))
        self.source_seg.set(
            "System audio" if self.settings.capture_source is CaptureSource.SYSTEM else "Microphone"
        )

        device_head = ctk.CTkFrame(inner, fg_color="transparent")
        device_head.grid(row=2, column=0, sticky="ew")
        device_head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            device_head,
            text="Input device",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.refresh_button = quiet_button(
            device_head, "Refresh", lambda: self._refresh_devices(feedback=True), height=24
        )
        self.refresh_button.grid(row=0, column=1, sticky="e")

        self.device_menu = ctk.CTkOptionMenu(
            inner,
            values=["No device found"],
            width=224,
            height=34,
            corner_radius=8,
            fg_color=theme.INPUT,
            button_color=theme.INPUT,
            button_hover_color=theme.INPUT_HOVER,
            text_color=theme.TEXT_SECONDARY,
            dropdown_fg_color=theme.SURFACE,
            dropdown_hover_color=theme.INPUT_HOVER,
            dropdown_text_color=theme.TEXT_SECONDARY,
            font=theme.font("small"),
            dropdown_font=theme.font("small"),
            anchor="w",
        )
        self.device_menu.grid(row=3, column=0, sticky="ew", pady=(6, 18))

        self.autotype_toggle = ToggleRow(
            inner,
            "Type into focused app",
            command=self._on_autotype_change,
        )
        self.autotype_toggle.grid(row=4, column=0, sticky="ew")
        if self.settings.auto_type_enabled:
            self.autotype_toggle.set(True)

        delay_row = ctk.CTkFrame(inner, fg_color="transparent")
        delay_row.grid(row=5, column=0, sticky="ew", pady=(12, 0))
        delay_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            delay_row,
            text="Focus delay",
            font=theme.font("small"),
            text_color=theme.TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.delay_stepper = Stepper(
            delay_row,
            minimum=0,
            maximum=15,
            value=int(self.settings.auto_type_delay_seconds),
        )
        self.delay_stepper.grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            inner,
            text=("Start, then click the target window (Notepad, browser…) during the countdown."),
            font=theme.font("small"),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=220,
        ).grid(row=6, column=0, sticky="ew", pady=(8, 0))

        telemetry = ctk.CTkFrame(inner, fg_color="transparent")
        telemetry.grid(row=9, column=0, sticky="sew")
        telemetry.grid_columnconfigure(1, weight=1)
        self.telemetry: dict[str, ctk.CTkLabel] = {}
        for index, key in enumerate(("Status", "Engine", "Segments", "Characters", "Elapsed")):
            ctk.CTkLabel(
                telemetry,
                text=key,
                font=theme.font("small"),
                text_color=theme.TEXT_MUTED,
                anchor="w",
            ).grid(row=index, column=0, sticky="w", pady=2)
            value = ctk.CTkLabel(
                telemetry,
                text="–",
                font=theme.font("mono_small"),
                text_color=theme.TEXT_SECONDARY,
                anchor="e",
            )
            value.grid(row=index, column=1, sticky="e", pady=2)
            self.telemetry[key] = value

        main = ctk.CTkFrame(page, fg_color=theme.CANVAS)
        main.grid(row=0, column=1, sticky="nsew", padx=(28, 28), pady=(18, 22))
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(3, weight=1)

        transport = ctk.CTkFrame(main, fg_color="transparent")
        transport.grid(row=0, column=0, sticky="ew")
        transport.grid_columnconfigure(3, weight=1)
        self.start_button = primary_button(
            transport, "Start listening", self._start_live, width=150
        )
        self.start_button.grid(row=0, column=0)
        self.pause_button = outline_button(
            transport, "Pause", self._toggle_pause, width=88, state="disabled"
        )
        self.pause_button.grid(row=0, column=1, padx=8)
        self.stop_button = outline_button(
            transport, "Stop", self._stop_live, width=80, state="disabled"
        )
        self.stop_button.grid(row=0, column=2)
        self.level_meter = LevelMeter(transport)
        self.level_meter.grid(row=0, column=4, padx=(0, 14), sticky="e")
        self.live_timer = ctk.CTkLabel(
            transport,
            text="00:00",
            font=theme.font("mono_large"),
            text_color=theme.TEXT_SECONDARY,
        )
        self.live_timer.grid(row=0, column=5, sticky="e")

        self.recording_strip = ctk.CTkFrame(main, fg_color=theme.SURFACE_ALT, corner_radius=8)
        self.recording_strip.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self.recording_strip.grid_columnconfigure(0, weight=1)
        self.recording_label = ctk.CTkLabel(
            self.recording_strip,
            text="",
            font=theme.font("mono_small"),
            text_color=theme.SAVED,
            anchor="w",
        )
        self.recording_label.grid(row=0, column=0, sticky="ew", padx=12, pady=9)
        self.copy_path_button = quiet_button(
            self.recording_strip, "Copy path", self._copy_recording_path, height=24
        )
        self.copy_path_button.grid(row=0, column=1, padx=(8, 4))
        quiet_button(self.recording_strip, "×", self._dismiss_recording, width=24, height=24).grid(
            row=0, column=2, padx=(0, 8)
        )
        self.recording_strip.grid_remove()

        self.live_notice = ctk.CTkLabel(
            main,
            text="",
            font=theme.font("small"),
            text_color=theme.PAUSED,
            anchor="w",
            justify="left",
            wraplength=900,
        )
        self.live_notice.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        card = Card(main)
        card.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(2, weight=1)
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        head.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            head,
            text="Live transcript",
            font=theme.font("body_bold"),
            text_color=theme.TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")
        self.live_counts = ctk.CTkLabel(
            head,
            text="0 segments · 0 characters",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
        )
        self.live_counts.grid(row=0, column=1, sticky="w", padx=12)
        actions = ctk.CTkFrame(head, fg_color="transparent")
        actions.grid(row=0, column=2, sticky="e")
        quiet_button(actions, "+ Insert test phrase", self._insert_test_phrase).pack(
            side="left", padx=2
        )
        self.timestamps_button = quiet_button(actions, "Timestamps", self._toggle_timestamps)
        self.timestamps_button.pack(side="left", padx=2)
        quiet_button(actions, "Copy", self._copy_live).pack(side="left", padx=2)
        quiet_button(actions, "Clear", self._clear_live).pack(side="left", padx=2)

        ctk.CTkFrame(card, height=1, fg_color=theme.BORDER).grid(
            row=1, column=0, sticky="ew", padx=12
        )
        self.live_scroll = ctk.CTkScrollableFrame(
            card,
            fg_color=theme.SURFACE,
            corner_radius=0,
            scrollbar_button_color=theme.BORDER,
            scrollbar_button_hover_color=theme.TEXT_DIM,
        )
        self.live_scroll.grid(row=2, column=0, sticky="nsew", padx=(8, 4), pady=(4, 10))

        self._refresh_devices()
        self._render_live_rows()
        self._set_telemetry("Status", "Stopped")
        self._refresh_engine_labels()
        self._update_timestamps_button()

    # -- live helpers ---------------------------------------------------
    def _set_telemetry(self, key: str, value: str) -> None:
        label = self.telemetry.get(key)
        if label is not None:
            label.configure(text=value)

    def _set_live_status(self, value: str, colour: str = theme.TEXT_SECONDARY) -> None:
        self._set_telemetry("Status", value)
        label = self.telemetry.get("Status")
        if label is not None:
            label.configure(text_color=colour)

    def _refresh_engine_labels(self) -> None:
        label = describe_engine(self.settings)
        self.topbar.set_engine(label)
        self._set_telemetry("Engine", label)

    def _on_source_change(self, _value: str) -> None:
        self._refresh_devices()

    def _selected_source(self) -> CaptureSource:
        return (
            CaptureSource.SYSTEM
            if self.source_seg.get() == "System audio"
            else CaptureSource.MICROPHONE
        )

    def _refresh_devices(self, *, feedback: bool = False) -> None:
        source = self._selected_source()
        devices = list_microphones() if source is CaptureSource.MICROPHONE else list_loopbacks()
        self._devices = [device.name for device in devices]
        values = self._devices or ["No device found"]
        self.device_menu.configure(values=values)
        preferred = (
            self.settings.input_device
            if source is CaptureSource.MICROPHONE
            else self.settings.loopback_device
        )
        chosen = None
        if preferred:
            chosen = next(
                (name for name in self._devices if preferred.lower() in name.lower()), None
            )
        if chosen is None:
            default = next((device.name for device in devices if device.is_default), None)
            chosen = default or (self._devices[0] if self._devices else "No device found")
        self.device_menu.set(chosen)
        if not devices:
            hint = (
                "No loopback device found. Play something and press Refresh."
                if source is CaptureSource.SYSTEM
                else "No microphone found. Check Windows sound settings."
            )
            self.live_notice.configure(text=hint)
        else:
            self.live_notice.configure(text="")
        if feedback:
            self.refresh_button.configure(text="Updated")
            self.after(1200, lambda: self.refresh_button.configure(text="Refresh"))

    def _on_autotype_change(self) -> None:
        if self.autotype_toggle.get() and not typing_supported():
            self._status("Typing into another app is only supported on Windows.", tone="warn")

    def _lock_capture_controls(self) -> None:
        self.source_seg.configure_state("disabled")
        self.device_menu.configure(state="disabled")
        self.refresh_button.configure(state="disabled")

    def _unlock_capture_controls(self) -> None:
        self.source_seg.configure_state("normal")
        self.device_menu.configure(state="normal")
        self.refresh_button.configure(state="normal")

    def _start_live(self) -> None:
        if self.live is not None or self._pending_session is not None:
            return
        source = self._selected_source()
        device = self.device_menu.get()
        if device in ("", "No device found"):
            self._status("No capture device is available.", tone="error")
            return
        updates: dict[str, object] = {
            "capture_source": source,
            "auto_type_delay_seconds": float(self.delay_stepper.get()),
        }
        if source is CaptureSource.MICROPHONE:
            updates["input_device"] = device
        else:
            updates["loopback_device"] = device
        settings = self.settings.model_copy(update=updates)

        sink = None
        if self.autotype_toggle.get():
            if not typing_supported():
                self._status("Auto-type is only supported on Windows.", tone="warn")
            else:
                sink = typing_sink(char_delay_ms=settings.auto_type_char_delay_ms)

        recording: Path | None = None
        if self._save_recordings:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            recording = settings.recordings_path / f"live-{source.value}-{stamp}.wav"

        session = LiveSession(
            settings,
            self.services.manager,
            on_event=self._queue_live_event,
            sink=sink,
            recording_path=recording,
            language=LANGUAGES.get(self._language_name),
        )
        self._session_source = source
        self._live_segments = []
        self._recording_path = None
        self._render_live_rows()
        self._dismiss_recording()
        self.live_timer.configure(text="00:00")
        self.level_meter.set_level(0.0)
        self.start_button.configure(state="disabled")
        self._lock_capture_controls()
        self.live_notice.configure(text="")

        delay = self.delay_stepper.get() if sink is not None else 0
        self._pending_session = session
        self._set_live_status("Starting…", theme.PAUSED)
        self._countdown(session, delay)

    def _countdown(self, session: LiveSession, remaining: int) -> None:
        if remaining <= 0:
            self._countdown_job = None
            self.live_notice.configure(text="")
            self._launch_session(session)
            return
        self.live_notice.configure(text=f"Click the window to type into — starting in {remaining}…")
        self._set_live_status(f"Starting in {remaining}s", theme.PAUSED)
        self._countdown_job = self.after(1000, lambda: self._countdown(session, remaining - 1))

    def _launch_session(self, session: LiveSession) -> None:
        def work(_job) -> LiveSession:
            session.start()
            return session

        self.runner.submit(
            work,
            name="live-start",
            on_success=self._session_started,
            on_error=self._session_failed,
        )

    def _session_started(self, session: LiveSession) -> None:
        if self._closing:
            return
        self._pending_session = None
        self.live = session
        self.pause_button.configure(state="normal", text="Pause")
        self.stop_button.configure(state="normal")
        self.topbar.set_engine(session.engine_label)
        self._set_telemetry("Engine", session.engine_label)
        self._set_live_status("Listening", theme.LISTENING)
        self._status(f"Listening via {session.engine_label}", tone="ok")
        self._sync_live_placeholder()
        self._tick_timer()

    def _session_failed(self, error: BaseException) -> None:
        if self._closing:
            return
        self._pending_session = None
        self._reset_live_controls()
        self._unlock_capture_controls()
        self._set_live_status("Stopped", theme.TEXT_MUTED)
        message = getattr(error, "user_message", None) or str(error)
        self._status(message, tone="error")
        self.live_notice.configure(text=message)

    def _queue_live_event(self, event: LiveEvent) -> None:
        self.runner.post(lambda: self._handle_live_event(event))

    def _handle_live_event(self, event: LiveEvent) -> None:
        if self._closing:
            return
        if event.kind == "level":
            self.level_meter.set_level(min(1.0, event.level * 1.8))
        elif event.kind == "transcript":
            for segment in event.segments:
                text = (
                    auto_punctuate(segment.text) if self._auto_punctuation else segment.text.strip()
                )
                if not text:
                    continue
                self._append_live_segment(
                    Segment(
                        start=segment.start,
                        end=segment.end,
                        text=text,
                        speaker=segment.speaker,
                        uncertain=segment.uncertain,
                    )
                )
            if event.backlog > 5:
                self._status(f"Transcribing… backlog {event.backlog:.0f}s", tone="warn")
        elif event.kind == "warning":
            self._status(event.detail, tone="warn")
            self.live_notice.configure(text=event.detail)
        elif event.kind == "error":
            self._status(event.detail, tone="error")
            self.live_notice.configure(text=event.detail)
            self._pending_session = None
            self.live = None
            self._reset_live_controls()
            self._unlock_capture_controls()
            self._set_live_status("Stopped", theme.TEXT_MUTED)
            self._sync_live_placeholder()
        elif event.kind == "state":
            if event.detail.startswith("recording saved"):
                _, _, raw_path = event.detail.partition(": ")
                if raw_path:
                    self._recording_path = Path(raw_path)
                    self._show_recording_strip(self._recording_path)
        elif event.kind == "started":
            self.live_notice.configure(text=event.detail)
        elif event.kind == "stopped":
            self._on_live_stopped(event)

    def _on_live_stopped(self, event: LiveEvent) -> None:
        if self._closing:
            return
        session = self.live
        recording = self._recording_path
        if session is not None and session.recording_path is not None:
            recording = session.recording_path
            self._recording_path = recording
        self.live = None
        self._reset_live_controls()
        self._unlock_capture_controls()
        self.level_meter.set_level(0.0)
        self._set_live_status("Stopped", theme.TEXT_MUTED)
        self._sync_live_placeholder()

        if not self._live_segments:
            self._status(
                "Stopped without any speech. The selected device delivered no recognisable audio.",
                tone="warn",
            )
            return

        source = (
            "live-system" if self._session_source is CaptureSource.SYSTEM else "live-microphone"
        )
        title = (
            recording.stem
            if recording is not None
            else f"Live session {datetime.now():%Y-%m-%d %H:%M}"
        )
        result = TranscriptResult.from_segments(
            list(self._live_segments),
            provider=self._live_provider(),
            audio_duration=event.elapsed or None,
        )
        transcript_id = self._persist_result(
            result, source=source, audio_path=recording, title=title
        )
        self._set_current_transcript(
            result,
            title,
            transcript_id=transcript_id,
            audio_path=recording,
        )
        if recording is not None:
            self._show_recording_strip(recording)
        self._status(f"Stopped. {event.detail}", tone="ok")

    def _reset_live_controls(self) -> None:
        self.start_button.configure(state="normal")
        self.pause_button.configure(state="disabled", text="Pause")
        self.stop_button.configure(state="disabled")

    def _toggle_pause(self) -> None:
        if self.live is None:
            return
        if self.live.state is LiveState.PAUSED:
            self.live.resume()
            self.pause_button.configure(text="Pause")
            self._set_live_status("Listening", theme.LISTENING)
            self._status("Resumed.", tone="ok")
        else:
            self.live.pause()
            self.pause_button.configure(text="Resume")
            self._set_live_status("Paused", theme.PAUSED)
            self._status("Paused (audio is not recorded while paused).", tone="warn")
        self._sync_live_placeholder()

    def _stop_live(self) -> None:
        if self._countdown_job is not None:
            self.after_cancel(self._countdown_job)
            self._countdown_job = None
        if self._pending_session is not None:
            self._pending_session = None
            self._reset_live_controls()
            self._unlock_capture_controls()
            self.live_notice.configure(text="")
            self._set_live_status("Stopped", theme.TEXT_MUTED)
            self._status("Cancelled before starting.")
            return
        session = self.live
        if session is None:
            return
        self.stop_button.configure(state="disabled")
        self._set_live_status("Finishing…", theme.PAUSED)
        self._status("Finishing the last window…", tone="warn")
        self.runner.submit_task(
            lambda _token: session.stop(),
            name="live-stop",
            on_success=lambda _value: None,
            on_error=lambda error: self._status(str(error), tone="error"),
        )

    def _tick_timer(self) -> None:
        if self.live is None:
            return
        elapsed = int(self.live.stats.elapsed)
        clock = format_clock(elapsed)
        self.live_timer.configure(text=clock)
        self._set_telemetry("Elapsed", clock)
        self.after(500, self._tick_timer)

    def _build_live_intro(self) -> None:
        self._live_intro = ctk.CTkFrame(self.live_scroll, fg_color="transparent")
        self._live_intro.pack(fill="x", padx=14, pady=18)
        for line in (
            "Live transcript appears here.",
            "• Microphone: meetings, dictation, voice notes.",
            "• System audio: talks, videos and websites playing on this computer.",
            "• With auto-type on, finalized text is typed into the window you focus.",
        ):
            ctk.CTkLabel(
                self._live_intro,
                text=line,
                font=theme.font("mono_small"),
                text_color=theme.TEXT_MUTED,
                anchor="w",
                justify="left",
                wraplength=760,
            ).pack(anchor="w", pady=2)

    def _render_live_rows(self) -> None:
        if not hasattr(self, "live_scroll"):
            return
        self._live_rendering = True
        for child in self.live_scroll.winfo_children():
            child.destroy()
        self._live_rows = []
        self._live_intro = None
        self._live_placeholder = None
        if not self._live_segments:
            self._build_live_intro()
        else:
            for index in range(len(self._live_segments)):
                self._add_live_row(index)
        self._live_rendering = False
        self._update_live_meta()
        self._sync_live_placeholder()

    def _add_live_row(self, index: int) -> None:
        segment = self._live_segments[index]
        row = SegmentRow(
            self.live_scroll,
            index,
            segment.text,
            segment.start,
            on_commit=self._commit_live_row,
            on_split=self._split_live_row,
            show_time=self._show_live_timestamps,
        )
        if getattr(self, "_live_placeholder", None) is not None:
            row.pack(fill="x", padx=6, pady=1, before=self._live_placeholder)
        else:
            row.pack(fill="x", padx=6, pady=1)
        self._live_rows.append(row)

    def _append_live_segment(self, segment: Segment) -> None:
        self._live_segments.append(segment)
        if getattr(self, "_live_intro", None) is not None:
            self._live_intro.destroy()
            self._live_intro = None
        self._add_live_row(len(self._live_segments) - 1)
        self._update_live_meta()
        self._sync_live_placeholder()
        self._scroll_live_to_bottom()

    def _sync_live_placeholder(self) -> None:
        if not hasattr(self, "live_scroll"):
            return
        placeholder = getattr(self, "_live_placeholder", None)
        if placeholder is not None:
            placeholder.destroy()
            self._live_placeholder = None
        if self.live is None and self._pending_session is None:
            return
        if self.live is not None and self.live.state is LiveState.PAUSED:
            text = "Paused — resume to keep transcribing."
        elif self.live is not None:
            text = "Listening…"
        else:
            return
        self._live_placeholder = ctk.CTkLabel(
            self.live_scroll,
            text=text,
            font=theme.font("mono_small"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self._live_placeholder.pack(fill="x", padx=14, pady=(8, 12))

    def _scroll_live_to_bottom(self) -> None:
        try:
            canvas = getattr(self.live_scroll, "_parent_canvas", None)
        except Exception:  # pragma: no cover - defensive
            return
        if canvas is not None:
            canvas.after(10, lambda: canvas.yview_moveto(1.0))

    def _commit_live_row(self, index: int, text: str) -> None:
        if self._live_rendering or index < 0 or index >= len(self._live_segments):
            return
        self._live_segments[index] = self._live_segments[index].model_copy(update={"text": text})
        self._update_live_meta()

    def _split_live_row(self, index: int, before: str, after: str) -> None:
        """Enter in a live line starts a new line below, so speakers stay separated."""
        if self._live_rendering or not 0 <= index < len(self._live_segments):
            return
        current = self._live_segments[index]
        self._live_segments[index] = current.model_copy(update={"text": before})
        start = current.end
        self._live_segments.insert(index + 1, Segment(start=start, end=start + 2.0, text=after))
        self._render_live_rows()
        self._focus_live_row(index + 1)

    def _focus_live_row(self, index: int) -> None:
        if 0 <= index < len(self._live_rows):
            row = self._live_rows[index]
            row.entry.focus_set()
            row.entry.icursor(0)

    def _live_text(self) -> str:
        return " ".join(segment.text for segment in self._live_segments if segment.text).strip()

    def _update_live_meta(self) -> None:
        text = self._live_text()
        self.live_counts.configure(
            text=f"{len(self._live_segments)} segments · {len(text)} characters"
        )
        self._set_telemetry("Segments", str(len(self._live_segments)))
        self._set_telemetry("Characters", str(len(text)))
        self._refresh_export_state()

    def _toggle_timestamps(self) -> None:
        self._set_show_live_timestamps(not self._show_live_timestamps)

    def _set_show_live_timestamps(self, value: bool) -> None:
        self._show_live_timestamps = bool(value)
        self._update_timestamps_button()
        for row in self._live_rows:
            row.set_time_visible(self._show_live_timestamps)
        if hasattr(self, "timestamps_toggle"):
            self.timestamps_toggle.set(self._show_live_timestamps)

    def _update_timestamps_button(self) -> None:
        if not hasattr(self, "timestamps_button"):
            return
        self.timestamps_button.configure(
            text_color=theme.ACCENT if self._show_live_timestamps else theme.TEXT_MUTED
        )

    def _insert_test_phrase(self) -> None:
        start = self._live_segments[-1].end if self._live_segments else 0.0
        segment = Segment(
            start=start,
            end=start + 3.0,
            text="This is a sample transcript line.",
        )
        self._live_segments.append(segment)
        if getattr(self, "_live_intro", None) is not None:
            self._live_intro.destroy()
            self._live_intro = None
        self._add_live_row(len(self._live_segments) - 1)
        self._update_live_meta()
        self._scroll_live_to_bottom()

    def _copy_live(self) -> None:
        text = self._live_text()
        if not text:
            self._status("There is nothing to copy yet.", tone="warn")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._status("Copied the live transcript.", tone="ok")

    def _clear_live(self) -> None:
        self._live_segments = []
        self._render_live_rows()
        self._status("Cleared the live transcript.")

    def _show_recording_strip(self, path: Path) -> None:
        self.recording_label.configure(text=f"Saved recording · {path}")
        self.recording_strip.grid()

    def _dismiss_recording(self) -> None:
        self.recording_strip.grid_remove()

    def _copy_recording_path(self) -> None:
        if self._recording_path is None:
            return
        self.clipboard_clear()
        self.clipboard_append(str(self._recording_path))
        self.copy_path_button.configure(text="Copied")
        self.after(1200, lambda: self.copy_path_button.configure(text="Copy path"))

    # ------------------------------------------------------------------ files
    def _build_files_page(self) -> None:
        page = ctk.CTkFrame(self.page_host, fg_color=theme.CANVAS, corner_radius=0)
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(0, weight=1)
        self._page_files = page

        content = ctk.CTkFrame(page, fg_color="transparent")
        content.grid(row=0, column=0, sticky="nsew", padx=56, pady=(30, 24))
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(3, weight=1)

        head = ctk.CTkFrame(content, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew")
        head.grid_columnconfigure(0, weight=1)
        titles = ctk.CTkFrame(head, fg_color="transparent")
        titles.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            titles,
            text="Files & documents",
            font=theme.font("display"),
            text_color=theme.TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            titles,
            text=(
                "Transcribe audio or video, or open a DOCX, PDF or spreadsheet in the playground."
            ),
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w", pady=(4, 0))
        controls = ctk.CTkFrame(head, fg_color="transparent")
        controls.grid(row=0, column=1, sticky="e")
        self.queue_engine = Segmented(
            controls, ["Auto", "Local", "Cloud"], command=self._on_engine_choice
        )
        self.queue_engine.pack(side="left", padx=(0, 10))
        primary_button(controls, "Select audio files", self._choose_files, height=32).pack(
            side="left"
        )
        self.transcribe_queue_button = outline_button(
            controls, "Transcribe queue", self._start_queue, state="disabled"
        )
        self.transcribe_queue_button.pack(side="left", padx=(8, 0))
        self.queue_cancel_button = quiet_button(
            controls, "Cancel", self._cancel_queue, state="disabled"
        )
        self.queue_cancel_button.pack(side="left", padx=(4, 0))

        self.dropzone = DropZone(
            content,
            title="Drop audio or documents here or click to browse",
            subtitle=(
                "Audio and video (WAV, MP3, FLAC…) · documents (DOCX, PDF, XLSX, CSV, TXT, MD)"
            ),
            command=self._choose_files,
        )
        self.dropzone.grid(row=1, column=0, sticky="ew", pady=(22, 18))
        register_drop(self.dropzone, self._add_files)

        queue_head = ctk.CTkFrame(content, fg_color="transparent")
        queue_head.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        queue_head.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            queue_head,
            text="Queue",
            font=theme.font("body_bold"),
            text_color=theme.TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.queue_count = ctk.CTkLabel(
            queue_head,
            text="0 files",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
        )
        self.queue_count.grid(row=0, column=1, sticky="w", padx=8)

        table = Card(content)
        table.grid(row=3, column=0, sticky="nsew")
        table.grid_columnconfigure(0, weight=1)
        table.grid_rowconfigure(1, weight=1)
        header = ctk.CTkFrame(table, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        header.grid_columnconfigure(0, weight=1)
        header.grid_columnconfigure(1, minsize=84)
        header.grid_columnconfigure(2, minsize=84)
        header.grid_columnconfigure(3, minsize=200)
        header.grid_columnconfigure(4, minsize=110)
        for column, text in enumerate(("File", "Duration", "Size", "Status", "Actions")):
            ctk.CTkLabel(
                header,
                text=text,
                font=theme.font("small_bold"),
                text_color=theme.TEXT_MUTED,
                anchor="w",
            ).grid(row=0, column=column, sticky="w", padx=2)
        self.queue_scroll = ctk.CTkScrollableFrame(
            table,
            fg_color=theme.SURFACE,
            corner_radius=0,
            scrollbar_button_color=theme.BORDER,
            scrollbar_button_hover_color=theme.TEXT_DIM,
        )
        self.queue_scroll.grid(row=1, column=0, sticky="nsew", padx=2, pady=(0, 8))
        self.queue_empty = ctk.CTkLabel(
            self.queue_scroll,
            text="No files queued yet.",
            font=theme.font("small"),
            text_color=theme.TEXT_DIM,
        )
        self.queue_empty.pack(pady=24)

        self.queue_notice = ctk.CTkLabel(
            content,
            text="",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
            justify="left",
            wraplength=900,
        )
        self.queue_notice.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self._update_queue_state()

    def _on_engine_choice(self, choice: str) -> None:
        self._engine_choice = choice

    def _choose_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select audio or document files", filetypes=FILE_FILETYPES
        )
        if paths:
            self._add_files(list(paths))

    def _add_files(self, paths: list[str]) -> None:
        existing = {item.path.resolve() for item in self._queue}
        failed: list[str] = []
        added = 0
        for raw in paths:
            path = Path(raw)
            try:
                path = path.resolve()
            except OSError:  # pragma: no cover - defensive
                pass
            if path in existing or not path.is_file():
                continue
            try:
                raw_size_mb = path.stat().st_size / (1024 * 1024)
            except OSError:
                raw_size_mb = 0.0
            if document_kind(path) is not None:
                item = QueueItem(path=path, size_mb=raw_size_mb, kind="document")
                self._queue.append(item)
                existing.add(path)
                added += 1
                self._build_queue_row(item)
                self._extract_document(item)
                continue
            try:
                info = probe_audio(path)
                duration, size_mb = info.duration_seconds, info.size_mb
            except Exception as exc:  # noqa: BLE001 - a bad file must not break the queue
                duration = 0.0
                size_mb = raw_size_mb
                failed.append(f"{path.name}: {getattr(exc, 'user_message', None) or exc}")
            item = QueueItem(path=path, duration=duration, size_mb=size_mb)
            self._queue.append(item)
            existing.add(path)
            added += 1
            self._build_queue_row(item)
        if added:
            self._status(f"Added {added} file(s) to the queue.")
        if failed:
            self.queue_notice.configure(text="; ".join(failed[:3]), text_color=theme.PAUSED)
        self._update_queue_state()

    def _extract_document(self, item: QueueItem) -> None:
        """Read a document on a worker thread, then open it in the playground."""
        item.status = "Reading…"
        if item.row is not None:
            item.row.refresh()

        def work(_job) -> str:
            return extract_document_text(item.path)

        self.runner.submit(
            work,
            name="document-read",
            on_success=lambda text, entry=item: self._document_ready(entry, text),
            on_error=lambda error, entry=item: self._document_failed(entry, error),
        )

    def _document_ready(self, item: QueueItem, text: str) -> None:
        if self._closing:
            return
        item.document_text = text
        item.status = "Ready"
        if item.row is not None:
            item.row.refresh()
        self.queue_notice.configure(
            text=(
                f"{item.path.name}: {len(text)} characters opened in the playground."
                " Edit it, then export or type it."
            ),
            text_color=theme.TEXT_MUTED,
        )
        self._load_playground(text, item.path.stem)
        self._status(f"Loaded {item.path.name} into the playground.", tone="ok")
        self._update_queue_state()

    def _document_failed(self, item: QueueItem, error: BaseException) -> None:
        if self._closing:
            return
        message = getattr(error, "user_message", None) or str(error)
        item.error = message
        item.status = "Failed"
        if item.row is not None:
            item.row.refresh()
        self.queue_notice.configure(text=f"{item.path.name}: {message}", text_color=theme.DANGER)
        self._status(message, tone="error")
        self._update_queue_state()

    def _build_queue_row(self, item: QueueItem) -> None:
        if self.queue_empty.winfo_manager():
            self.queue_empty.pack_forget()
        item.row = QueueRow(
            self.queue_scroll,
            item,
            on_open=self._open_queue_item,
            on_remove=self._remove_queue_item,
        )
        item.row.pack(fill="x")

    def _update_queue_state(self) -> None:
        if not hasattr(self, "queue_count"):
            return
        self.queue_count.configure(text=f"{len(self._queue)} files")
        if self._queue:
            self.queue_empty.pack_forget()
        else:
            self.queue_empty.pack(pady=24)
        pending = any(
            item.kind == "audio" and item.status in ("Queued", "Failed", "Cancelled")
            for item in self._queue
        )
        self.transcribe_queue_button.configure(
            state="normal" if pending and not self._queue_running else "disabled"
        )
        self.queue_cancel_button.configure(state="normal" if self._queue_running else "disabled")

    def _queue_manager_for_choice(self) -> TranscriptionManager:
        if self._engine_choice == "Local":
            return TranscriptionManager(
                self.settings.model_copy(update={"transcription_mode": TranscriptionMode.LOCAL})
            )
        if self._engine_choice == "Cloud":
            return TranscriptionManager(
                self.settings.model_copy(
                    update={
                        "transcription_mode": TranscriptionMode.CLOUD,
                        "cloud_consent": True,
                    }
                )
            )
        return self.services.manager

    def _start_queue(self) -> None:
        if self._queue_running:
            return
        for item in self._queue:
            if item.kind == "audio" and item.status in ("Failed", "Cancelled"):
                item.status = "Queued"
                item.progress = 0.0
                item.error = ""
                if item.row is not None:
                    item.row.refresh()
        if not any(item.kind == "audio" and item.status == "Queued" for item in self._queue):
            self._status("Nothing queued to transcribe.", tone="warn")
            return
        self._queue_running = True
        self.queue_notice.configure(text="")
        self._queue_manager = self._queue_manager_for_choice()
        self._update_queue_state()
        self._run_next_queue()

    def _run_next_queue(self) -> None:
        if not self._queue_running:
            return
        item = next(
            (entry for entry in self._queue if entry.kind == "audio" and entry.status == "Queued"),
            None,
        )
        if item is None:
            self._finish_queue()
            return
        self._active_item = item
        item.status = "Transcribing… 0%"
        if item.row is not None:
            item.row.set_progress(0.0)
        manager = self._queue_manager or self.services.manager
        token = CancelToken()
        self._queue_token = token

        def work(active_token):
            return manager.transcribe_file(
                item.path,
                progress=lambda value: self.runner.post(
                    lambda value=value: self._queue_progress(item, value)
                ),
                cancel=active_token.event,
                language=LANGUAGES.get(self._language_name),
            )

        self._queue_job = self.runner.submit_task(
            work,
            name="file-queue",
            on_success=lambda outcome, entry=item: self._queue_item_done(entry, outcome),
            on_error=lambda error, entry=item: self._queue_item_failed(entry, error),
        )

    def _queue_progress(self, item: QueueItem, value: float) -> None:
        if self._closing or item.row is None:
            return
        item.row.set_progress(value)

    def _queue_item_done(self, item: QueueItem, outcome: object) -> None:
        if self._closing:
            return
        self._queue_job = None
        self._queue_token = None
        self._active_item = None
        result = getattr(outcome, "result", None)
        warnings = list(getattr(outcome, "warnings", []) or [])
        if result is None:
            self._queue_item_failed(item, RuntimeError("No transcript was produced."))
            return
        item.result = result
        item.status = "Completed"
        item.progress = 1.0
        item.transcript_id = self._persist_result(
            result,
            source="file",
            audio_path=item.path,
            title=item.path.stem,
            set_current=False,
        )
        if item.row is not None:
            item.row.refresh()
        elapsed = getattr(outcome, "elapsed_seconds", 0.0)
        note = f"{item.path.name}: {len(result.text)} characters · {elapsed:.1f}s"
        if warnings:
            note += f" · {warnings[0]}"
        self.queue_notice.configure(text=note, text_color=theme.TEXT_MUTED)
        self._status(f"Transcribed {item.path.name}.", tone="ok")
        self._update_queue_state()
        if not self._queue_running:
            self._finish_queue(cancelled=True)
            return
        self._run_next_queue()

    def _queue_item_failed(self, item: QueueItem, error: BaseException) -> None:
        if self._closing:
            return
        token = self._queue_token
        cancelled = bool(token and token.cancelled) or not self._queue_running
        self._queue_job = None
        self._queue_token = None
        self._active_item = None
        message = getattr(error, "user_message", None) or str(error)
        item.error = message
        item.status = "Cancelled" if cancelled else "Failed"
        if item.row is not None:
            item.row.refresh()
        self.queue_notice.configure(text=f"{item.path.name}: {message}", text_color=theme.DANGER)
        self._status(f"{item.path.name}: {message}", tone="error")
        if cancelled:
            self._queue_running = False
            self._finish_queue(cancelled=True)
            return
        self._run_next_queue()

    def _cancel_queue(self) -> None:
        if self._queue_token is None:
            return
        self._queue_token.cancel()
        self._queue_running = False
        self._status("Cancelling the current file…", tone="warn")

    def _finish_queue(self, *, cancelled: bool = False) -> None:
        self._queue_running = False
        self._active_item = None
        self._queue_job = None
        self._queue_token = None
        manager = self._queue_manager
        self._queue_manager = None
        if manager is not None and manager is not self.services.manager:
            cloud = getattr(manager, "_cloud", None)
            if cloud is not None and hasattr(cloud, "close"):
                try:
                    cloud.close()
                except Exception:  # pragma: no cover - best effort
                    pass
        self._update_queue_state()
        self._status(
            "Queue cancelled." if cancelled else "Queue finished.",
            tone="warn" if cancelled else "ok",
        )

    def _open_queue_item(self, item: QueueItem) -> None:
        if item.document_text is not None:
            self._load_playground(item.document_text, item.path.stem)
            return
        if item.result is None:
            return
        self._set_current_transcript(
            item.result,
            item.path.stem,
            transcript_id=item.transcript_id,
            audio_path=item.path,
        )
        self._show_page("Transcript")

    def _remove_queue_item(self, item: QueueItem) -> None:
        if item is self._active_item:
            if self._queue_token is not None:
                self._queue_token.cancel()
            self._queue_running = False
        if item.row is not None:
            item.row.destroy()
            item.row = None
        if item in self._queue:
            self._queue.remove(item)
        if self.queue_empty.winfo_manager() is None and not self._queue:
            self.queue_empty.pack(pady=24)
        self._update_queue_state()

    # -------------------------------------------------------------- transcript
    def _build_transcript_page(self) -> None:
        page = ctk.CTkFrame(self.page_host, fg_color=theme.CANVAS, corner_radius=0)
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(2, weight=1)
        self._page_transcript = page

        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=48, pady=(28, 6))
        head.grid_columnconfigure(0, weight=1)
        titles = ctk.CTkFrame(head, fg_color="transparent")
        titles.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            titles,
            text="Transcript inspector",
            font=theme.font("display"),
            text_color=theme.TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        self.transcript_meta = ctk.CTkLabel(
            titles,
            text="Nothing loaded yet.",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        )
        self.transcript_meta.pack(anchor="w", pady=(4, 0))

        actions = ctk.CTkFrame(head, fg_color="transparent")
        actions.grid(row=0, column=1, sticky="e")
        quiet_button(actions, "Clean up with LLM", self._clean_current).pack(side="left", padx=2)
        outline_button(actions, "Save", self._save_current, width=58, height=30).pack(
            side="left", padx=2
        )
        quiet_button(actions, "Copy text", self._copy_transcript).pack(side="left", padx=2)
        for label, fmt in (
            (".TXT", ExportFormat.TXT),
            (".SRT", ExportFormat.SRT),
            (".DOCX", ExportFormat.DOCX),
            (".PDF", ExportFormat.PDF),
        ):
            outline_button(
                actions,
                label,
                lambda fmt=fmt: self._export_current(fmt),
                width=58,
                height=30,
            ).pack(side="left", padx=2)
        outline_button(actions, ".JSON", self._export_json, width=58, height=30).pack(
            side="left", padx=2
        )
        outline_button(actions, "Type into app", self._type_playground, width=96, height=30).pack(
            side="left", padx=(10, 0)
        )

        toolbar = ctk.CTkFrame(page, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=48, pady=(10, 10))
        toolbar.grid_columnconfigure(1, weight=1)
        self.transcript_filter = ctk.CTkEntry(
            toolbar,
            placeholder_text="Filter transcript lines...",
            width=320,
            height=32,
            corner_radius=8,
            border_width=0,
            fg_color=theme.INPUT,
            text_color=theme.TEXT_SECONDARY,
            placeholder_text_color=theme.TEXT_DIM,
            font=theme.font("small"),
        )
        self.transcript_filter.grid(row=0, column=0, sticky="w")
        self.transcript_filter.bind("<KeyRelease>", lambda _event: self._render_transcript())
        self.transcript_mode = Segmented(
            toolbar,
            ["Timestamped", "Continuous prose"],
            command=self._set_transcript_mode,
        )
        self.transcript_mode.grid(row=0, column=2, sticky="e")

        card = Card(page)
        card.grid(row=2, column=0, sticky="nsew", padx=48)
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=1)
        self.transcript_scroll = ctk.CTkScrollableFrame(
            card,
            fg_color=theme.SURFACE,
            corner_radius=0,
            scrollbar_button_color=theme.BORDER,
            scrollbar_button_hover_color=theme.TEXT_DIM,
        )
        self.transcript_scroll.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=(10, 10))

        self.playground = ctk.CTkFrame(card, fg_color=theme.SURFACE, corner_radius=0)
        self.playground.grid(row=0, column=0, sticky="nsew", padx=14, pady=(10, 12))
        self.playground.grid_columnconfigure(0, weight=1)
        self.playground.grid_rowconfigure(1, weight=1)
        playground_head = ctk.CTkFrame(self.playground, fg_color="transparent")
        playground_head.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        playground_head.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            playground_head,
            text="Playground",
            font=theme.font("small_bold"),
            text_color=theme.TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(
            playground_head,
            text="Edit freely — Export and Type into app use this text.",
            font=theme.font("small"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        ).grid(row=0, column=1, sticky="w", padx=10)
        ctk.CTkLabel(
            playground_head,
            text="Enter for a new line",
            font=theme.font("tiny"),
            text_color=theme.TEXT_DIM,
            anchor="e",
        ).grid(row=0, column=2, sticky="e")
        self.transcript_prose = ctk.CTkTextbox(
            self.playground,
            fg_color=theme.INPUT,
            border_width=0,
            corner_radius=8,
            font=theme.font("body"),
            text_color=theme.TEXT_SECONDARY,
            wrap="word",
        )
        self.transcript_prose.grid(row=1, column=0, sticky="nsew")
        self.transcript_prose.bind("<KeyRelease>", self._on_prose_edited)
        self.playground.grid_remove()

        self.cleanup_notice = ctk.CTkLabel(
            page,
            text="",
            font=theme.font("small"),
            text_color=theme.PAUSED,
            anchor="w",
            justify="left",
            wraplength=900,
        )
        self.cleanup_notice.grid(row=3, column=0, sticky="ew", padx=48, pady=(8, 18))
        self._cleanup_job = None
        self._set_transcript_mode("Timestamped")

    def _set_current_transcript(
        self,
        result: TranscriptResult,
        title: str,
        *,
        transcript_id: int | None = None,
        audio_path: Path | None = None,
    ) -> None:
        self.current_result = result
        self.current_title = title
        self.current_transcript_id = transcript_id
        self._transcript_audio = audio_path
        self._prose_text = None
        self._transcript_segments = list(result.segments)
        self.transcript_filter.delete(0, "end")
        mode = "Timestamped" if self._transcript_segments else "Continuous prose"
        self._set_transcript_mode(mode)
        self.cleanup_notice.configure(text="")
        self._update_transcript_meta()
        self._refresh_export_state()

    def _load_playground(self, text: str, title: str) -> None:
        """Open extracted document text in the editable playground."""
        result = TranscriptResult(text=text, provider="document")
        self._set_current_transcript(result, title)
        self._set_transcript_mode("Continuous prose")
        self._show_page("Transcript")

    def _set_transcript_mode(self, mode: str) -> None:
        self._transcript_mode = mode
        if hasattr(self, "transcript_mode"):
            self.transcript_mode.set(mode)
        if hasattr(self, "playground"):
            if mode == "Continuous prose":
                self.transcript_scroll.grid_remove()
                self.playground.grid()
            else:
                self.playground.grid_remove()
                self.transcript_scroll.grid()
        self._render_transcript()

    def _render_transcript(self) -> None:
        if not hasattr(self, "transcript_scroll"):
            return
        self._transcript_rendering = True
        for child in self.transcript_scroll.winfo_children():
            child.destroy()
        self._transcript_rows = []
        if self._transcript_mode == "Continuous prose":
            text = self._transcript_text()
            if self.transcript_prose.get("1.0", "end-1c") != text:
                self.transcript_prose.delete("1.0", "end")
                if text:
                    self.transcript_prose.insert("1.0", text)
            self._transcript_rendering = False
            return
        needle = self.transcript_filter.get().strip().lower()
        visible = 0
        for index, segment in enumerate(self._transcript_segments):
            if needle and needle not in segment.text.lower():
                continue
            row = SegmentRow(
                self.transcript_scroll,
                index,
                segment.text,
                segment.start,
                on_commit=self._commit_transcript_row,
                show_time=True,
            )
            row.pack(fill="x", padx=6, pady=1)
            self._transcript_rows.append(row)
            visible += 1
        if visible == 0:
            message = (
                "No lines match this filter."
                if needle and self._transcript_segments
                else "No transcript loaded."
            )
            ctk.CTkLabel(
                self.transcript_scroll,
                text=message,
                font=theme.font("small"),
                text_color=theme.TEXT_DIM,
            ).pack(pady=28)
        self._transcript_rendering = False

    def _commit_transcript_row(self, index: int, text: str) -> None:
        if self._transcript_rendering or index < 0 or index >= len(self._transcript_segments):
            return
        self._transcript_segments[index] = self._transcript_segments[index].model_copy(
            update={"text": text}
        )
        self._prose_text = None
        self.current_result = self._transcript_result()
        self._update_transcript_meta()
        self._refresh_export_state()

    def _on_prose_edited(self, _event: object = None) -> None:
        """Keep the playground text in sync while the user edits it."""
        if self._transcript_rendering or not hasattr(self, "transcript_prose"):
            return
        text = self.transcript_prose.get("1.0", "end-1c")
        if text == self._prose_text:
            return
        self._prose_text = text
        source = self.current_result
        if source is None:
            self.current_result = TranscriptResult(text=text, provider="edited")
        else:
            self.current_result = source.model_copy(update={"text": text})
        self._update_transcript_meta()
        self._refresh_export_state()

    def _transcript_text(self) -> str:
        if self._prose_text is not None:
            return self._prose_text.strip()
        if self._transcript_segments:
            return " ".join(
                segment.text for segment in self._transcript_segments if segment.text
            ).strip()
        if self.current_result is not None:
            return self.current_result.text.strip()
        return ""

    def _transcript_result(self) -> TranscriptResult:
        if self._transcript_segments:
            source = self.current_result
            result = TranscriptResult.from_segments(
                list(self._transcript_segments),
                provider=source.provider if source else "edited",
                model=source.model if source else None,
                language=source.language if source else None,
                audio_duration=source.audio_duration if source else None,
            )
            if self._prose_text is not None:
                result = result.model_copy(update={"text": self._prose_text})
            return result
        if self.current_result is not None:
            return self.current_result
        return TranscriptResult(text="", provider="edited")

    def _transcript_duration(self) -> float:
        if self.current_result is not None and self.current_result.audio_duration:
            return self.current_result.audio_duration
        if self._transcript_segments:
            return self._transcript_segments[-1].end
        return 0.0

    def _update_transcript_meta(self) -> None:
        if not hasattr(self, "transcript_meta"):
            return
        text = self._transcript_text()
        self.transcript_meta.configure(
            text=(
                f"{self.current_title} · {len(self._transcript_segments)} segments · "
                f"{count_words(text)} words · {len(text)} characters · "
                f"{format_clock(self._transcript_duration())}"
            )
        )

    def _copy_transcript(self) -> None:
        text = self._transcript_text()
        if not text:
            self._status("There is nothing to copy.", tone="warn")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._status("Copied the transcript text.", tone="ok")

    def _save_current(self) -> None:
        result = self._transcript_result()
        if not result.text.strip():
            self._status("Nothing to save.", tone="warn")
            return
        self._persist_result(result, source="edited", title=f"Edited · {self.current_title}")
        self._status("Saved to history.", tone="ok")

    def _export_path(self, fmt: ExportFormat) -> Path | None:
        initial = suggested_filename(self.current_title or "transcript", fmt)
        path = filedialog.asksaveasfilename(
            title=f"Export as {fmt.value.upper()}",
            defaultextension=f".{fmt.value}",
            initialdir=str(self.settings.transcripts_path),
            initialfile=initial,
            filetypes=[(f"{fmt.value.upper()} file", f"*.{fmt.value}")],
        )
        return Path(path) if path else None

    def _export_current(self, fmt: ExportFormat) -> None:
        result = self._transcript_result()
        if not result.text.strip():
            self._status("Nothing to export.", tone="warn")
            return
        if fmt is ExportFormat.SRT and not result.srt_ready:
            messagebox.showinfo(
                "No timestamps",
                "This transcript has no timed segments, so it cannot be exported as SRT.\n"
                "TXT, DOCX and JSON are available.",
            )
            return
        target = self._export_path(fmt)
        if target is None:
            return
        if fmt is ExportFormat.TXT:
            if self._prose_text is not None:
                body = self._prose_text.strip()
            else:
                lines = [segment.text for segment in self._transcript_segments if segment.text]
                body = "\n".join(lines) if lines else result.text
            suffix = "\n" if body and not body.endswith("\n") else ""
            target.write_text(body + suffix, "utf-8")
        else:
            try:
                export_transcript(result, target, fmt=fmt, title=target.stem)
            except Exception as exc:  # noqa: BLE001 - reported to the user
                message = getattr(exc, "user_message", None) or str(exc)
                self._status(message, tone="error")
                return
        self._status(f"Exported to {target.name}", tone="ok")

    def _export_json(self) -> None:
        result = self._transcript_result()
        if not result.text.strip():
            self._status("Nothing to export.", tone="warn")
            return
        initial = suggested_filename(self.current_title or "transcript", ExportFormat.TXT)
        initial = initial[: initial.rfind(".")] + ".json"
        path = filedialog.asksaveasfilename(
            title="Export as JSON",
            defaultextension=".json",
            initialdir=str(self.settings.transcripts_path),
            initialfile=initial,
            filetypes=[("JSON file", "*.json")],
        )
        if not path:
            return
        target = Path(path)
        payload = {
            "title": self.current_title,
            "segments": [
                {
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "text": segment.text,
                    "speaker": segment.speaker,
                }
                for segment in self._transcript_segments
            ],
        }
        try:
            target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
        except OSError as exc:
            self._status(f"Could not write {target.name}: {exc}", tone="error")
            return
        self._status(f"Exported to {target.name}", tone="ok")

    def _type_playground(self) -> None:
        """Type the playground text into whichever window the user focuses."""
        text = self._transcript_text()
        if not text.strip():
            self._status("There is no text to type.", tone="warn")
            return
        if not typing_supported():
            self._status("Typing into the focused app is only supported on Windows.", tone="warn")
            return
        if self._type_job is not None:
            self.after_cancel(self._type_job)
            self._type_job = None
        self._type_countdown(3, text)

    def _type_countdown(self, remaining: int, text: str) -> None:
        if remaining <= 0:
            self._type_job = None
            try:
                sink = typing_sink(char_delay_ms=self.settings.auto_type_char_delay_ms)
            except Exception as exc:  # noqa: BLE001 - reported to the user
                self._status(getattr(exc, "user_message", None) or str(exc), tone="error")
                return

            def work(_job) -> None:
                sink.send(text)

            self.runner.submit(
                work,
                name="type-playground",
                on_success=lambda _value: self._status(
                    "Typed the text into the focused window.", tone="ok"
                ),
                on_error=lambda error: self._status(
                    getattr(error, "user_message", None) or str(error), tone="error"
                ),
            )
            return
        self._status(f"Click the window to type into — starting in {remaining}…", tone="warn")
        self._type_job = self.after(1000, lambda: self._type_countdown(remaining - 1, text))

    def _clean_current(self) -> None:
        text = self._transcript_text()
        if not text:
            self._status("There is nothing to clean up.", tone="warn")
            return
        if self._cleanup_job is not None:
            return
        cleanup = self.services.cleanup
        if not cleanup.available:
            self.cleanup_notice.configure(
                text="Cleanup needs AIT_LLM_BASE_URL, AIT_LLM_MODEL and AIT_LLM_API_KEY."
            )
            return
        self.cleanup_notice.configure(text="Cleaning up…", text_color=theme.TEXT_MUTED)

        def work(_job):
            return cleanup.clean(text)

        self._cleanup_job = self.runner.submit(
            work,
            name="cleanup",
            on_success=self._cleanup_done,
            on_error=self._cleanup_failed,
        )

    def _cleanup_done(self, outcome: object) -> None:
        if self._closing:
            return
        self._cleanup_job = None
        text = getattr(outcome, "text", "")
        warnings = getattr(outcome, "warnings", [])
        changed = getattr(outcome, "changed", False)
        if not text:
            self._status("Cleanup returned no text.", tone="warn")
            return
        previous = self.current_result
        result = TranscriptResult(
            text=text,
            provider=previous.provider if previous else "edited",
            model=previous.model if previous else None,
            language=previous.language if previous else None,
            audio_duration=previous.audio_duration if previous else None,
        )
        self._set_current_transcript(
            result,
            self.current_title,
            transcript_id=self.current_transcript_id,
            audio_path=self._transcript_audio,
        )
        if changed and self.current_transcript_id is not None:
            try:
                self.services.history.update_cleaned(
                    self.current_transcript_id,
                    text,
                    cleanup_mode=str(getattr(outcome, "mode", "clean_verbatim")),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not store cleaned text: %s", exc)
        if warnings:
            self.cleanup_notice.configure(text=warnings[0], text_color=theme.PAUSED)
            self._status("Cleanup finished with warnings — review needed.", tone="warn")
        else:
            self.cleanup_notice.configure(
                text="Cleanup changed nothing that needs review." if not changed else "",
                text_color=theme.TEXT_MUTED,
            )
            self._status("Cleanup finished.", tone="ok")

    def _cleanup_failed(self, error: BaseException) -> None:
        if self._closing:
            return
        self._cleanup_job = None
        message = getattr(error, "user_message", None) or str(error)
        self.cleanup_notice.configure(text=message, text_color=theme.DANGER)
        self._status(message, tone="error")

    # ---------------------------------------------------------------- history
    def _build_history_page(self) -> None:
        page = ctk.CTkFrame(self.page_host, fg_color=theme.CANVAS, corner_radius=0)
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(3, weight=1)
        self._page_history = page

        head = ctk.CTkFrame(page, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=56, pady=(28, 6))
        ctk.CTkLabel(
            head,
            text="Session history",
            font=theme.font("display"),
            text_color=theme.TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            head,
            text="Review past recordings and reload any transcript into the workspace.",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w", pady=(4, 0))

        toolbar = ctk.CTkFrame(page, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", padx=56, pady=(14, 8))
        toolbar.grid_columnconfigure(1, weight=1)
        self.history_search = ctk.CTkEntry(
            toolbar,
            placeholder_text="Search recordings or phrases...",
            width=380,
            height=32,
            corner_radius=8,
            border_width=0,
            fg_color=theme.INPUT,
            text_color=theme.TEXT_SECONDARY,
            placeholder_text_color=theme.TEXT_DIM,
            font=theme.font("small"),
        )
        self.history_search.grid(row=0, column=0, sticky="w")
        self.history_search.bind("<KeyRelease>", self._on_history_search)
        self.history_filter = Segmented(
            toolbar,
            ["All", "Microphone", "System audio"],
            command=lambda _value: self._refresh_history(),
        )
        self.history_filter.grid(row=0, column=3, sticky="e")
        self.history_info = ctk.CTkLabel(
            page,
            text="",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        )
        self.history_info.grid(row=2, column=0, sticky="ew", padx=56, pady=(0, 6))

        table = Card(page)
        table.grid(row=3, column=0, sticky="nsew", padx=56)
        table.grid_columnconfigure(0, weight=1)
        table.grid_rowconfigure(1, weight=1)
        header = ctk.CTkFrame(table, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        header.grid_columnconfigure(0, weight=1)
        for column, minsize in ((1, 130), (2, 160), (3, 90), (4, 70), (5, 110)):
            header.grid_columnconfigure(column, minsize=minsize)
        for column, text in enumerate(
            ("Recording", "Source", "Recorded", "Duration", "Chars", "Actions")
        ):
            ctk.CTkLabel(
                header,
                text=text,
                font=theme.font("small_bold"),
                text_color=theme.TEXT_MUTED,
                anchor="w",
            ).grid(row=0, column=column, sticky="w", padx=2)
        self.history_scroll = ctk.CTkScrollableFrame(
            table,
            fg_color=theme.SURFACE,
            corner_radius=0,
            scrollbar_button_color=theme.BORDER,
            scrollbar_button_hover_color=theme.TEXT_DIM,
        )
        self.history_scroll.grid(row=1, column=0, sticky="nsew", padx=2, pady=(0, 8))

        footer = ctk.CTkFrame(page, fg_color="transparent")
        footer.grid(row=4, column=0, sticky="ew", padx=56, pady=(10, 20))
        quiet_button(footer, "Refresh", self._refresh_history).pack(side="left")
        quiet_button(footer, "Open data folder", self._open_data_folder).pack(side="left", padx=8)

    def _on_history_search(self, _event: object = None) -> None:
        if self._history_search_job is not None:
            self.after_cancel(self._history_search_job)
        self._history_search_job = self.after(300, self._refresh_history)

    def _refresh_history(self) -> None:
        if not hasattr(self, "history_scroll"):
            return
        self._history_search_job = None
        for child in self.history_scroll.winfo_children():
            child.destroy()
        needle = self.history_search.get().strip() if hasattr(self, "history_search") else ""
        try:
            entries = self.services.history.list(limit=100, search=needle or None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("History read failed: %s", exc)
            self.history_info.configure(text="Could not read the history database.")
            return
        wanted = self.history_filter.get() if hasattr(self, "history_filter") else "All"
        if wanted != "All":
            entries = [
                entry
                for entry in entries
                if history_source_label(entry.source, entry.audio_path) == wanted
            ]
        self.history_info.configure(text=f"{len(entries)} session(s)")
        if not entries:
            ctk.CTkLabel(
                self.history_scroll,
                text="Nothing saved yet.",
                font=theme.font("small"),
                text_color=theme.TEXT_DIM,
            ).pack(pady=28)
            return
        for entry in entries:
            self._build_history_row(entry)

    def _build_history_row(self, entry) -> None:
        row = ctk.CTkFrame(self.history_scroll, fg_color="transparent")
        row.pack(fill="x")
        row.grid_columnconfigure(0, weight=1)
        for column, minsize in ((1, 130), (2, 160), (3, 90), (4, 70), (5, 110)):
            row.grid_columnconfigure(column, minsize=minsize)
        name = Path(entry.audio_path).name if entry.audio_path else entry.title
        ctk.CTkLabel(
            row,
            text=name,
            font=theme.font("mono_small"),
            text_color=theme.TEXT_SECONDARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=(10, 8), pady=12)
        ctk.CTkLabel(
            row,
            text=history_source_label(entry.source, entry.audio_path),
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=1, sticky="w", pady=12)
        ctk.CTkLabel(
            row,
            text=local_timestamp(entry.created_at),
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=2, sticky="w", pady=12)
        ctk.CTkLabel(
            row,
            text=format_clock(entry.duration or 0),
            font=theme.font("mono_small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=3, sticky="w", pady=12)
        ctk.CTkLabel(
            row,
            text=str(len(entry.display_text)),
            font=theme.font("mono_small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).grid(row=0, column=4, sticky="w", pady=12)
        actions = ctk.CTkFrame(row, fg_color="transparent")
        actions.grid(row=0, column=5, sticky="e", padx=(4, 10), pady=8)
        quiet_button(actions, "Load", lambda entry=entry: self._load_history(entry.id)).pack(
            side="left", padx=(0, 2)
        )
        quiet_button(
            actions,
            "✕",
            lambda entry=entry: self._delete_history(entry.id),
            width=26,
        ).pack(side="left")
        ctk.CTkFrame(row, height=1, fg_color=theme.BORDER).grid(
            row=1, column=0, columnspan=6, sticky="ew", padx=10
        )

    def _load_history(self, transcript_id: int) -> None:
        entry = self.services.history.get(transcript_id)
        if entry is None:
            self._status("That transcript is gone.", tone="warn")
            self._refresh_history()
            return
        result = entry.as_result()
        self._set_current_transcript(
            result,
            entry.title,
            transcript_id=entry.id,
            audio_path=Path(entry.audio_path) if entry.audio_path else None,
        )
        self._live_segments = list(entry.segments)
        self._render_live_rows()
        self._recording_path = Path(entry.audio_path) if entry.audio_path else None
        if self._recording_path is not None:
            self._show_recording_strip(self._recording_path)
        else:
            self._dismiss_recording()
        self._status(f"Loaded “{entry.title}” into the workspace.", tone="ok")
        self._show_page("Live")

    def _delete_history(self, transcript_id: int) -> None:
        if not messagebox.askyesno("Delete transcript", "Delete the selected transcript?"):
            return
        try:
            self.services.history.delete(transcript_id)
        except Exception as exc:  # noqa: BLE001
            self._status(f"Could not delete: {exc}", tone="error")
            return
        if self.current_transcript_id == transcript_id:
            self.current_transcript_id = None
        self._refresh_history()
        self._status("Deleted.", tone="ok")

    def _open_data_folder(self) -> None:
        path = str(self.settings.data_dir)
        try:
            if hasattr(os, "startfile"):
                os.startfile(path)  # type: ignore[attr-defined]
            else:  # pragma: no cover - non-Windows
                self._status(f"Data folder: {path}")
        except Exception as exc:  # noqa: BLE001
            self._status(f"Could not open {path}: {exc}", tone="error")

    # --------------------------------------------------------------- settings
    def _build_settings_page(self) -> None:
        page = ctk.CTkScrollableFrame(
            self.page_host,
            fg_color=theme.CANVAS,
            corner_radius=0,
            scrollbar_button_color=theme.BORDER,
            scrollbar_button_hover_color=theme.TEXT_DIM,
        )
        page.grid(row=0, column=0, sticky="nsew")
        self._page_settings = page
        content = ctk.CTkFrame(page, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=56, pady=(28, 40))
        ctk.CTkLabel(
            content,
            text="Settings",
            font=theme.font("display"),
            text_color=theme.TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            content,
            text="Configure local inference, recognition and recording storage.",
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w", pady=(4, 26))

        # local model ---------------------------------------------------
        controls = self._settings_section(
            content, "Local model", "Runs offline on CPU or GPU without uploading audio."
        )
        cards = ctk.CTkFrame(controls, fg_color="transparent")
        cards.pack(fill="x")
        cards.grid_columnconfigure((0, 1), weight=1)
        self.model_cards: dict[LocalModelSize, ctk.CTkFrame] = {}
        for index, (size, label, note) in enumerate(MODEL_CARDS):
            card = ctk.CTkFrame(
                cards,
                fg_color=theme.INPUT,
                corner_radius=10,
                border_width=1,
                border_color=theme.BORDER,
            )
            card.grid(
                row=index // 2,
                column=index % 2,
                sticky="ew",
                padx=(0, 6) if index % 2 == 0 else (6, 0),
                pady=4,
            )
            title = ctk.CTkLabel(
                card,
                text=label,
                font=theme.font("body_bold"),
                text_color=theme.TEXT_PRIMARY,
                anchor="w",
            )
            title.pack(fill="x", padx=12, pady=(10, 2))
            subtitle = ctk.CTkLabel(
                card,
                text=note,
                font=theme.font("small"),
                text_color=theme.TEXT_MUTED,
                anchor="w",
            )
            subtitle.pack(fill="x", padx=12, pady=(0, 10))
            for widget in (card, title, subtitle):
                widget.bind("<Button-1>", lambda _event, chosen=size: self._select_model(chosen))
            self.model_cards[size] = card
        self._style_model_cards()
        self._settings_divider(content)

        # recognition ---------------------------------------------------
        controls = self._settings_section(
            content,
            "Recognition",
            "Language detection, punctuation and silence trimming.",
        )
        self._field_label(controls, "Spoken language")
        self.language_menu = ctk.CTkOptionMenu(
            controls,
            values=list(LANGUAGES),
            height=34,
            corner_radius=8,
            fg_color=theme.INPUT,
            button_color=theme.INPUT,
            button_hover_color=theme.INPUT_HOVER,
            text_color=theme.TEXT_SECONDARY,
            dropdown_fg_color=theme.SURFACE,
            dropdown_hover_color=theme.INPUT_HOVER,
            dropdown_text_color=theme.TEXT_SECONDARY,
            font=theme.font("small"),
            dropdown_font=theme.font("small"),
            anchor="w",
            command=self._on_language,
        )
        self.language_menu.set(self._language_name)
        self.language_menu.pack(fill="x", pady=(4, 16))

        self._field_label(controls, "Voice activity sensitivity")
        self.vad_seg = Segmented(controls, ["Low", "Balanced", "High"], command=self._on_vad)
        self.vad_seg.pack(fill="x", pady=(4, 16))
        self.vad_seg.set("Balanced")

        self.punctuation_toggle = ToggleRow(
            controls,
            "Automatic punctuation",
            description="Capitalize and punctuate the start and end of live segments.",
            command=self._on_punctuation,
        )
        self.punctuation_toggle.pack(fill="x", pady=(0, 14))
        self.punctuation_toggle.set(self._auto_punctuation)

        self.timestamps_toggle = ToggleRow(
            controls,
            "Show timestamps in Live view",
            description="Display tabular timecodes beside each captured line.",
            command=lambda: self._set_show_live_timestamps(self.timestamps_toggle.get()),
        )
        self.timestamps_toggle.pack(fill="x", pady=(0, 6))
        self.timestamps_toggle.set(self._show_live_timestamps)
        self._settings_divider(content)

        # recordings ----------------------------------------------------
        controls = self._settings_section(
            content,
            "Recordings storage",
            "Archive raw audio clips alongside generated transcripts.",
        )
        self.save_recordings_toggle = ToggleRow(
            controls,
            "Save audio recordings",
            description="Write a local recording file when Stop is pressed.",
            command=self._on_save_recordings,
        )
        self.save_recordings_toggle.pack(fill="x", pady=(0, 14))
        self.save_recordings_toggle.set(self._save_recordings)

        self._field_label(controls, "Output folder")
        self.output_folder = ctk.CTkEntry(
            controls,
            height=32,
            corner_radius=8,
            border_width=0,
            fg_color=theme.INPUT,
            text_color=theme.TEXT_SECONDARY,
            font=theme.font("small"),
        )
        self.output_folder.insert(0, str(self._output_dir))
        self.output_folder.pack(fill="x", pady=(4, 16))
        self.output_folder.bind("<Return>", lambda _event: self._on_output_folder())
        self.output_folder.bind("<FocusOut>", lambda _event: self._on_output_folder())

        self._field_label(controls, "Audio container")
        self.container_menu = ctk.CTkOptionMenu(
            controls,
            values=list(CONTAINERS),
            height=34,
            corner_radius=8,
            fg_color=theme.INPUT,
            button_color=theme.INPUT,
            button_hover_color=theme.INPUT_HOVER,
            text_color=theme.TEXT_SECONDARY,
            dropdown_fg_color=theme.SURFACE,
            dropdown_hover_color=theme.INPUT_HOVER,
            dropdown_text_color=theme.TEXT_SECONDARY,
            font=theme.font("small"),
            dropdown_font=theme.font("small"),
            anchor="w",
            command=self._on_container,
        )
        self.container_menu.set(CONTAINERS[0])
        self.container_menu.pack(fill="x", pady=(4, 4))
        self.container_hint = ctk.CTkLabel(
            controls,
            text="The current recorder writes 16 kHz mono WAV only.",
            font=theme.font("small"),
            text_color=theme.TEXT_DIM,
            anchor="w",
        )
        self.container_hint.pack(fill="x")
        self._settings_divider(content)

        # diagnostics ---------------------------------------------------
        controls = self._settings_section(
            content,
            "Configuration details",
            "Resolved settings, provider availability and warnings.",
        )
        box = Card(controls)
        box.pack(fill="both", expand=True)
        self.settings_box = ctk.CTkTextbox(
            box,
            height=220,
            fg_color="transparent",
            border_width=0,
            font=theme.font("mono_small"),
            text_color=theme.TEXT_MUTED,
            wrap="word",
        )
        self.settings_box.pack(fill="both", expand=True, padx=10, pady=8)
        buttons = ctk.CTkFrame(controls, fg_color="transparent")
        buttons.pack(fill="x", pady=(8, 0))
        quiet_button(buttons, "Open data folder", self._open_data_folder).pack(side="left")
        quiet_button(buttons, "Refresh details", self._fill_settings).pack(side="left", padx=8)
        self._fill_settings()

    def _settings_section(self, parent, title: str, caption: str) -> ctk.CTkFrame:
        section = ctk.CTkFrame(parent, fg_color="transparent")
        section.pack(fill="x", pady=(0, 12))
        section.grid_columnconfigure(0, minsize=280)
        section.grid_columnconfigure(1, weight=1)
        left = ctk.CTkFrame(section, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nw", padx=(0, 32))
        ctk.CTkLabel(
            left,
            text=title,
            font=theme.font("body_bold"),
            text_color=theme.TEXT_SECONDARY,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            left,
            text=caption,
            font=theme.font("small"),
            text_color=theme.TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=250,
        ).pack(anchor="w", pady=(4, 0))
        right = ctk.CTkFrame(section, fg_color="transparent")
        right.grid(row=0, column=1, sticky="ew")
        return right

    def _settings_divider(self, parent) -> None:
        ctk.CTkFrame(parent, height=1, fg_color=theme.BORDER).pack(fill="x", pady=(8, 24))

    @staticmethod
    def _field_label(parent, text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            font=theme.font("small"),
            text_color=theme.TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w")

    def _style_model_cards(self) -> None:
        for size, card in getattr(self, "model_cards", {}).items():
            selected = size is self.settings.local_model_size
            card.configure(border_color=theme.ACCENT if selected else theme.BORDER)

    def _select_model(self, size: LocalModelSize) -> None:
        if self.live is not None or self._pending_session is not None or self._queue_running:
            self._status("Stop the current session before changing the model.", tone="warn")
            return
        self._apply_setting(local_model_size=size)
        self._style_model_cards()
        self._status(f"Local model set to {size.value}.", tone="ok")

    def _on_language(self, choice: str) -> None:
        self._language_name = choice
        self._status(f"Language: {choice}. Applies to the next transcription.")

    def _on_vad(self, choice: str) -> None:
        level = VAD_LEVELS.get(choice)
        if level is None:
            return
        self.settings = self.settings.model_copy(update={"live_silence_db": level})
        self._status(f"Voice activity sensitivity: {choice}.", tone="muted")

    def _on_punctuation(self) -> None:
        self._auto_punctuation = self.punctuation_toggle.get()

    def _on_save_recordings(self) -> None:
        self._save_recordings = self.save_recordings_toggle.get()

    def _on_output_folder(self) -> None:
        raw = self.output_folder.get().strip()
        if not raw:
            self.output_folder.delete(0, "end")
            self.output_folder.insert(0, str(self._output_dir))
            return
        path = Path(raw).expanduser()
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._status(f"Could not use {path}: {exc}", tone="error")
            self.output_folder.delete(0, "end")
            self.output_folder.insert(0, str(self._output_dir))
            return
        if path == self._output_dir:
            return
        self._output_dir = path
        self.settings = self.settings.model_copy(update={"recordings_dir": path})
        self._status(f"Recordings will be saved to {path}.", tone="ok")

    def _on_container(self, choice: str) -> None:
        if not choice.startswith("WAV"):
            self.container_menu.set(CONTAINERS[0])
            self._status("Only WAV is supported by the current recorder.", tone="warn")

    def _apply_setting(self, **updates: object) -> None:
        self.settings = self.settings.model_copy(update=updates)
        if any(
            key in updates for key in ("local_model_size", "local_device", "local_compute_type")
        ):
            old = self.services.manager
            self.services.manager = TranscriptionManager(self.settings)
            cloud = getattr(old, "_cloud", None)
            if cloud is not None and hasattr(cloud, "close"):
                try:
                    cloud.close()
                except Exception:  # pragma: no cover - best effort
                    pass
        self._refresh_engine_labels()
        self._fill_settings()

    def _fill_settings(self) -> None:
        if not hasattr(self, "settings_box"):
            return
        settings = self.settings
        lines = [
            f"Engine        : {describe_engine(settings)}",
            f"Mode          : {settings.transcription_mode.value}",
            f"Local model   : {settings.local_model_size.value} "
            f"({settings.local_device.value}, {settings.local_compute_type})",
            f"Cloud router  : {settings.freellmapi_base_url} "
            f"({'key set' if settings.cloud_configured else 'no key'})",
            f"Cloud consent : {'yes' if settings.cloud_consent else 'no'}",
            f"Cleanup       : {settings.cleanup_mode.value} "
            f"({'LLM ready' if settings.llm_configured else 'no LLM'})",
            f"Chunking      : {settings.chunk_target_seconds:g}s target, "
            f"{settings.chunk_max_upload_mb:g} MB cap",
            f"Live window   : {settings.live_chunk_seconds:g}s, silence "
            f"{settings.live_silence_db:g} dB",
            "",
            "Providers:",
        ]
        for name, (ready, detail) in self.services.manager.provider_status().items():
            lines.append(f"  {'✓' if ready else '✗'} {name}: {detail}")
        lines.extend(
            [
                "",
                "Folders:",
                f"  data        : {settings.data_dir}",
                f"  recordings  : {self._output_dir}",
                f"  transcripts : {settings.transcripts_path}",
                f"  models      : {settings.models_path}",
                f"  history     : {settings.history_db_path}",
                f"  log         : {settings.log_file}",
                "",
                "Warnings:",
            ]
        )
        warnings = settings.startup_warnings()
        if warnings:
            lines.extend(f"  - {warning}" for warning in warnings)
        else:
            lines.append("  none")
        lines.extend(
            [
                "",
                "Interface changes apply to this session; edit .env or the AIT_*",
                "environment variables to keep them after a restart.",
            ]
        )
        self.settings_box.configure(state="normal")
        self.settings_box.delete("1.0", "end")
        self.settings_box.insert("1.0", "\n".join(lines))
        self.settings_box.configure(state="disabled")

    # ------------------------------------------------------------------ close
    def _persist_result(
        self,
        result: TranscriptResult,
        *,
        source: str,
        audio_path: Path | None = None,
        title: str | None = None,
        set_current: bool = True,
    ) -> int | None:
        if not result.text.strip():
            return None
        transcript_id: int | None = None
        try:
            transcript_id = self.services.save_result(
                result, source=source, audio_path=audio_path, title=title
            )
            if set_current:
                self.current_transcript_id = transcript_id
            self._refresh_history()
        except Exception as exc:  # noqa: BLE001 - history must not break the workflow
            logger.warning("Saving to history failed: %s", exc)
            self._status("Could not save to history.", tone="warn")
        return transcript_id

    def _on_close(self) -> None:
        self._closing = True
        if self._countdown_job is not None:
            self.after_cancel(self._countdown_job)
            self._countdown_job = None
        if self._type_job is not None:
            self.after_cancel(self._type_job)
            self._type_job = None
        if self._queue_token is not None:
            self._queue_token.cancel()
        session = self.live
        if session is not None:
            try:
                session.stop()
            except Exception:  # pragma: no cover
                pass
        self.runner.shutdown()
        try:
            self.services.close()
        except Exception:  # pragma: no cover
            pass
        logger.info("Window closed")
        self.destroy()


def run_ui(settings: Settings) -> int:
    """Start the desktop event loop. Blocks until the window is closed."""
    theme.apply_theme()
    app = TranscriberApp(settings)
    app.mainloop()
    return 0
