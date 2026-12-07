"""The desktop application window.

Views are thin: every long operation is submitted to :class:`TaskRunner`, which runs it
on a worker thread and delivers the result back here through ``widget.after``. Nothing
in this module imports a provider, a capture library or SQLite.

The Live tab is the one that matters for meetings and web videos: capture the
microphone or the system's output, transcribe continuously, and optionally type the
words into whichever window has focus (Notepad, a browser, a chat box).
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from ..audio.backends import list_loopbacks, list_microphones
from ..core.config import CaptureSource, Settings, TranscriptionMode
from ..core.logging import get_logger
from ..core.tasks import CancelToken, TaskRunner
from ..export.exporters import ExportFormat, export_transcript, suggested_filename
from ..live.session import LiveEvent, LiveSession, LiveState, describe_engine
from ..output.typewriter import typing_sink, typing_supported
from ..services import ApplicationServices
from ..transcription.schemas import Segment, TranscriptResult

logger = get_logger("ui")

WINDOW_SIZE = "1080x760"
MIN_SIZE = (900, 620)
FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_BODY = ("Segoe UI", 12)
FONT_SMALL = ("Segoe UI", 11)
FONT_MONO = ("Consolas", 12)
ACCENT = ("#0b5fff", "#6f9bff")
MUTED = ("#555555", "#a0a0a0")
WARN = ("#a35200", "#e0a458")
ERROR = ("#b3261e", "#ff8a80")
OK = ("#1a7f37", "#7ee787")

AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.mp4 *.mkv *.webm"),
    ("All files", "*.*"),
]


class TranscriberApp(ctk.CTk):
    """Main window."""

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.services = ApplicationServices.build(settings)
        self.runner = TaskRunner(self)

        self.live: LiveSession | None = None
        self.current_result: TranscriptResult | None = None
        self.current_transcript_id: int | None = None
        self._live_segments: list[Segment] = []
        self._live_text: str = ""
        self._countdown_job: str | None = None
        self._pending_session: LiveSession | None = None
        self._devices: list[str] = []
        self._history_ids: list[int] = []

        self.title(f"{settings.app_name}")
        self.geometry(WINDOW_SIZE)
        self.minsize(*MIN_SIZE)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_header()
        self.tabs = ctk.CTkTabview(self, anchor="w")
        self.tabs.pack(fill="both", expand=True, padx=16, pady=(4, 12))
        self._build_live_tab()
        self._build_files_tab()
        self._build_transcript_tab()
        self._build_history_tab()
        self._build_settings_tab()
        self._refresh_history()
        self._status("Ready.")
        logger.info("Window opened")

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(header, text=self.settings.app_name, font=FONT_TITLE).pack(side="left")
        self.engine_badge = ctk.CTkLabel(
            header,
            text=f"engine: {describe_engine(self.settings)}",
            font=FONT_SMALL,
            text_color=MUTED,
        )
        self.engine_badge.pack(side="left", padx=16)
        self.status_label = ctk.CTkLabel(header, text="", font=FONT_BODY, text_color=MUTED)
        self.status_label.pack(side="right")

    def _status(self, message: str, *, tone: str = "muted") -> None:
        colours = {"muted": MUTED, "ok": OK, "warn": WARN, "error": ERROR}
        self.status_label.configure(text=message, text_color=colours.get(tone, MUTED))

    # -------------------------------------------------------------------- live
    def _build_live_tab(self) -> None:
        tab = self.tabs.add("Live")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(5, weight=1)

        controls = ctk.CTkFrame(tab)
        controls.grid(row=0, column=0, sticky="ew", pady=(8, 6))
        controls.grid_columnconfigure(3, weight=1)

        ctk.CTkLabel(controls, text="Source", font=FONT_BODY).grid(
            row=0, column=0, padx=(10, 6), pady=8
        )
        self.source_seg = ctk.CTkSegmentedButton(
            controls, values=["Microphone", "System audio"], command=self._on_source_change
        )
        self.source_seg.set(
            "System audio" if self.settings.capture_source is CaptureSource.SYSTEM else "Microphone"
        )
        self.source_seg.grid(row=0, column=1, padx=6, pady=8, sticky="w")

        ctk.CTkLabel(controls, text="Device", font=FONT_BODY).grid(row=0, column=2, padx=(16, 6))
        self.device_menu = ctk.CTkOptionMenu(controls, values=["default"], width=320)
        self.device_menu.grid(row=0, column=3, padx=6, pady=8, sticky="ew")
        ctk.CTkButton(controls, text="Refresh", width=80, command=self._refresh_devices).grid(
            row=0, column=4, padx=(6, 10)
        )

        buttons = ctk.CTkFrame(tab, fg_color="transparent")
        buttons.grid(row=1, column=0, sticky="ew")
        self.start_button = ctk.CTkButton(
            buttons, text="Start listening", width=150, command=self._start_live, fg_color=ACCENT
        )
        self.start_button.pack(side="left", pady=4)
        self.pause_button = ctk.CTkButton(
            buttons, text="Pause", width=90, command=self._toggle_pause, state="disabled"
        )
        self.pause_button.pack(side="left", padx=8)
        self.stop_button = ctk.CTkButton(
            buttons, text="Stop", width=90, command=self._stop_live, state="disabled"
        )
        self.stop_button.pack(side="left")

        self.live_level = ctk.CTkProgressBar(buttons, width=180, progress_color=ACCENT)
        self.live_level.set(0.0)
        self.live_level.pack(side="left", padx=16)
        self.live_timer = ctk.CTkLabel(buttons, text="00:00", font=FONT_MONO, text_color=MUTED)
        self.live_timer.pack(side="left")

        options = ctk.CTkFrame(tab)
        options.grid(row=2, column=0, sticky="ew", pady=6)
        options.grid_columnconfigure(4, weight=1)
        self.autotype_switch = ctk.CTkSwitch(
            options, text="Type into the focused app", font=FONT_BODY
        )
        if self.settings.auto_type_enabled:
            self.autotype_switch.select()
        self.autotype_switch.grid(row=0, column=0, padx=10, pady=8, sticky="w")
        ctk.CTkLabel(options, text="Focus delay (s)", font=FONT_SMALL).grid(
            row=0, column=1, padx=(16, 4)
        )
        self.delay_entry = ctk.CTkEntry(options, width=56)
        self.delay_entry.insert(0, f"{int(self.settings.auto_type_delay_seconds)}")
        self.delay_entry.grid(row=0, column=2, padx=4)
        self.autotype_hint = ctk.CTkLabel(
            options,
            text="Start, then click the target window (Notepad, browser…) during the countdown.",
            font=FONT_SMALL,
            text_color=MUTED,
        )
        self.autotype_hint.grid(row=0, column=4, padx=10, sticky="w")

        self.live_notice = ctk.CTkLabel(tab, text="", font=FONT_SMALL, text_color=WARN, anchor="w")
        self.live_notice.grid(row=3, column=0, sticky="ew")

        self.live_text = ctk.CTkTextbox(tab, font=FONT_MONO, wrap="word")
        self.live_text.grid(row=5, column=0, sticky="nsew", pady=(6, 4))
        self.live_text.insert(
            "end",
            "Live transcript appears here.\n\n"
            "• Microphone: meetings, dictation, voice notes.\n"
            "• System audio: talks, videos and websites playing on this computer.\n"
            "• With auto-type on, finalized text is typed into the window you focus.\n",
        )
        self._refresh_devices()

    def _on_source_change(self, choice: str) -> None:
        self._refresh_devices()

    def _refresh_devices(self) -> None:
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
            default = next((d.name for d in devices if d.is_default), None)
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

    def _selected_source(self) -> CaptureSource:
        return (
            CaptureSource.SYSTEM
            if self.source_seg.get() == "System audio"
            else CaptureSource.MICROPHONE
        )

    def _start_live(self) -> None:
        if self.live is not None or self._pending_session is not None:
            return
        source = self._selected_source()
        device = self.device_menu.get()
        if device in ("", "No device found"):
            self._status("No capture device is available.", tone="error")
            return
        updates: dict[str, object] = {"capture_source": source}
        if source is CaptureSource.MICROPHONE:
            updates["input_device"] = device
        else:
            updates["loopback_device"] = device
        settings = self.settings.model_copy(update=updates)

        sink = None
        if self.autotype_switch.get():
            if not typing_supported():
                self._status("Auto-type is only supported on Windows.", tone="warn")
            else:
                sink = typing_sink(char_delay_ms=settings.auto_type_char_delay_ms)

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        recording = settings.recordings_path / f"live-{source.value}-{stamp}.wav"
        session = LiveSession(
            settings,
            self.services.manager,
            on_event=self._queue_live_event,
            sink=sink,
            recording_path=recording,
        )
        self._live_segments = []
        self._live_text = ""
        self.live_text.delete("1.0", "end")
        self.start_button.configure(state="disabled")

        try:
            delay = int(float(self.delay_entry.get()))
        except ValueError:
            delay = int(settings.auto_type_delay_seconds)
        delay = max(0, min(delay, 30)) if sink is not None else 0
        self._pending_session = session
        self._countdown(session, delay)

    def _countdown(self, session: LiveSession, remaining: int) -> None:
        if remaining <= 0:
            self._countdown_job = None
            self.live_notice.configure(text="")
            self._launch_session(session)
            return
        self.live_notice.configure(text=f"Click the window to type into — starting in {remaining}…")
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
        self._pending_session = None
        self.live = session
        self.pause_button.configure(state="normal", text="Pause")
        self.stop_button.configure(state="normal")
        self.engine_badge.configure(text=f"engine: {session.engine_label}")
        self._status(f"Listening via {session.engine_label}", tone="ok")
        self._tick_timer()

    def _session_failed(self, error: BaseException) -> None:
        self._pending_session = None
        self.start_button.configure(state="normal")
        message = getattr(error, "user_message", None) or str(error)
        self._status(message, tone="error")
        self.live_notice.configure(text=message)

    def _queue_live_event(self, event: LiveEvent) -> None:
        self.runner.post(lambda: self._handle_live_event(event))

    def _handle_live_event(self, event: LiveEvent) -> None:
        if event.kind == "level":
            self.live_level.set(min(1.0, event.level * 1.8))
        elif event.kind == "transcript":
            self._live_text = (self._live_text + " " + event.text).strip()
            self._live_segments.extend(event.segments)
            self.live_text.insert("end", event.text + "\n")
            self.live_text.see("end")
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
        elif event.kind == "state":
            if event.detail.startswith("recording saved"):
                self.live_notice.configure(text=event.detail)
        elif event.kind == "started":
            self.live_notice.configure(text=event.detail)
        elif event.kind == "stopped":
            self._on_live_stopped(event)

    def _on_live_stopped(self, event: LiveEvent) -> None:
        self.live = None
        self._reset_live_controls()
        self.live_level.set(0.0)
        if self._live_text:
            self._status(f"Stopped. {event.detail}", tone="ok")
            result = TranscriptResult.from_segments(
                list(self._live_segments),
                provider=self.services.manager.local.name,
                audio_duration=event.elapsed or None,
            )
            if not result.text:
                result = TranscriptResult(
                    text=self._live_text,
                    provider=self.services.manager.local.name,
                    audio_duration=event.elapsed or None,
                )
            self.current_result = result
            self._show_result_in_editor(result)
            self._persist_result(result, source="live", title=None)
        else:
            self._status(
                "Stopped without any speech. The selected device delivered no recognisable audio.",
                tone="warn",
            )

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
            self._status("Resumed.", tone="ok")
        else:
            self.live.pause()
            self.pause_button.configure(text="Resume")
            self._status("Paused (audio is not recorded while paused).", tone="warn")

    def _stop_live(self) -> None:
        if self._countdown_job is not None:
            self.after_cancel(self._countdown_job)
            self._countdown_job = None
        if self._pending_session is not None:
            self._pending_session = None
            self._reset_live_controls()
            self.live_notice.configure(text="")
            self._status("Cancelled before starting.")
            return
        session = self.live
        if session is None:
            return
        self.stop_button.configure(state="disabled")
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
        self.live_timer.configure(text=f"{elapsed // 60:02d}:{elapsed % 60:02d}")
        self.after(500, self._tick_timer)

    # ------------------------------------------------------------------- files
    def _build_files_tab(self) -> None:
        tab = self.tabs.add("Files")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(4, weight=1)

        picker = ctk.CTkFrame(tab)
        picker.grid(row=0, column=0, sticky="ew", pady=(8, 6))
        picker.grid_columnconfigure(1, weight=1)
        ctk.CTkButton(picker, text="Choose audio file…", command=self._choose_file).grid(
            row=0, column=0, padx=10, pady=10
        )
        self.file_label = ctk.CTkLabel(
            picker, text="No file selected", font=FONT_BODY, text_color=MUTED, anchor="w"
        )
        self.file_label.grid(row=0, column=1, padx=8, sticky="ew")

        row = ctk.CTkFrame(tab, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", pady=4)
        ctk.CTkLabel(row, text="Engine", font=FONT_BODY).pack(side="left")
        self.engine_seg = ctk.CTkSegmentedButton(row, values=["Auto", "Local", "Cloud"])
        self.engine_seg.set("Auto")
        self.engine_seg.pack(side="left", padx=10)
        self.transcribe_button = ctk.CTkButton(
            row, text="Transcribe", width=130, command=self._start_file_job, fg_color=ACCENT
        )
        self.transcribe_button.pack(side="left", padx=8)
        self.cancel_button = ctk.CTkButton(
            row, text="Cancel", width=90, command=self._cancel_file_job, state="disabled"
        )
        self.cancel_button.pack(side="left")
        self.file_progress = ctk.CTkProgressBar(row, width=220)
        self.file_progress.set(0.0)
        self.file_progress.pack(side="right", padx=10)

        self.file_status = ctk.CTkLabel(tab, text="", font=FONT_SMALL, text_color=MUTED, anchor="w")
        self.file_status.grid(row=2, column=0, sticky="ew")

        self.file_text = ctk.CTkTextbox(tab, font=FONT_MONO, wrap="word")
        self.file_text.grid(row=4, column=0, sticky="nsew", pady=(8, 4))
        self._chosen_file: Path | None = None
        self._file_job = None
        self._file_cancel: CancelToken | None = None

    def _choose_file(self) -> None:
        path = filedialog.askopenfilename(title="Choose an audio file", filetypes=AUDIO_FILETYPES)
        if not path:
            return
        self._chosen_file = Path(path)
        self.file_label.configure(text=f"{self._chosen_file.name}  ·  {self._chosen_file.parent}")

    def _job_settings(self) -> Settings:
        choice = self.engine_seg.get()
        if choice == "Local":
            return self.settings.model_copy(update={"transcription_mode": TranscriptionMode.LOCAL})
        if choice == "Cloud":
            return self.settings.model_copy(
                update={"transcription_mode": TranscriptionMode.CLOUD, "cloud_consent": True}
            )
        return self.settings

    def _start_file_job(self) -> None:
        if self._chosen_file is None:
            self._status("Choose an audio file first.", tone="warn")
            return
        if self._file_cancel is not None:
            return
        path = self._chosen_file
        settings = self._job_settings()
        manager = self.services.manager
        if settings is not self.settings:
            from ..transcription.manager import TranscriptionManager

            manager = TranscriptionManager(settings)

        token = CancelToken()
        self._file_cancel = token
        self.transcribe_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.file_text.delete("1.0", "end")
        self.file_progress.set(0.02)
        self.file_status.configure(text="Decoding audio…")

        def work(token) -> object:
            return manager.transcribe_file(
                path,
                progress=lambda value: self.runner.post(lambda v=value: self.file_progress.set(v)),
                cancel=token.event,
            )

        self._file_job = self.runner.submit_task(
            work,
            name="file-job",
            on_success=self._file_job_done,
            on_error=self._file_job_failed,
        )

    def _cancel_file_job(self) -> None:
        if self._file_job is not None:
            self._file_job.cancel()

    def _file_job_done(self, job_result: object) -> None:
        self._file_cancel = None
        self._file_job = None
        self.transcribe_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self.file_progress.set(1.0)
        result = getattr(job_result, "result", None)
        if result is None:
            self.file_status.configure(text="Job finished without a transcript.")
            return
        elapsed = getattr(job_result, "elapsed_seconds", 0.0)
        warnings = getattr(job_result, "warnings", [])
        engine = getattr(job_result, "provider", result.provider)
        self.file_status.configure(
            text=f"{len(result.text)} characters · {result.provider} · {elapsed:.1f}s"
        )
        self.file_text.insert("end", result.text or "(no speech detected)")
        self.current_result = result
        self._show_result_in_editor(result)
        self._persist_result(result, source="file", audio_path=self._chosen_file)
        if warnings:
            messagebox.showwarning("Finished with warnings", "\n".join(warnings))
        self._status(f"Transcribed with {engine}.", tone="ok")
        self.tabs.set("Transcript")

    def _file_job_failed(self, error: BaseException) -> None:
        self._file_cancel = None
        self._file_job = None
        self.transcribe_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self.file_progress.set(0.0)
        message = getattr(error, "user_message", None) or str(error)
        self.file_status.configure(text=message)
        self._status(message, tone="error")

    # -------------------------------------------------------------- transcript
    def _build_transcript_tab(self) -> None:
        tab = self.tabs.add("Transcript")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(8, 4))
        self.clean_button = ctk.CTkButton(
            bar, text="Clean up with LLM", width=150, command=self._clean_current
        )
        self.clean_button.pack(side="left")
        ctk.CTkButton(bar, text="Save", width=80, command=self._save_current).pack(
            side="left", padx=6
        )
        ctk.CTkLabel(bar, text="Export:", font=FONT_SMALL).pack(side="left", padx=(16, 4))
        for fmt in (ExportFormat.TXT, ExportFormat.DOCX, ExportFormat.SRT):
            ctk.CTkButton(
                bar,
                text=fmt.value.upper(),
                width=64,
                command=lambda f=fmt: self._export_current(f),
            ).pack(side="left", padx=2)

        self.transcript_meta = ctk.CTkLabel(
            tab, text="Nothing loaded yet.", font=FONT_SMALL, text_color=MUTED, anchor="w"
        )
        self.transcript_meta.grid(row=1, column=0, sticky="ew")

        self.editor = ctk.CTkTextbox(tab, font=FONT_MONO, wrap="word")
        self.editor.grid(row=2, column=0, sticky="nsew", pady=(6, 4))

        self.cleanup_notice = ctk.CTkLabel(
            tab, text="", font=FONT_SMALL, text_color=WARN, anchor="w", wraplength=920
        )
        self.cleanup_notice.grid(row=3, column=0, sticky="ew")
        self._cleanup_job = None

    def _show_result_in_editor(self, result: TranscriptResult) -> None:
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", result.text)
        engine = result.provider + (f" / {result.model}" if result.model else "")
        duration = f" · {result.audio_duration:.0f}s" if result.audio_duration else ""
        self.transcript_meta.configure(
            text=f"{len(result.text)} characters · {engine}{duration} · "
            f"{len(result.segments)} segment(s)"
        )
        self.cleanup_notice.configure(text="")

    def _editor_text(self) -> str:
        return self.editor.get("1.0", "end").strip()

    def _current_or_editor_result(self) -> TranscriptResult:
        text = self._editor_text()
        if self.current_result is not None and text == self.current_result.text.strip():
            return self.current_result
        provider = self.current_result.provider if self.current_result else "edited"
        return TranscriptResult(text=text, provider=provider)

    def _persist_result(
        self,
        result: TranscriptResult,
        *,
        source: str,
        audio_path: Path | None = None,
        title: str | None = None,
    ) -> None:
        if not result.text.strip():
            return
        try:
            self.current_transcript_id = self.services.save_result(
                result, source=source, audio_path=audio_path, title=title
            )
            self._refresh_history()
        except Exception as exc:  # noqa: BLE001 - history must not break the workflow
            logger.warning("Saving to history failed: %s", exc)
            self._status("Could not save to history.", tone="warn")

    def _save_current(self) -> None:
        result = self._current_or_editor_result()
        if not result.text.strip():
            self._status("Nothing to save.", tone="warn")
            return
        title = self.current_result.provider if self.current_result else "Edited transcript"
        self._persist_result(result, source="edited", title=f"Edited · {title}")
        self._status("Saved to history.", tone="ok")

    def _clean_current(self) -> None:
        text = self._editor_text()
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
        self.clean_button.configure(state="disabled")
        self.cleanup_notice.configure(text="Cleaning up…", text_color=MUTED)

        def work(_job):
            return cleanup.clean(text)

        self._cleanup_job = self.runner.submit(
            work, name="cleanup", on_success=self._cleanup_done, on_error=self._cleanup_failed
        )

    def _cleanup_done(self, outcome: object) -> None:
        self._cleanup_job = None
        self.clean_button.configure(state="normal")
        text = getattr(outcome, "text", "")
        warnings = getattr(outcome, "warnings", [])
        changed = getattr(outcome, "changed", False)
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", text)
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
            self.cleanup_notice.configure(text=warnings[0], text_color=WARN)
            self._status("Cleanup finished with warnings — review needed.", tone="warn")
        else:
            self.cleanup_notice.configure(
                text="Cleanup changed nothing that needs review." if not changed else "",
                text_color=MUTED,
            )
            self._status("Cleanup finished.", tone="ok")

    def _cleanup_failed(self, error: BaseException) -> None:
        self._cleanup_job = None
        self.clean_button.configure(state="normal")
        message = getattr(error, "user_message", None) or str(error)
        self.cleanup_notice.configure(text=message, text_color=ERROR)
        self._status(message, tone="error")

    def _export_current(self, fmt: ExportFormat) -> None:
        text = self._editor_text()
        if not text:
            self._status("Nothing to export.", tone="warn")
            return
        result = self._current_or_editor_result()
        if fmt is ExportFormat.SRT and not result.srt_ready:
            messagebox.showinfo(
                "No timestamps",
                "This transcript has no timed segments, so it cannot be exported as SRT.\n"
                "TXT and DOCX are available.",
            )
            return
        title = (
            self.current_result.provider
            if self.current_result and self.current_result is result
            else "transcript"
        )
        initial = suggested_filename(f"transcript-{title}", fmt)
        path = filedialog.asksaveasfilename(
            title=f"Export as {fmt.value.upper()}",
            defaultextension=f".{fmt.value}",
            initialdir=str(self.settings.transcripts_path),
            initialfile=initial,
            filetypes=[(f"{fmt.value.upper()} file", f"*.{fmt.value}")],
        )
        if not path:
            return
        result_to_write = result.model_copy(update={"text": text})
        try:
            target = export_transcript(result_to_write, Path(path), fmt=fmt, title=Path(path).stem)
        except Exception as exc:  # noqa: BLE001
            message = getattr(exc, "user_message", None) or str(exc)
            self._status(message, tone="error")
            return
        self._status(f"Exported to {target.name}", tone="ok")

    # ---------------------------------------------------------------- history
    def _build_history_tab(self) -> None:
        tab = self.tabs.add("History")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(2, weight=1)

        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", pady=(8, 4))
        ctk.CTkButton(bar, text="Refresh", width=90, command=self._refresh_history).pack(
            side="left"
        )
        ctk.CTkButton(bar, text="Delete selected", width=130, command=self._delete_selected).pack(
            side="left", padx=8
        )
        ctk.CTkButton(bar, text="Open folder", width=110, command=self._open_data_folder).pack(
            side="left"
        )

        self.history_info = ctk.CTkLabel(
            tab, text="", font=FONT_SMALL, text_color=MUTED, anchor="w"
        )
        self.history_info.grid(row=1, column=0, sticky="ew")

        self.history_frame = ctk.CTkScrollableFrame(tab, label_text="Saved transcripts")
        self.history_frame.grid(row=2, column=0, sticky="nsew", pady=(6, 4))
        self.selected_history_id: int | None = None
        self._history_buttons: dict[int, ctk.CTkButton] = {}

    def _refresh_history(self) -> None:
        for child in self.history_frame.winfo_children():
            child.destroy()
        self._history_buttons.clear()
        try:
            entries = self.services.history.list(limit=100)
        except Exception as exc:  # noqa: BLE001
            logger.warning("History read failed: %s", exc)
            self.history_info.configure(text="Could not read the history database.")
            return
        self.history_info.configure(text=f"{len(entries)} transcript(s) stored")
        if not entries:
            ctk.CTkLabel(
                self.history_frame, text="Nothing saved yet.", font=FONT_SMALL, text_color=MUTED
            ).pack(anchor="w", padx=8, pady=8)
            return
        for entry in entries:
            preview = entry.display_text.replace("\n", " ")[:90]
            label = f"{entry.created_at[:16].replace('T', ' ')}  ·  {entry.title}\n{preview}"
            button = ctk.CTkButton(
                self.history_frame,
                text=label,
                anchor="w",
                height=48,
                font=FONT_SMALL,
                fg_color="transparent",
                text_color=("#1b1b1b", "#e6e6e6"),
                hover_color=("#e6e9ef", "#2a2f3a"),
                command=lambda tid=entry.id: self._load_history(tid),
            )
            button.pack(fill="x", padx=4, pady=2)

    def _load_history(self, transcript_id: int) -> None:
        entry = self.services.history.get(transcript_id)
        if entry is None:
            self._status("That transcript is gone.", tone="warn")
            self._refresh_history()
            return
        self.selected_history_id = transcript_id
        self.current_transcript_id = transcript_id
        self.current_result = entry.as_result()
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", entry.display_text)
        self.transcript_meta.configure(
            text=f"{entry.title} · {entry.created_at[:16].replace('T', ' ')} · {entry.provider}"
        )
        self._status(f"Loaded “{entry.title}”.", tone="ok")
        self.tabs.set("Transcript")

    def _delete_selected(self) -> None:
        if self.selected_history_id is None:
            self._status("Select a transcript in the list first.", tone="warn")
            return
        if not messagebox.askyesno("Delete transcript", "Delete the selected transcript?"):
            return
        self.services.history.delete(self.selected_history_id)
        self.selected_history_id = None
        self._refresh_history()
        self._status("Deleted.", tone="ok")

    # --------------------------------------------------------------- settings
    def _build_settings_tab(self) -> None:
        tab = self.tabs.add("Settings")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        self.settings_box = ctk.CTkTextbox(tab, font=FONT_MONO, wrap="word")
        self.settings_box.grid(row=1, column=0, sticky="nsew", pady=8)
        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(bar, text="Open data folder", command=self._open_data_folder).pack(
            side="left"
        )
        ctk.CTkButton(bar, text="Refresh details", command=self._fill_settings).pack(
            side="left", padx=8
        )
        self._fill_settings()

    def _fill_settings(self) -> None:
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
                f"  recordings  : {settings.recordings_path}",
                f"  transcripts : {settings.transcripts_path}",
                f"  models      : {settings.models_path}",
                f"  history     : {settings.history_db_path}",
                f"  log         : {settings.log_file}",
                "",
                "Warnings:",
            ]
        )
        warnings = settings.startup_warnings()
        lines.extend(f"  - {warning}" for warning in warnings) if warnings else lines.append(
            "  none"
        )
        lines.extend(
            [
                "",
                "Change these in .env (see .env.example) or with AIT_* environment",
                "variables, then restart the app.",
            ]
        )
        self.settings_box.configure(state="normal")
        self.settings_box.delete("1.0", "end")
        self.settings_box.insert("1.0", "\n".join(lines))
        self.settings_box.configure(state="disabled")

    def _open_data_folder(self) -> None:
        path = str(self.settings.data_dir)
        try:
            if hasattr(os, "startfile"):
                os.startfile(path)  # type: ignore[attr-defined]
            else:  # pragma: no cover - non-Windows
                self._status(f"Data folder: {path}")
        except Exception as exc:  # noqa: BLE001
            self._status(f"Could not open {path}: {exc}", tone="error")

    # ------------------------------------------------------------------ close
    def _on_close(self) -> None:
        if self._countdown_job is not None:
            self.after_cancel(self._countdown_job)
            self._countdown_job = None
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
    ctk.set_appearance_mode("system")
    ctk.set_default_color_theme("blue")
    app = TranscriberApp(settings)
    app.mainloop()
    return 0
