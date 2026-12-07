"""Type finalized transcript text into the focused application.

Live transcription is most useful when the words land where the user is already
working — Notepad, a chat box, a browser text area — so this module sends real
keystrokes to whatever window has focus.

Implementation notes:

* Text is delivered by pasting (clipboard plus ``Ctrl``+``V``) whenever the clipboard can
  be used, because some applications mangle a fast burst of synthetic keystrokes — they
  drop, reorder and repeat characters, so a clean transcript arrives as
  ``eeeeeeeeeeeout``. Typing with ``SendInput`` and ``KEYEVENTF_UNICODE`` stays as the
  fallback for a clipboard that is unavailable or holds non-text data.
* Nothing is typed while this application itself holds focus: that would fill our own
  transcript box with duplicate text, so it raises :class:`OutputError` instead.
* Keystroke construction is a pure function, so it is tested without touching a real
  keyboard; only :func:`_send_input` touches Windows.

The user turns this on explicitly (``AIT_AUTO_TYPE_ENABLED`` / the Live switch) because
it drives the machine's real input.
"""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..core.exceptions import OutputError
from ..core.logging import get_logger

logger = get_logger("output.typewriter")

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
VK_RETURN = 0x0D
VK_TAB = 0x09
INPUT_KEYBOARD = 1
BATCH_SIZE = 64
VK_CONTROL = 0x11
VK_V = 0x56
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002
#: How long a pasted chunk stays on the clipboard before the user's own text returns.
CLIPBOARD_RESTORE_SECONDS = 1.2
#: Pause between the modifier, the letter and the release of a synthetic shortcut.
PASTE_MODIFIER_HOLD_SECONDS = 0.03


class _KEYBDINPUT(ctypes.Structure):
    """Win32 ``KEYBDINPUT``."""

    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    """Win32 ``MOUSEINPUT``. Only declared so the union has the right size."""

    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    """Win32 ``HARDWAREINPUT``."""

    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    """Win32 ``INPUT``.

    ``SendInput`` fails with ``ERROR_INVALID_PARAMETER`` unless ``cbSize`` is exactly
    ``sizeof(INPUT)``, and that size is set by the largest union member
    (``MOUSEINPUT``), not by the keyboard member this code uses.
    """

    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


#: 40 bytes on 64-bit Windows, 28 on 32-bit Windows.
INPUT_STRUCT_SIZE = ctypes.sizeof(_INPUT)


@dataclass(frozen=True)
class KeyStroke:
    """One key-down or key-up event."""

    vk: int
    scan: int
    flags: int


@runtime_checkable
class TextSink(Protocol):
    """Somewhere finalized text can be delivered."""

    def send(self, text: str) -> None: ...


def build_key_strokes(text: str) -> list[KeyStroke]:
    """Translate text into the SendInput events that would type it.

    Newlines and tabs become real key presses. Everything else is sent as UTF-16 code
    units (surrogate pairs included, so emoji and non-BMP scripts work).
    """
    strokes: list[KeyStroke] = []
    for character in text:
        if character in ("\r\n", "\n"):
            strokes.append(KeyStroke(VK_RETURN, 0, 0))
            strokes.append(KeyStroke(VK_RETURN, 0, KEYEVENTF_KEYUP))
            continue
        if character == "\r":
            continue
        if character == "\t":
            strokes.append(KeyStroke(VK_TAB, 0, 0))
            strokes.append(KeyStroke(VK_TAB, 0, KEYEVENTF_KEYUP))
            continue
        encoded = character.encode("utf-16-le")
        for index in range(0, len(encoded), 2):
            unit = int.from_bytes(encoded[index : index + 2], "little")
            strokes.append(KeyStroke(0, unit, KEYEVENTF_UNICODE))
            strokes.append(KeyStroke(0, unit, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
    return strokes


def typing_supported() -> bool:
    return sys.platform == "win32"


def foreground_pid() -> int | None:
    """Process id of the window with keyboard focus (Windows only)."""
    if not typing_supported():
        return None
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetForegroundWindow.argtypes = []
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        handle = user32.GetForegroundWindow()
        if not handle:
            return None
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        return int(pid.value)
    except Exception:  # pragma: no cover - defensive
        return None


def _send_input(strokes: list[KeyStroke]) -> None:
    """Inject keystrokes into the focused window."""
    if not typing_supported():
        raise OutputError(
            "auto-type is only implemented on Windows",
            user_message="Typing into the focused app is only available on Windows.",
        )

    array = (_INPUT * len(strokes))()
    for position, stroke in enumerate(strokes):
        array[position].type = INPUT_KEYBOARD
        array[position].u.ki.wVk = stroke.vk
        array[position].u.ki.wScan = stroke.scan
        array[position].u.ki.dwFlags = stroke.flags
        array[position].u.ki.time = 0
        array[position].u.ki.dwExtraInfo = 0

    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    user32.SendInput.argtypes = [
        wintypes.UINT,
        ctypes.POINTER(_INPUT),
        ctypes.c_int,
    ]
    user32.SendInput.restype = wintypes.UINT
    ctypes.set_last_error(0)
    sent = user32.SendInput(len(strokes), array, ctypes.sizeof(_INPUT))
    if sent != len(strokes):
        code = ctypes.get_last_error()
        logger.warning("SendInput accepted %d/%d events (error %d)", sent, len(strokes), code)
        raise OutputError(
            f"SendInput accepted {sent}/{len(strokes)} events (error {code})",
            user_message=(
                f"Windows refused the synthetic keystrokes (error {code}). The target window "
                "must not run as administrator."
                if code
                else "Windows refused the synthetic keystrokes."
            ),
        )


def _ensure_foreign_focus(avoid_pid: int | None) -> None:
    """Refuse to deliver text when this application itself holds the keyboard focus."""
    if not typing_supported():
        raise OutputError(
            "typing requires Windows",
            user_message="Typing into the focused app is only available on Windows.",
        )
    if avoid_pid is not None and foreground_pid() == avoid_pid:
        raise OutputError(
            "the transcription window has focus",
            user_message=(
                "Click the window you want the text typed into (for example Notepad "
                "or the browser), then resume."
            ),
        )


class WindowsUnicodeTypingSink:
    """Types text into the focused window, character by character."""

    def __init__(self, *, char_delay_ms: int = 4, avoid_pid: int | None = None) -> None:
        self.char_delay_seconds = max(0.0, char_delay_ms / 1000.0)
        self.avoid_pid = os.getpid() if avoid_pid is None else avoid_pid

    def send(self, text: str) -> None:
        if not text:
            return
        _ensure_foreign_focus(self.avoid_pid)
        for character in text:
            strokes = build_key_strokes(character)
            for start in range(0, len(strokes), BATCH_SIZE):
                _send_input(strokes[start : start + BATCH_SIZE])
            if self.char_delay_seconds:
                time.sleep(self.char_delay_seconds)


def _open_clipboard(attempts: int = 8, pause: float = 0.02) -> bool:
    """Claim the clipboard; another application may hold it for a few milliseconds."""
    if not typing_supported():
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    for _ in range(attempts):
        if user32.OpenClipboard(None):
            return True
        time.sleep(pause)
    return False


def _locked_text(kernel32, handle) -> str | None:
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    pointer = kernel32.GlobalLock(handle)
    if not pointer:
        return None
    try:
        return ctypes.wstring_at(pointer)
    finally:
        kernel32.GlobalUnlock(handle)


def clipboard_snapshot() -> tuple[bool, str | None]:
    """Return whether the clipboard may be replaced, and the text it holds now.

    A clipboard holding pictures or files must not be emptied just to type a sentence,
    so it is reported as unusable and the caller falls back to real keystrokes.
    """
    if not _open_clipboard():
        return False, None
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    try:
        formats: list[int] = []
        current = 0
        while True:
            current = int(user32.EnumClipboardFormats(current) or 0)
            if not current:
                break
            formats.append(current)
        text: str | None = None
        if CF_UNICODETEXT in formats:
            user32.GetClipboardData.restype = wintypes.HANDLE
            user32.GetClipboardData.argtypes = [wintypes.UINT]
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if handle:
                text = _locked_text(kernel32, handle)
        return (text is not None or not formats), text
    finally:
        user32.CloseClipboard()


def set_clipboard_text(text: str) -> bool:
    """Put ``text`` on the clipboard as Unicode text."""
    if not typing_supported():
        return False
    data = text.encode("utf-16-le") + b"\x00\x00"
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.GlobalAlloc.restype = wintypes.HANDLE
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalFree.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        return False
    pointer = kernel32.GlobalLock(handle)
    if not pointer:
        kernel32.GlobalFree(handle)
        return False
    ctypes.memmove(pointer, data, len(data))
    kernel32.GlobalUnlock(handle)
    if not _open_clipboard():
        kernel32.GlobalFree(handle)
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)  # type: ignore[attr-defined]
    try:
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, handle):
            kernel32.GlobalFree(handle)
            return False
    finally:
        user32.CloseClipboard()
    return True


def _press_paste_shortcut() -> None:
    """Send ``Ctrl``+``V`` to whatever window has focus.

    The five events go out in separate ``SendInput`` calls with a pause between the
    modifier and the letter. Injecting them as one batch leaves the target reading
    ``GetKeyState(VK_CONTROL)`` after the final key-up was already queued, so the window
    sees a plain ``v`` and nothing is pasted.
    """
    _send_input([KeyStroke(VK_CONTROL, 0, 0)])
    time.sleep(PASTE_MODIFIER_HOLD_SECONDS)
    _send_input([KeyStroke(VK_V, 0, 0), KeyStroke(VK_V, 0, KEYEVENTF_KEYUP)])
    time.sleep(PASTE_MODIFIER_HOLD_SECONDS)
    _send_input([KeyStroke(VK_CONTROL, 0, KEYEVENTF_KEYUP)])


class WindowsPasteTypingSink:
    """Delivers text as a paste, falling back to synthetic keystrokes.

    A burst of ``KEYEVENTF_UNICODE`` keystrokes at a few milliseconds per character is
    not reliably received: browser and Electron text fields (and edit controls that use
    the Text Services framework) drop, reorder and repeat events, so a clean transcript
    arrives full of ``lllllllllllllllll`` runs and missing words. One paste is a single
    atomic insertion, so the application receives exactly the text that was produced,
    and it is far quicker for a whole sentence.

    The user's previous clipboard text is put back shortly afterwards, unless they have
    copied something of their own in the meantime.
    """

    def __init__(
        self,
        *,
        avoid_pid: int | None = None,
        fallback: TextSink | None = None,
        restore_seconds: float = CLIPBOARD_RESTORE_SECONDS,
    ) -> None:
        self.avoid_pid = os.getpid() if avoid_pid is None else avoid_pid
        self.fallback = fallback if fallback is not None else WindowsUnicodeTypingSink()
        self.restore_seconds = restore_seconds
        self._lock = threading.Lock()
        self._original: str | None = None
        self._original_known = False
        self._timers: list[threading.Timer] = []

    def send(self, text: str) -> None:
        if not text:
            return
        _ensure_foreign_focus(self.avoid_pid)
        if not self._paste(text):
            logger.info("Clipboard is not usable; typing the text instead")
            self.fallback.send(text)

    def _paste(self, text: str) -> bool:
        usable, previous = clipboard_snapshot()
        if not usable or not set_clipboard_text(text):
            return False
        _press_paste_shortcut()
        if previous is not None:
            with self._lock:
                if not self._original_known:
                    self._original = previous
                    self._original_known = True
                original = self._original
            if original is not None:
                self._schedule_restore(text, original)
        return True

    def _schedule_restore(self, pasted: str, original: str) -> None:
        timer = threading.Timer(self.restore_seconds, self._restore, args=(pasted, original))
        timer.daemon = True
        with self._lock:
            self._timers = [pending for pending in self._timers if pending.is_alive()]
            self._timers.append(timer)
        timer.start()

    def _restore(self, pasted: str, original: str) -> None:
        """Put the user's own clipboard text back after the paste has been consumed."""
        with self._lock:
            self._original = None
            self._original_known = False
        try:
            _usable, current = clipboard_snapshot()
            if current == pasted:
                set_clipboard_text(original)
        except Exception as exc:  # pragma: no cover - clipboard races are not fatal
            logger.debug("Restoring the clipboard failed: %s", exc)


def typing_sink(*, char_delay_ms: int = 4) -> TextSink:
    """The default delivery path for live text: paste first, keystrokes second."""
    if not typing_supported():
        raise OutputError(
            "typing requires Windows",
            user_message="Typing into the focused app is only available on Windows.",
        )
    return WindowsPasteTypingSink(fallback=WindowsUnicodeTypingSink(char_delay_ms=char_delay_ms))


class Typewriter:
    """Consumes text on a worker thread so transcription never waits on typing."""

    def __init__(
        self,
        sink: TextSink,
        *,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        self._sink = sink
        self._on_error = on_error
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._failures = 0
        self._stop = threading.Event()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="ait-typewriter", daemon=True)
            self._thread.start()

    def submit(self, text: str) -> None:
        if text and not self._stop.is_set():
            self._queue.put(text)

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._sink.send(item)
                self._failures = 0
            except BaseException as exc:  # noqa: BLE001 - surfaced to the UI
                self._failures += 1
                logger.warning("Auto-type failed (%d): %s", self._failures, exc)
                if self._on_error is not None:
                    self._on_error(exc)
                if self._failures >= 3:
                    logger.warning("Disabling auto-type after %d failures", self._failures)
                    self._stop.set()
                    return

    def stop(self, *, drain: bool = True, timeout: float = 3.0) -> None:
        self._queue.put(None)
        self._stop.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if not drain:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
