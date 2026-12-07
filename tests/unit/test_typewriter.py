"""Keystroke construction and the typing queue (no real keyboard is touched)."""

from __future__ import annotations

import threading
import time

import pytest

from ai_transcriber.core.exceptions import OutputError
from ai_transcriber.output import typewriter as typewriter_module
from ai_transcriber.output.typewriter import (
    INPUT_STRUCT_SIZE,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    VK_RETURN,
    KeyStroke,
    Typewriter,
    WindowsPasteTypingSink,
    build_key_strokes,
    typing_sink,
    typing_supported,
)


def test_ascii_text_becomes_unicode_events() -> None:
    strokes = build_key_strokes("A")
    assert len(strokes) == 2
    assert strokes[0].scan == ord("A")
    assert strokes[0].flags == KEYEVENTF_UNICODE
    assert strokes[1].flags == KEYEVENTF_UNICODE | KEYEVENTF_KEYUP


def test_newline_becomes_return() -> None:
    strokes = build_key_strokes("\n")
    assert [stroke.vk for stroke in strokes] == [VK_RETURN, VK_RETURN]


def test_non_bmp_character_uses_a_surrogate_pair() -> None:
    strokes = build_key_strokes("\U0001f600")  # 😀
    assert len(strokes) == 4
    units = [stroke.scan for stroke in strokes]
    assert units[0] == units[1] and units[2] == units[3]
    assert units[0] != units[2]


def test_empty_text_has_no_strokes() -> None:
    assert build_key_strokes("") == []


def test_keystroke_is_frozen() -> None:
    stroke = KeyStroke(0, 65, KEYEVENTF_UNICODE)
    try:
        stroke.scan = 66  # type: ignore[misc]
    except Exception:
        pass
    else:  # pragma: no cover
        raise AssertionError("KeyStroke should be immutable")


class FakeSink:
    def __init__(self) -> None:
        self.received: list[str] = []
        self.lock = threading.Lock()

    def send(self, text: str) -> None:
        with self.lock:
            self.received.append(text)


def test_typewriter_delivers_everything_before_stopping() -> None:
    sink = FakeSink()
    writer = Typewriter(sink)
    writer.start()
    writer.submit("first ")
    writer.submit("second")
    writer.stop()
    assert "".join(sink.received) == "first second"


def test_typewriter_reports_errors_and_disables_itself() -> None:
    failures: list[BaseException] = []

    class BrokenSink:
        def send(self, text: str) -> None:
            raise RuntimeError("no focus")

    writer = Typewriter(BrokenSink(), on_error=failures.append)
    writer.start()
    for index in range(5):
        writer.submit(f"chunk {index} ")
    time.sleep(0.3)
    writer.stop()
    assert failures
    assert writer.running is False


def test_typing_supported_matches_platform() -> None:
    import sys

    assert typing_supported() is (sys.platform == "win32")


def test_input_struct_matches_the_windows_size() -> None:
    """``SendInput`` rejects every event unless ``cbSize`` is exactly ``sizeof(INPUT)``."""
    import ctypes

    expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert INPUT_STRUCT_SIZE == expected


# -- paste delivery ------------------------------------------------------
# Synthetic keystrokes are mangled by some applications (dropped, repeated and reordered
# target characters), so a whole sentence is pasted instead. Only the pure glue is
# exercised here; the Windows calls themselves are replaced.


class RecordingSink:
    def __init__(self, log: list) -> None:
        self.log = log

    def send(self, text: str) -> None:
        self.log.append(("typed", text))


def _patch_clipboard(monkeypatch, state: dict, log: list) -> None:
    def snapshot() -> tuple[bool, str | None]:
        return True, state["clipboard"]

    def write(text: str) -> bool:
        state["clipboard"] = text
        return True

    monkeypatch.setattr(typewriter_module, "clipboard_snapshot", snapshot)
    monkeypatch.setattr(typewriter_module, "set_clipboard_text", write)
    monkeypatch.setattr(typewriter_module, "_press_paste_shortcut", lambda: log.append("paste"))
    monkeypatch.setattr(typewriter_module, "foreground_pid", lambda: 4242)


def test_paste_sink_pastes_the_text_instead_of_typing_it(monkeypatch) -> None:
    state = {"clipboard": "user text"}
    log: list = []
    _patch_clipboard(monkeypatch, state, log)
    sink = WindowsPasteTypingSink(avoid_pid=-1, fallback=RecordingSink(log), restore_seconds=3600)

    sink.send("hello there")

    assert log == ["paste"]
    assert state["clipboard"] == "hello there"


def test_paste_sink_restores_the_previous_clipboard_text(monkeypatch) -> None:
    state = {"clipboard": "user text"}
    log: list = []
    _patch_clipboard(monkeypatch, state, log)
    sink = WindowsPasteTypingSink(avoid_pid=-1, restore_seconds=3600)

    sink.send("hello")
    assert state["clipboard"] == "hello"

    sink._restore("hello", "user text")
    assert state["clipboard"] == "user text"


def test_paste_sink_leaves_a_newer_clipboard_alone(monkeypatch) -> None:
    state = {"clipboard": "user text"}
    log: list = []
    _patch_clipboard(monkeypatch, state, log)
    sink = WindowsPasteTypingSink(avoid_pid=-1, restore_seconds=3600)

    sink.send("hello")
    state["clipboard"] = "something the user copied"

    sink._restore("hello", "user text")
    assert state["clipboard"] == "something the user copied"


def test_paste_sink_types_when_the_clipboard_holds_non_text(monkeypatch) -> None:
    log: list = []
    monkeypatch.setattr(typewriter_module, "clipboard_snapshot", lambda: (False, None))
    monkeypatch.setattr(typewriter_module, "foreground_pid", lambda: 4242)
    sink = WindowsPasteTypingSink(avoid_pid=-1, fallback=RecordingSink(log))

    sink.send("fallback text")

    assert log == [("typed", "fallback text")]


def test_paste_sink_refuses_to_paste_into_this_window(monkeypatch) -> None:
    monkeypatch.setattr(typewriter_module, "foreground_pid", lambda: 4321)
    sink = WindowsPasteTypingSink(avoid_pid=4321)
    if not typing_supported():
        pytest.skip("Windows only")

    with pytest.raises(OutputError):
        sink.send("hello")


def test_paste_shortcut_holds_the_modifier_apart_from_the_letter(monkeypatch) -> None:
    """One batch would queue the key-up before the letter, so no paste would happen."""
    batches: list[list] = []
    monkeypatch.setattr(
        typewriter_module, "_send_input", lambda strokes: batches.append(list(strokes))
    )

    typewriter_module._press_paste_shortcut()

    assert len(batches) == 3
    assert [stroke.vk for stroke in batches[0]] == [typewriter_module.VK_CONTROL]
    assert [stroke.vk for stroke in batches[1]] == [
        typewriter_module.VK_V,
        typewriter_module.VK_V,
    ]
    assert batches[2][0].flags == KEYEVENTF_KEYUP
    assert batches[2][0].vk == typewriter_module.VK_CONTROL


def test_typing_sink_prefers_pasting() -> None:
    if not typing_supported():
        pytest.skip("Windows only")
    assert isinstance(typing_sink(), WindowsPasteTypingSink)
