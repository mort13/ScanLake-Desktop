"""Global hotkeys: keys parse, and a system where pynput cannot run starts without them."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest

from scanlake_desktop import hotkeys
from scanlake_desktop.hotkeys import HotkeyService, parse_key


@pytest.fixture(autouse=True)
def _fresh_import() -> Iterator[None]:
    hotkeys._keyboard.cache_clear()
    yield
    hotkeys._keyboard.cache_clear()


def test_keys_parse() -> None:
    keyboard = pytest.importorskip("pynput.keyboard", exc_type=ImportError)  # needs a display

    assert parse_key(" F9 ") == keyboard.Key.f9
    assert parse_key("X") == keyboard.KeyCode.from_char("x")
    assert parse_key("") is None
    assert parse_key("not a key") is None


def test_no_hotkeys_where_pynput_cannot_run(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Linux without a display server: importing pynput raises, and the app must still start."""
    monkeypatch.setitem(sys.modules, "pynput", None)  # any import of it raises ImportError
    monkeypatch.delenv("SCANLAKE_NO_HOTKEYS", raising=False)
    service = HotkeyService()
    service.bind("f9", "f10", "f11")
    assert service._bindings == {} and service._listener is None
    assert "global hotkeys unavailable" in caplog.text


@pytest.fixture
def keys(qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[HotkeyService, list[str]]]:
    """A service with F9/F10/F11 whose key events the test sends; what it said, in order."""
    monkeypatch.setenv("SCANLAKE_NO_HOTKEYS", "1")
    monkeypatch.setattr(hotkeys, "parse_key", lambda name: name or None)
    monkeypatch.setattr(hotkeys, "HOLD_S", 0.05)
    service = HotkeyService()
    said: list[str] = []
    for name in ("stage", "discard", "save", "new_cluster"):
        getattr(service, name).connect(lambda name=name: said.append(name))
    service.bind("f9", "f10", "f11")
    yield service, said
    service.stop()


def test_a_tap_stages_and_a_hold_discards(
    qtbot: Any, keys: tuple[HotkeyService, list[str]]
) -> None:
    service, said = keys
    service._key_down("f9", 1.0)
    assert said == []  # not yet: it may become a hold
    service._key_up("f9")
    assert said == ["stage"]
    qtbot.wait(100)
    assert said == ["stage"]

    service._key_down("f9", 2.0)
    service._key_down("f9", 2.5)  # Windows repeats a held key
    qtbot.waitUntil(lambda: said == ["stage", "discard"], timeout=2000)
    service._key_down("f9", 2.53)
    qtbot.wait(100)
    service._key_up("f9")
    assert said == ["stage", "discard"]  # once, and letting go stages nothing


def test_other_keys_act_once_per_press(keys: tuple[HotkeyService, list[str]]) -> None:
    service, said = keys
    for at in (1.0, 1.5, 1.53, 1.56):
        service._key_down("f11", at)
    assert said == ["new_cluster"]
    service._key_up("f11")
    service._key_down("f11", 1.7)
    assert said == ["new_cluster"] * 2
    service._key_down("f11", 9.0)  # its release was never seen: still a new press
    assert said == ["new_cluster"] * 3


def test_without_a_stage_key_nothing_is_held(keys: tuple[HotkeyService, list[str]]) -> None:
    service, said = keys
    service.bind("", "f10", "f11")
    service._key_down("f10", 1.0)
    service.bind("f10", "f10", "f11")  # one key for two actions: the later one has it
    service._key_down("f10", 2.0)
    assert said == ["save", "save"] and not service._hold.isActive()
