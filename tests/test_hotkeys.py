"""Global hotkeys: keys parse, and a system where pynput cannot run starts without them."""

from __future__ import annotations

import sys
from collections.abc import Iterator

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
