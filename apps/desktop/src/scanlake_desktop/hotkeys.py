"""Global hotkeys (they work while the game has focus), delivered as Qt signals.

pynput's listener runs on its own thread; its callbacks only emit a signal, which Qt queues to
the GUI thread. The keys are not swallowed, so the game still sees them.

The stage key does two things: a tap stages, holding it for `HOLD_S` discards what is staged. So
a tap counts when the key comes up. The other keys act as they go down, once per press: Windows
repeats a held key, and those repeats are ignored.
"""

from __future__ import annotations

import logging
import os
import time
from functools import cache
from types import ModuleType

from PySide6.QtCore import QObject, QTimer, Signal, SignalInstance

log = logging.getLogger(__name__)

HOLD_S = 0.6  # the stage key held this long discards
# A held key repeats at least this often (Windows' longest delay before the first repeat is 1 s).
# Down again after more: a new press, whose release before it went missing.
REPEAT_GAP_S = 1.5


@cache
def _keyboard() -> ModuleType | None:
    """pynput's keyboard, or None where it cannot run (e.g. no display server on Linux CI)."""
    try:
        from pynput import keyboard
    except Exception as err:
        log.warning("global hotkeys unavailable: %s", err)
        return None
    return keyboard


def parse_key(name: str) -> object | None:
    """'f9' -> Key.f9, 'x' -> KeyCode('x'); None for an empty or unknown name, or without
    hotkeys on this system."""
    keyboard = _keyboard()
    name = name.strip().lower()
    if keyboard is None or not name:
        return None
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    return None


class HotkeyService(QObject):
    stage = Signal()
    discard = Signal()  # the stage key was held
    save = Signal()
    new_cluster = Signal()
    # From the listener's thread: key, time.monotonic()
    _went_down = Signal(object, float)
    _came_up = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._listener: object | None = None
        self._bindings: dict[object, SignalInstance] = {}
        self._stage_key: object | None = None
        self._down: dict[object, float] = {}  # bound keys held down -> their last down event
        self._hold = QTimer(self)
        self._hold.setSingleShot(True)
        self._hold.setInterval(round(HOLD_S * 1000))
        self._hold.timeout.connect(self.discard.emit)
        self._went_down.connect(self._key_down)
        self._came_up.connect(self._key_up)

    def bind(self, stage: str, save: str, new_cluster: str) -> None:
        self._bindings = {}
        self._down = {}
        self._hold.stop()
        for name, signal in (
            (stage, self.stage),
            (save, self.save),
            (new_cluster, self.new_cluster),
        ):
            key = parse_key(name)
            if key is not None:
                self._bindings[key] = signal
        stage_key = parse_key(stage)
        # The same key for two actions: the later one has it, and it is no stage key then
        mine = stage_key is not None and self._bindings.get(stage_key) is self.stage
        self._stage_key = stage_key if mine else None
        if self._listener is None:
            self._start()

    def _start(self) -> None:
        if os.environ.get("SCANLAKE_NO_HOTKEYS"):
            return
        keyboard = _keyboard()
        if keyboard is None:
            return

        def normalized(key: object) -> object:
            char = getattr(key, "char", None)
            return keyboard.KeyCode.from_char(char.lower()) if isinstance(char, str) else key

        def on_press(key: object) -> None:
            key = normalized(key)
            if key in self._bindings:
                self._went_down.emit(key, time.monotonic())

        def on_release(key: object) -> None:
            key = normalized(key)
            if key in self._bindings:
                self._came_up.emit(key)

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.daemon = True
        listener.start()
        self._listener = listener

    def _key_down(self, key: object, at: float) -> None:
        last = self._down.get(key)
        self._down[key] = at
        if last is not None and at - last < REPEAT_GAP_S:
            return  # held: the system repeats it
        if key == self._stage_key:
            self._hold.start()
        elif key in self._bindings:
            self._bindings[key].emit()

    def _key_up(self, key: object) -> None:
        self._down.pop(key, None)
        if key == self._stage_key and self._hold.isActive():
            self._hold.stop()
            self.stage.emit()

    def stop(self) -> None:
        self._hold.stop()
        if self._listener is not None:
            self._listener.stop()  # type: ignore[attr-defined]
            self._listener = None
