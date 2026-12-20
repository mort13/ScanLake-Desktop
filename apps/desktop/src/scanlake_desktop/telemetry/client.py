"""Reads the game's Game Telemetry stream on a thread of its own.

The game serves it on 127.0.0.1:2942 while Game Telemetry is on (Options > Comms, FOIP, VR & Head
Tracking); every call carries the player's passphrase as "authorization: Bearer <passphrase>".
The client keeps trying while the game is not running, slowly after a wrong passphrase (the game
blocks bursts of those), and starts afresh when the passphrase changes. It only reads the stream:
it never triggers game actions.

SCANLAKE_TELEMETRY_ADDR overrides the address; empty turns the client off (tests).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from enum import StrEnum
from typing import Any

from PySide6.QtCore import QObject, Signal

from scanlake_desktop.telemetry.decode import STREAM_METHOD, decode, message_class
from scanlake_desktop.telemetry.model import TelemetryFrame

log = logging.getLogger(__name__)

DEFAULT_ADDRESS = "127.0.0.1:2942"
EMIT_EVERY_S = 1.0  # an unchanged frame is passed on this often: the app's sign of life


class Status(StrEnum):
    OFF = "off"  # turned off in the settings (or no address)
    NO_PASSPHRASE = "no_passphrase"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    NOT_RUNNING = "not_running"  # nothing listens: game closed, or Game Telemetry off
    WRONG_PASSPHRASE = "wrong_passphrase"
    BUSY = "busy"  # too many wrong passphrases: the game waits a second
    ERROR = "error"


# Seconds before the next try after a stream ended this way
RETRY_S = {
    Status.CONNECTED: 1.0,  # the stream ended (or was restarted on purpose)
    Status.NOT_RUNNING: 5.0,
    Status.WRONG_PASSPHRASE: 20.0,
    Status.BUSY: 2.0,
    Status.ERROR: 10.0,
}


def default_address() -> str:
    return os.environ.get("SCANLAKE_TELEMETRY_ADDR", DEFAULT_ADDRESS).strip()


class TelemetryClient(QObject):
    frame = Signal(object)  # TelemetryFrame: when it changes, and at least every EMIT_EVERY_S
    status = Signal(object, str)  # Status, detail (an error message, or "")

    def __init__(self, address: str | None = None) -> None:
        super().__init__()
        self.address = default_address() if address is None else address
        self.current = Status.OFF
        self._lock = threading.Lock()
        self._enabled = False
        self._passphrase = ""
        self._generation = 0  # bumped by each new configuration: a running stream restarts
        self._call: Any = None
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    # -- any thread -----------------------------------------------------------

    def configure(self, enabled: bool, passphrase: str) -> None:
        enabled = enabled and bool(self.address)
        with self._lock:
            if (enabled, passphrase) == (self._enabled, self._passphrase):
                return
            self._enabled, self._passphrase = enabled, passphrase
            self._generation += 1
            call = self._call
        if call is not None:
            call.cancel()  # its thread starts afresh with the new passphrase
        self._wake.set()
        if self._thread is None and enabled:
            self._thread = threading.Thread(target=self._run, name="game-telemetry", daemon=True)
            self._thread.start()
        elif not enabled and self._thread is None:
            self._set(Status.OFF)

    def stop(self) -> None:
        self._stopping.set()
        with self._lock:
            call = self._call
        if call is not None:
            call.cancel()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # -- the client's thread --------------------------------------------------

    def _set(self, status: Status, detail: str = "") -> None:
        if status != self.current or detail:
            self.current = status
            if not self._stopping.is_set():
                self.status.emit(status, detail)

    def _run(self) -> None:
        while not self._stopping.is_set():
            with self._lock:
                enabled, passphrase, generation = self._enabled, self._passphrase, self._generation
            if not enabled or not passphrase:
                self._set(Status.OFF if not enabled else Status.NO_PASSPHRASE)
                self._wake.wait()
                self._wake.clear()
                continue
            outcome = self._stream(passphrase, generation)
            if self._wake.wait(RETRY_S.get(outcome, 5.0)):
                self._wake.clear()

    def _stream(self, passphrase: str, generation: int) -> Status:
        """One connection, until it ends; the status it ended in."""
        import grpc

        request_type = message_class("TelemetryStreamRequest")
        response_type = message_class("TelemetryStreamResponse")
        self._set(Status.CONNECTING)
        channel = grpc.insecure_channel(self.address)
        try:
            stream = channel.unary_stream(
                STREAM_METHOD,
                request_serializer=request_type.SerializeToString,
                response_deserializer=response_type.FromString,
            )
            call = stream(request_type(), metadata=(("authorization", f"Bearer {passphrase}"),))
            with self._lock:
                self._call = call
                restart = generation != self._generation or self._stopping.is_set()
            if restart:
                call.cancel()
            last: TelemetryFrame | None = None
            last_t = 0.0
            for message in call:
                frame = decode(message)
                if self.current != Status.CONNECTED:
                    self._set(Status.CONNECTED)
                now = time.monotonic()
                if frame != last or now - last_t >= EMIT_EVERY_S:
                    last, last_t = frame, now
                    if not self._stopping.is_set():
                        self.frame.emit(frame)
            self._set(Status.CONNECTING)
            return Status.CONNECTED
        except grpc.RpcError as err:
            code = err.code()  # type: ignore[attr-defined]
            if code == grpc.StatusCode.CANCELLED:  # a new passphrase, or stopping
                return Status.CONNECTED
            status = {
                grpc.StatusCode.UNAVAILABLE: Status.NOT_RUNNING,
                grpc.StatusCode.UNAUTHENTICATED: Status.WRONG_PASSPHRASE,
                grpc.StatusCode.RESOURCE_EXHAUSTED: Status.BUSY,
            }.get(code, Status.ERROR)
            detail = "" if status != Status.ERROR else f"{code.name}: {err.details()}"  # type: ignore[attr-defined]
            if status == Status.ERROR:
                log.warning("game telemetry: %s", detail)
            self._set(status, detail)
            return status
        except Exception as err:  # e.g. a frame this schema cannot read after a patch
            log.exception("game telemetry stream failed")
            self._set(Status.ERROR, str(err))
            return Status.ERROR
        finally:
            with self._lock:
                self._call = None
            channel.close()
