"""The game's Game Telemetry stream: decoding, what ScanLake makes of it, the client against a
stand-in game server, the capture loop's pause and the app following the game."""

from __future__ import annotations

import queue
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scanlake_desktop.telemetry.decode import decode, message_class
from scanlake_desktop.telemetry.model import (
    Place,
    TelemetryFrame,
    Vehicle,
    describe,
    game_location,
    hud_idle_reason,
    ship_key,
)

SHIPS = [("mole", "Mole"), ("golem", "Golem"), ("prospector", "Prospector"), ("hyun", "Hyun")]
WELLS = {
    "Stanton": ["Deep Space", "Microtech", "Crusader", "Daymar", "Yela Belt"],
    "Nyx": ["Deep Space", "Nyx I", "Nyx II", "Keeger Ring"],
}


def _response(**kwargs: Any) -> Any:
    """A TelemetryStreamResponse like the one the game sent in the Prospector on Nyx I."""
    msg: Any = message_class("TelemetryStreamResponse")()
    msg.header.sequence = kwargs.get("sequence", 1)
    msg.game.state = kwargs.get("game_state", 3)  # IN_GAME
    msg.game.game_mode = "SC_Default"
    msg.game.debug.shard_id = "pub_euw1b_13459838_100"
    state = msg.actor.state
    state.locomotion = 3  # SEATED
    state.crew_role = 1  # PILOT
    state.seat_name = "MISC_Prospector_SCItem_Seat_1009415726624"
    state.operator_mode = kwargs.get("operator_mode", 7)  # MINING
    state.player_name = "someone"
    state.uec_balance = 123456
    state.crime_stat = 2
    for place_id, name in kwargs.get(
        "location", [("NyxSolarSystem", "Nyx System"), ("NyxStar", "Nyx"), ("Nyx1", "Nyx I")]
    ):
        place = state.location.hierarchy.add()
        place.id, place.display_name = place_id, name
    state.location.jurisdiction.id = "UnclaimedSpace"
    state.location.jurisdiction.display_name = "Ungoverned"
    vs = msg.vehicle.state
    vs.name, vs.class_name = "MISC Prospector", "MISC_Prospector"
    vs.manufacturer = "Musashi Industrial & Starflight Concern"
    vs.type = 1
    vs.quantum_travel.state = kwargs.get("quantum", 2)  # IDLE
    return msg


# -- decoding -----------------------------------------------------------------------------------


def test_decodes_a_frame_from_the_game() -> None:
    frame = decode(_response())
    assert frame == TelemetryFrame(
        game_state="IN_GAME",
        has_actor=True,
        operator_mode="MINING",
        locomotion="SEATED",
        crew_role="PILOT",
        location=(
            Place("NyxSolarSystem", "Nyx System"),
            Place("NyxStar", "Nyx"),
            Place("Nyx1", "Nyx I"),
        ),  # fmt: skip
        jurisdiction=Place("UnclaimedSpace", "Ungoverned"),
        vehicle=Vehicle(
            "MISC Prospector", "MISC_Prospector", "Musashi Industrial & Starflight Concern"
        ),
        quantum="IDLE",
        shard="pub_euw1b_13459838_100",
    )
    # The player's handle, aUEC and CrimeStat are never part of it
    assert "someone" not in repr(frame) and "123456" not in repr(frame)


def test_decodes_an_empty_frame_and_unknown_enum_values() -> None:
    assert decode(message_class("TelemetryStreamResponse")()) == TelemetryFrame()
    frame = decode(_response(operator_mode=42))  # a mode a later game adds
    assert frame.operator_mode == "#42"
    assert hud_idle_reason(frame) == ""  # unknown: keep reading


def test_round_trips_through_the_wire_format() -> None:
    response_type = message_class("TelemetryStreamResponse")
    wire = _response(operator_mode=8, quantum=4).SerializeToString()
    frame = decode(response_type.FromString(wire))
    assert (frame.operator_mode, frame.quantum) == ("QUANTUM_NAVIGATION", "TRAVELING")


# -- rules --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        (TelemetryFrame(game_state="IN_GAME", has_actor=True, operator_mode="MINING"), ""),
        (
            TelemetryFrame(game_state="IN_GAME", has_actor=True, operator_mode="SCANNING"),
            "scanning mode",
        ),
        (TelemetryFrame(game_state="IN_GAME", has_actor=True, operator_mode=None), ""),
        (TelemetryFrame(game_state="", has_actor=True, operator_mode=""), ""),
        (
            TelemetryFrame(
                game_state="IN_GAME", has_actor=True, operator_mode="QUANTUM_NAVIGATION"
            ),
            "quantum navigation mode",
        ),
        (
            TelemetryFrame(game_state="IN_GAME", has_actor=True, operator_mode="COMBAT"),
            "combat mode",
        ),
        (
            TelemetryFrame(
                game_state="IN_GAME", has_actor=True, menu_open=True, operator_mode="MINING"
            ),
            "the game menu is open",
        ),
        (TelemetryFrame(game_state="IN_GAME", has_actor=False), "no player in the game yet"),
        (TelemetryFrame(game_state="LOADING"), "the game is loading"),
        (TelemetryFrame(game_state="FRONT_END"), "the game is in its main menu"),
    ],
)
def test_the_scan_panel_is_read_only_while_it_can_be_shown(
    frame: TelemetryFrame, reason: str
) -> None:
    assert hud_idle_reason(frame) == reason


def _at(*places: tuple[str, str]) -> TelemetryFrame:
    return TelemetryFrame(location=tuple(Place(i, n) for i, n in places))


def test_location_maps_to_scanlake_systems_and_bodies() -> None:
    surface = _at(("NyxSolarSystem", "Nyx System"), ("NyxStar", "Nyx"), ("Nyx1", "Nyx I"))
    assert game_location(surface, WELLS) == ("Nyx", "Nyx I")
    # At the quantum drop point only the system is in the chain
    assert game_location(_at(("NyxSolarSystem", "Nyx System")), WELLS) == ("Nyx", "")
    # A moon wins over its planet; the case of the game's names does not matter
    moon = _at(("StantonSolarSystem", "Stanton System"), ("StantonStar", "Stanton"),
               ("Stanton2", "Crusader"), ("Stanton2b", "Daymar"))  # fmt: skip
    assert game_location(moon, WELLS) == ("Stanton", "Daymar")
    assert game_location(_at(("x", "Stanton System"), ("y", "microTech")), WELLS) == (
        "Stanton", "Microtech",
    )  # fmt: skip
    # A local place under a body keeps the body; unknown systems give nothing
    station = _at(("x", "Stanton System"), ("y", "Crusader"), ("z", "Seraphim Station"))
    assert game_location(station, WELLS) == ("Stanton", "Crusader")
    assert game_location(_at(("CastraSolarSystem", "Castra System")), WELLS) is None
    assert game_location(TelemetryFrame(), WELLS) is None


def test_vehicle_picks_the_ship_profile() -> None:
    def key(class_name: str, name: str = "") -> str | None:
        return ship_key(Vehicle(name, class_name, ""), SHIPS)

    assert key("MISC_Prospector", "MISC Prospector") == "prospector"
    assert key("ARGO_MOLE") == "mole"
    assert key("ARGO_MOLE_Carbon") == "mole"
    assert key("DRAK_Golem_OX") == "golem"
    assert key("GATC_Hyun", "Gatac Hyun") == "hyun"
    assert key("DRAK_Cutlass_Black") is None
    assert key("ARGO_MOLEST") is None  # whole words only
    assert ship_key(None, SHIPS) is None


def test_describe_for_the_status_bar() -> None:
    assert describe(decode(_response())) == "MISC Prospector · Nyx I · mining"
    travel = TelemetryFrame(
        has_actor=True, vehicle=Vehicle("MISC Prospector", "MISC_Prospector", ""),
        location=(Place("NyxSolarSystem", "Nyx System"),), quantum="TRAVELING",
        quantum_destination=Place("Nyx1", "Nyx I"), operator_mode="QUANTUM_NAVIGATION",
    )  # fmt: skip
    assert describe(travel) == "MISC Prospector · Nyx System · quantum to Nyx I"
    assert describe(TelemetryFrame(game_state="FRONT_END")) == "main menu"
    assert describe(TelemetryFrame(has_actor=True)) == "in game"


# -- the client, against a stand-in game ----------------------------------------------------------


class FakeGame:
    """A gRPC server like the game's: checks the passphrase and streams queued frames."""

    def __init__(self, passphrase: str) -> None:
        import grpc

        self.passphrase = passphrase
        self.frames: queue.Queue[Any] = queue.Queue()
        self.connections = 0
        request_type = message_class("TelemetryStreamRequest")
        response_type = message_class("TelemetryStreamResponse")
        handler = grpc.method_handlers_generic_handler(
            "sc.game.telemetry.v1.GameTelemetryService",
            {
                "TelemetryStream": grpc.unary_stream_rpc_method_handler(
                    self._stream,
                    request_deserializer=request_type.FromString,
                    response_serializer=response_type.SerializeToString,
                )
            },
        )
        from concurrent.futures import ThreadPoolExecutor

        self.server = grpc.server(ThreadPoolExecutor(max_workers=4))
        self.server.add_generic_rpc_handlers((handler,))
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self.port}"

    def _stream(self, _request: Any, context: Any) -> Iterator[Any]:
        import grpc

        auth = dict(context.invocation_metadata()).get("authorization")
        if auth != f"Bearer {self.passphrase}":
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or wrong telemetry passphrase.")
        self.connections += 1
        while context.is_active():
            try:
                yield self.frames.get(timeout=0.05)
            except queue.Empty:
                continue

    def close(self) -> None:
        self.server.stop(grace=None)


@pytest.fixture
def game() -> Iterator[FakeGame]:
    fake = FakeGame("canal-test-koala")
    yield fake
    fake.close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _client(address: str) -> tuple[Any, list[Any], list[Any]]:
    from scanlake_desktop.telemetry.client import TelemetryClient

    client = TelemetryClient(address)
    frames: list[Any] = []
    statuses: list[Any] = []
    client.frame.connect(frames.append)
    client.status.connect(lambda status, _detail: statuses.append(status))
    return client, frames, statuses


def test_client_streams_frames_with_the_passphrase(qtbot: Any, game: FakeGame) -> None:
    from scanlake_desktop.telemetry.client import Status

    client, frames, statuses = _client(game.address)
    try:
        client.configure(True, "canal-test-koala")
        game.frames.put(_response(sequence=1))
        game.frames.put(_response(sequence=2))  # the same content: passed on once
        game.frames.put(_response(sequence=3, operator_mode=6))
        qtbot.waitUntil(lambda: len(frames) >= 2, timeout=5000)
        assert Status.CONNECTED in statuses
        assert [f.operator_mode for f in frames[:2]] == ["MINING", "SCANNING"]
    finally:
        client.stop()


def test_client_reports_a_wrong_passphrase_and_retries_with_a_new_one(
    qtbot: Any, game: FakeGame
) -> None:
    from scanlake_desktop.telemetry.client import Status

    client, frames, statuses = _client(game.address)
    try:
        client.configure(True, "wrong")
        qtbot.waitUntil(lambda: Status.WRONG_PASSPHRASE in statuses, timeout=5000)
        assert game.connections == 0
        client.configure(True, "canal-test-koala")  # no 20 s wait: a new passphrase tries now
        game.frames.put(_response())
        qtbot.waitUntil(lambda: bool(frames), timeout=5000)
        assert statuses[-1] == Status.CONNECTED
    finally:
        client.stop()


def test_client_without_a_game_or_passphrase(qtbot: Any) -> None:
    from scanlake_desktop.telemetry.client import Status, TelemetryClient

    client, _frames, statuses = _client(f"127.0.0.1:{_free_port()}")
    try:
        client.configure(True, "")
        qtbot.waitUntil(lambda: Status.NO_PASSPHRASE in statuses, timeout=5000)
        client.configure(True, "canal-test-koala")
        qtbot.waitUntil(lambda: Status.NOT_RUNNING in statuses, timeout=10000)
        client.configure(False, "canal-test-koala")
        qtbot.waitUntil(lambda: statuses[-1] == Status.OFF, timeout=5000)
    finally:
        client.stop()
    off = TelemetryClient("")  # SCANLAKE_TELEMETRY_ADDR="" (tests): never connects
    off.configure(True, "canal-test-koala")
    assert off.current == Status.OFF and off._thread is None


def test_client_stops_while_streaming(qtbot: Any, game: FakeGame) -> None:
    import time

    client, frames, _statuses = _client(game.address)
    client.configure(True, "canal-test-koala")
    game.frames.put(_response())
    qtbot.waitUntil(lambda: bool(frames), timeout=5000)
    started = time.monotonic()
    client.stop()
    assert time.monotonic() - started < 2.0
    assert client._thread is not None and not client._thread.is_alive()


# -- the capture loop ---------------------------------------------------------------------------


def test_capture_loop_pauses_while_the_panel_cannot_show(profiles: dict[str, Any]) -> None:
    from scanlake_desktop.capture.source import Monitor
    from scanlake_desktop.worker.pipeline_worker import (
        LiveState,
        PipelineWorker,
        WorkerConfig,
        _Loop,
    )

    worker = PipelineWorker()  # not started: the loop runs on this thread
    loop = _Loop(worker)
    loop.config = WorkerConfig(
        hud=profiles["prospector"], ship="prospector", templates={}, models_dir=Path("."),
        backend="ort-cpu", auto_backend=None, monitor=Monitor(1, 0, 0, 2560, 1440),
        manual_region=None,
    )  # fmt: skip
    loop.recognizer = object()  # type: ignore[assignment]  # never used while paused

    def no_tick() -> bool:
        raise AssertionError("the scan panel was read while paused")

    loop._tick = no_tick  # type: ignore[method-assign]
    states: list[LiveState] = []

    def seen(state: LiveState) -> None:
        states.append(state)
        worker._commands.put(("stop", None))

    worker.live.connect(seen)  # same thread: called at once
    worker.set_idle("quantum navigation mode")
    fallback = threading.Timer(5.0, lambda: worker._commands.put(("stop", None)))
    fallback.start()
    try:
        loop.run()
    finally:
        fallback.cancel()
    assert states and states[0].idle == "quantum navigation mode" and not states[0].locked
    assert states[0].readings == {}


# -- settings and the app -----------------------------------------------------------------------


def test_game_settings_round_trip(qtbot: Any) -> None:
    from scanlake_desktop.capture.source import Monitor
    from scanlake_desktop.settings import Settings
    from scanlake_desktop.ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog(
        Settings(), [Monitor(1, 0, 0, 800, 600)], [], "",
        telemetry_passphrase="old-pass", telemetry_status="not running",
    )  # fmt: skip
    qtbot.addWidget(dialog)
    assert dialog.passphrase.text() == "old-pass"
    assert dialog.telemetry_status.text() == "not running"
    result = dialog.result_settings()
    assert result.telemetry and result.telemetry_follow and result.telemetry_gate
    dialog.passphrase.setText("  canal-trophy-new  ")
    dialog.telemetry_gate.setChecked(False)
    assert dialog.result_passphrase() == "canal-trophy-new"
    assert not dialog.result_settings().telemetry_gate


def test_passphrase_lives_in_the_credential_store(memory_keyring: dict[Any, str]) -> None:
    from scanlake_desktop.telemetry.passphrase import ACCOUNT, SERVICE, PassphraseStore

    store = PassphraseStore()
    assert store.get() == ""
    store.set("canal-trophy-koala")
    assert memory_keyring[SERVICE, ACCOUNT] == "canal-trophy-koala"
    assert PassphraseStore().get() == "canal-trophy-koala"
    store.set("")
    assert (SERVICE, ACCOUNT) not in memory_keyring


def test_app_follows_the_game(qtbot: Any, app_env: Path) -> None:
    from scanlake_desktop.app import DesktopApp
    from scanlake_desktop.capture.source import write_image
    from scanlake_desktop.settings import Settings
    from scanlake_desktop.telemetry.client import Status

    frame = app_env / "replay" / "blank.png"
    write_image(frame, np.zeros((1440, 2560, 3), np.uint8))
    settings = Settings(backend="ort-cpu", ship="mole", beep=False, system="Stanton",
                        gravity_well="Daymar", region="")  # fmt: skip
    app = DesktopApp(settings, replay=[frame])
    qtbot.addWidget(app.window)
    try:
        assert not app.window.telemetry_status.isHidden()  # on by default (address off here)
        app.on_game_status(Status.CONNECTED, "")
        app.on_game_frame(decode(_response(operator_mode=8)))  # quantum navigation
        bar = app.window.session_bar
        assert bar.ship_key == "prospector" and app.settings.ship == "prospector"
        assert bar.location()[:2] == ("Nyx", "Nyx I")
        assert app.settings.gravity_well == "Nyx I"
        assert app.game_idle == "quantum navigation mode"
        assert (
            app.window.telemetry_status.text()
            == "Game: MISC Prospector · Nyx I · quantum navigation"
        )

        # A ship picked by hand stays until the game reports another one
        bar.set_ship("golem")
        app.on_game_frame(decode(_response()))  # mining
        assert app.settings.ship == "golem" and app.game_idle == ""

        # Away from the planet the body is kept
        app.on_game_frame(decode(_response(location=[("NyxSolarSystem", "Nyx System")])))
        assert bar.location()[:2] == ("Nyx", "Nyx I")

        # Without telemetry (or with the gate off) the panel is always read
        app.on_game_frame(decode(_response(operator_mode=3)))  # combat
        assert app.game_idle == "combat mode"
        app.on_game_status(Status.NOT_RUNNING, "")
        assert app.game_idle == "" and app.game_frame is None
        assert app.window.telemetry_status.text() == "Game: not running, or Game Telemetry off"
    finally:
        app.stop()
