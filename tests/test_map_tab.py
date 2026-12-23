"""The Map tab: this PC's scans from SQLite, everyone's uploads and textures from the Dashboard
(Analysts only), the panel and its controller."""

from __future__ import annotations

import io
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import respx
from PySide6.QtCore import QBuffer, QEvent, QIODevice, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QHelpEvent, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication, QToolTip

from scanlake_core.domain.capture import Capture, FieldValue
from scanlake_core.domain.crew import CrewSpot
from scanlake_core.domain.planet_map import ScanPosition
from scanlake_core.domain.position import Position, ZonePosition
from scanlake_desktop.auth.client import Me
from scanlake_desktop.db.database import Database
from scanlake_desktop.map_controller import MapController
from scanlake_desktop.services.map_data import MapDataClient, MapDataError
from scanlake_desktop.ui import style
from scanlake_desktop.ui.map_panel import (
    MapPanel,
    NameTag,
    deposit_colors,
    point_tooltip,
    scene_pos,
)

DASHBOARD = "https://dashboard.test"
TOKEN = "t" * 43
R_PYRO1 = 411_900.0
R_CALLIOPE = 240_500.0


def _position(zone: str, x: float, y: float, z: float) -> Position:
    return Position(
        zones=(
            ZonePosition(0, "MISC_Prospector_915731471510", 0.0, 9.7, 0.4),
            ZonePosition(1, zone, x, y, z),
            ZonePosition(2, "SolarSystem_906804811333", 1e9, 2e9, 3e3),
        )
    )


def _save(db: Database, session: str, cluster: str, deposit: str, position: Position | None) -> str:
    capture_id = str(uuid.uuid4())
    db.save_capture(
        Capture(
            capture_id=capture_id,
            session_id=session,
            cluster_id=cluster,
            timestamp="2026-12-04T12:00:00.000Z",
            scan={"deposit": FieldValue(deposit), "volume": FieldValue("10")},
            position=position,
        )
    )
    return capture_id


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    database = Database(tmp_path / "scanlake.db")
    yield database
    database.close()


@pytest.fixture
def scans(db: Database) -> dict[str, str]:
    """Two clusters on Pyro I, one on Calliope, one in an asteroid field, one without position."""
    pyro = db.create_session("Pyro", "Pyro I", "", "prospector").session_id
    a = db.clusters(pyro)[0]
    b = db.new_cluster(pyro)
    ids = {
        "a1": _save(db, pyro, a, "Shale", _position("pyro1", R_PYRO1, 0, 0)),
        "a2": _save(db, pyro, a, "Shale", _position("pyro1", R_PYRO1, 50, 0)),
        "b1": _save(db, pyro, b, "Granite", _position("pyro1", 0, R_PYRO1, 0)),
        "field": _save(db, pyro, b, "Granite", _position("ab_mine_pyro_regionc_med_015", 1, 2, 3)),
        "none": _save(db, pyro, b, "Granite", None),
    }
    stanton = db.create_session("Stanton", "Calliope", "", "prospector").session_id
    c = db.clusters(stanton)[0]
    ids["c1"] = _save(
        db, stanton, c, "Iron", _position("OOC_Stanton_4a_Calliope", 0, 0, R_CALLIOPE)
    )
    deleted = _save(db, stanton, c, "Iron", _position("OOC_Stanton_4a_Calliope", 1, 1, R_CALLIOPE))
    db.delete_capture(deleted)
    return ids


# -- account --------------------------------------------------------------------------------


def test_me_reads_the_role() -> None:
    base = {"discord": {"id": "1", "username": "miner"}, "profile": {}}
    assert (Me.from_json(base).role, Me.from_json(base).is_analyst) == ("member", False)
    analyst = Me.from_json({**base, "role": "analyst", "isAnalyst": True})
    assert (analyst.role, analyst.is_analyst) == ("analyst", True)
    assert Me.from_json({**base, "isAnalyst": "yes"}).is_analyst is False
    assert Me.from_json(base).is_admin is False
    assert Me.from_json({**base, "isAdmin": True, "isAnalyst": True}).is_admin is True
    assert Me.from_json({**base, "isAdmin": "true"}).is_admin is False


# -- local scans ----------------------------------------------------------------------------


def test_map_scans_reads_every_zone_row_of_live_captures(
    db: Database, scans: dict[str, str]
) -> None:
    rows = db.map_scans()
    by_capture: dict[str, list[ScanPosition]] = {}
    for row in rows:
        by_capture.setdefault(row.capture_id, []).append(row)
    assert set(by_capture) == {scans[k] for k in ("a1", "a2", "b1", "field", "c1")}
    a1 = next(r for r in by_capture[scans["a1"]] if r.zone == "pyro1")
    assert (a1.deposit, a1.gravity_well, a1.own, a1.x) == ("Shale", "Pyro I", True, R_PYRO1)
    assert len(by_capture[scans["a1"]]) == 3  # one row per Zone line
    assert (
        next(r for r in by_capture[scans["c1"]] if r.zone.startswith("OOC")).gravity_well
        == "Calliope"
    )


# -- the Dashboard client -------------------------------------------------------------------


def _parquet(rows: list[dict[str, Any]]) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), sink)
    return sink.getvalue()


def _jpeg() -> bytes:
    image = QImage(8, 4, QImage.Format.Format_RGB32)
    image.fill(QColor("#336699"))
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "JPG")  # pyright: ignore[reportArgumentType, reportCallIssue]
    return bytes(buffer.data().data())


def _table(columns: str, *rows: tuple[Any, ...]) -> bytes:
    names = columns.split()
    return _parquet([dict(zip(names, row, strict=True)) for row in rows])


POSITIONS_PARQUET = _table(
    "capture_id zone_index zone pos_x pos_y pos_z",
    ("u1", 1, "pyro1", R_PYRO1, 0.0, 0.0),
    ("u1", 2, "SolarSystem_1", 1e9, 0.0, 0.0),
    ("u2", 1, "OOC_Stabton_4a_Calliope", 0.0, R_CALLIOPE, 0.0),
    ("gone", 1, "pyro1", 1.0, 2.0, 3.0),  # its scan was deleted
    ("u3", 1, "pyro1", None, 2.0, 3.0),  # unreadable number
)
T1 = datetime(2026, 11, 24, 10, 30, 5, 250_000, UTC)
SCANS_PARQUET = _table(
    "capture_id cluster_id timestamp user_name deposit gravity_well region volume",
    ("u1", "k1", T1, "DocBanzai99", "Shale", "Pyro I", "", 3.0),
    ("u2", None, T1, "Mort13", "Iron", "Calliope", None, 1.0),
    ("u3", "k3", T1, "Mort13", "Iron", "Pyro I", "", 1.0),
)


def _client(tmp_path: Path) -> MapDataClient:
    return MapDataClient(DASHBOARD, tmp_path / "maps", http=httpx.Client())


@respx.mock
def test_uploaded_scans_join_positions_to_their_scans(tmp_path: Path) -> None:
    positions = respx.get(f"{DASHBOARD}/api/derived/consolidated/positions.parquet").mock(
        return_value=httpx.Response(200, content=POSITIONS_PARQUET)
    )
    scans_route = respx.get(f"{DASHBOARD}/api/derived/consolidated/scans.parquet").mock(
        return_value=httpx.Response(200, content=SCANS_PARQUET)
    )
    rows = _client(tmp_path).uploaded_scans(TOKEN)
    # Every Zone line (the map keeps the planet ones, navigation all of them)
    assert [
        (r.capture_id, r.cluster_key, r.zone_index, r.zone, r.deposit, r.who) for r in rows
    ] == [
        ("u1", "k1", 1, "pyro1", "Shale", "DocBanzai99"),
        ("u1", "k1", 2, "SolarSystem_1", "Shale", "DocBanzai99"),
        ("u2", "u2", 1, "OOC_Stabton_4a_Calliope", "Iron", "Mort13"),
    ]
    assert {r.timestamp for r in rows} == {"2026-11-24T10:30:05.250Z"}
    assert not any(r.own for r in rows)
    # The bearer goes with the private file only
    assert positions.calls[0].request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert "Authorization" not in scans_route.calls[0].request.headers


@pytest.mark.parametrize(
    ("status", "message"),
    [(401, "Log in with Discord again"), (403, "For Analysts only"), (503, "HTTP 503")],
)
@respx.mock
def test_refusals_become_messages(tmp_path: Path, status: int, message: str) -> None:
    respx.get(f"{DASHBOARD}/api/derived/consolidated/positions.parquet").mock(
        return_value=httpx.Response(status, json={"error": "x"})
    )
    with pytest.raises(MapDataError, match=message):
        _client(tmp_path).uploaded_scans(TOKEN)


@respx.mock
def test_unreachable_dashboard(tmp_path: Path) -> None:
    respx.get(f"{DASHBOARD}/api/derived/consolidated/positions.parquet").mock(
        side_effect=httpx.ConnectError("down")
    )
    with pytest.raises(MapDataError, match="unreachable"):
        _client(tmp_path).uploaded_scans(TOKEN)


@respx.mock
def test_textures_are_downloaded_once_and_can_be_forgotten(tmp_path: Path) -> None:
    route = respx.get(f"{DASHBOARD}/maps/pyro1.jpg").mock(
        return_value=httpx.Response(200, content=_jpeg())
    )
    client = _client(tmp_path)
    assert client.cached_texture("pyro1") is None
    path = client.texture("pyro1", TOKEN)
    assert path == tmp_path / "maps" / "pyro1.jpg" and path.read_bytes().startswith(b"\xff\xd8")
    assert client.texture("pyro1", TOKEN) == path
    assert route.call_count == 1
    assert route.calls[0].request.headers["Authorization"] == f"Bearer {TOKEN}"
    assert client.cached_texture("pyro1") == path

    client.forget_textures()
    assert client.cached_texture("pyro1") is None


@respx.mock
def test_texture_must_be_a_known_body_and_a_jpeg(tmp_path: Path) -> None:
    respx.get(f"{DASHBOARD}/maps/pyro1.jpg").mock(
        return_value=httpx.Response(200, content=b"<!doctype html>")
    )
    client = _client(tmp_path)
    with pytest.raises(MapDataError, match="not a JPEG"):
        client.texture("pyro1", TOKEN)
    assert client.cached_texture("pyro1") is None
    with pytest.raises(MapDataError, match="No texture"):
        client.texture("../secret", TOKEN)


def test_no_dashboard_configured(tmp_path: Path) -> None:
    with pytest.raises(MapDataError, match="No Dashboard"):
        MapDataClient("", tmp_path).uploaded_scans(TOKEN)


# -- panel and controller -------------------------------------------------------------------


def test_scene_pos_is_equirectangular() -> None:
    assert scene_pos(90, -180) == (0, 0)
    assert scene_pos(0, 0) == (1800, 900)
    assert scene_pos(-90, 180) == (3600, 1800)


class FakeClient:
    def __init__(self, uploads: list[ScanPosition] | Exception, texture: Path | None) -> None:
        self.uploads = uploads
        self.texture_path = texture
        self.calls: list[str] = []
        self.forgotten = False

    def uploaded_scans(self, token: str) -> list[ScanPosition]:
        self.calls.append(f"uploads {token}")
        if isinstance(self.uploads, Exception):
            raise self.uploads
        return self.uploads

    def cached_texture(self, body: str) -> Path | None:
        return None

    def texture(self, body: str, token: str) -> Path:
        self.calls.append(f"texture {body}")
        if self.texture_path is None:
            raise MapDataError("For Analysts only: ask an admin for the role")
        return self.texture_path

    def forget_textures(self) -> None:
        self.forgotten = True


def _now(fn: Callable[[], Any], done: Callable[[Any], None]) -> None:
    """run_in_background, but at once on this thread."""
    try:
        result = fn()
    except Exception as err:
        result = err
    done(result)


def _controller(qtbot: Any, db: Database, client: FakeClient) -> tuple[MapPanel, MapController]:
    panel = MapPanel()
    qtbot.addWidget(panel)
    controller = MapController(panel, db, client, lambda: TOKEN, run=_now)  # type: ignore[arg-type]
    return panel, controller


def test_member_sees_own_scans_on_a_plain_grid(
    qtbot: Any, db: Database, scans: dict[str, str]
) -> None:
    client = FakeClient([], None)
    panel, controller = _controller(qtbot, db, client)
    controller.reload_local()

    assert panel.body == "pyro1"  # the body with the most clusters
    assert [c.text() for c in panel.chip_group.buttons()] == ["Pyro I  2", "Calliope  1"]
    assert len(panel.view.dots) == 2
    assert panel.view.texture_item is None
    assert not panel.everyone_button.isEnabled()
    assert client.calls == []  # no texture, no uploads for a member
    assert "for Analysts" in panel.credit.text()
    assert "3 clusters on 2 bodies (this PC)" in panel.summary.text()

    panel.everyone_button.click()
    assert not panel.everyone and client.calls == []

    panel.pick("stanton4a")
    assert len(panel.view.dots) == 1
    assert "Iron" in panel.view.dots[0].toolTip()


def test_quantum_markers_for_everyone_and_a_button_hides_them(
    qtbot: Any, db: Database, scans: dict[str, str]
) -> None:
    panel, controller = _controller(qtbot, db, FakeClient([], None))
    controller.reload_local()
    panel.pick("stanton2b")  # Daymar: no scans here, but its markers
    tips = [item.toolTip() for item in panel.view.qt_items]
    assert any("<b>Kudre Ore</b>" in tip and "Quantum marker · outpost" in tip for tip in tips)
    count = len(panel.view.qt_items)
    assert count > 20
    assert f"{count} quantum markers" in panel.summary.text()
    assert f"quantum marker ({count})" in panel.legend.text()
    assert "Quantum markers from the game files" in panel.credit.text()
    assert all(item.zValue() < 3 for item in panel.view.qt_items)  # under the cluster dots

    panel.pick("nyx1")  # read from the PTU build: LIVE has no Nyx I yet
    assert len(panel.view.qt_items) == 25
    assert "Star Citizen PTU 5." in panel.credit.text()
    panel.pick("stanton2b")

    panel.qt_button.click()
    assert panel.view.qt_items == []
    assert "quantum marker" not in panel.legend.text()
    panel.qt_button.click()
    assert len(panel.view.qt_items) == count


def test_analyst_gets_textures_and_everyone(
    qtbot: Any, db: Database, scans: dict[str, str], tmp_path: Path
) -> None:
    texture = tmp_path / "pyro1.jpg"
    texture.write_bytes(_jpeg())
    uploads = [
        ScanPosition(scans["a1"], "a", "pyro1", R_PYRO1, 0, 0, "Shale", "Pyro I"),  # mine, uploaded
        ScanPosition("u1", "k1", "pyro1", 0, 0, R_PYRO1, "Gold", "Pyro I"),
        ScanPosition("u2", "k2", "pyro1", 0, -R_PYRO1, 0, "Gold", "Pyro I"),
    ]
    client = FakeClient(uploads, texture)
    panel, controller = _controller(qtbot, db, client)
    controller.reload_local()
    controller.set_analyst(True)  # logged in: everyone's scans are pulled at once

    assert client.calls == ["texture pyro1", f"uploads {TOKEN}"]
    assert panel.everyone and panel.everyone_button.isChecked() and panel.has_uploads
    assert panel.view.texture_item is not None
    assert "VerseGuide" in panel.credit.text()
    assert len(panel.view.dots) == 4  # a, b (mine) + k1, k2 (others); a1 counted once
    mine = {r.cluster_key for r in db.map_scans() if r.zone == "pyro1"}
    own = {d.data(0): "scanned here" in d.toolTip() for d in panel.view.dots}
    assert own == {**dict.fromkeys(mine, True), "k1": False, "k2": False}
    ring = {d.data(0): d.pen().color().name() for d in panel.view.dots}
    assert {ring[k] for k in mine} == {"#b8f0ff"} and ring["k1"] != "#b8f0ff"
    assert "everyone's uploads" in panel.summary.text()

    # Mine and back: the uploads stay, Refresh pulls them again
    panel.mine_button.click()
    assert len(panel.view.dots) == 2
    panel.everyone_button.click()
    assert client.calls.count(f"uploads {TOKEN}") == 1
    controller.refresh()
    assert client.calls.count(f"uploads {TOKEN}") == 2

    # Another body without a texture yet asks for one; a refusal shows as a note
    client.texture_path = None
    panel.pick("stanton4a")
    assert client.calls[-1] == "texture stanton4a"
    assert "Analysts only" in panel.credit.text()

    # Losing the role drops everything private
    controller.set_analyst(False)
    assert not panel.everyone and not panel.has_uploads
    assert panel.view.texture_item is None
    assert client.forgotten
    panel.pick("pyro1")
    assert len(panel.view.dots) == 2


def test_failed_uploads_show_a_notice(qtbot: Any, db: Database, scans: dict[str, str]) -> None:
    client = FakeClient(MapDataError("For Analysts only: ask an admin for the role"), None)
    panel, controller = _controller(qtbot, db, client)
    controller.set_analyst(True)  # the pull at login fails
    controller.reload_local()
    assert "For Analysts only" in panel.summary.text()
    assert panel.summary.property("role") == "issues"
    assert len(panel.view.dots) == 2  # still this PC's scans


def test_deposit_colours_and_tooltip() -> None:
    from scanlake_core.domain.planet_map import MapPoint

    points = [
        MapPoint("pyro1", "a", 1.5, -2.25, 1.0, 3, "Shale", "Pyro I", "", True),
        MapPoint("pyro1", "b", 0, 0, 1.0, 1, "Gold", "Pyro I", "", False),
        MapPoint("pyro1", "c", 0, 0, 1.0, 1, "Gold", "Pyro I", "", False),
        MapPoint("pyro1", "d", 0, 0, 1.0, 1, None, "", "", False),
    ]
    colors = deposit_colors(points)
    assert list(colors) == ["Gold", "Shale", "unknown deposit"]
    tip = point_tooltip(points[0])
    assert "<b>Shale</b>" in tip and "3 rocks · scanned here" in tip and "1.50°, -2.25°" in tip


# -- you, the old scans, navigation ---------------------------------------------------------


def _live(zone: str, x: float, y: float, z: float) -> Position:
    return _position(zone, x, y, z)


def _panel(qtbot: Any, db: Database, analyst: bool, uploads: list[ScanPosition] | None = None):
    client = FakeClient(uploads or [], None)
    panel, controller = _controller(qtbot, db, client)
    controller.reload_local()
    if analyst:
        controller.set_analyst(True)
    return panel, controller


def test_you_are_shown_and_followed_between_bodies(
    qtbot: Any, db: Database, scans: dict[str, str]
) -> None:
    panel, _ = _panel(qtbot, db, analyst=False)
    assert panel.you.text().startswith("You: no position yet")
    assert panel.view.me_item is None

    panel.pick("pyro1")
    panel.set_position(_live("OOC_Stanton_4a_Calliope", 0, 0, R_CALLIOPE))  # arriving there
    assert panel.body == "stanton4a"
    assert panel.you.text() == "You: Calliope · 90.00°, 0.00°"
    assert panel.view.me_item is not None
    assert (panel.view.me_item.pos().x(), panel.view.me_item.pos().y()) == scene_pos(90, 0)
    assert "◆" in panel.legend.text()

    panel.pick("pyro1")  # looking elsewhere: you are not drawn there, and it stays
    assert panel.view.me_item is None
    panel.set_position(_live("OOC_Stanton_4a_Calliope", 0, 1, R_CALLIOPE))
    assert panel.body == "pyro1"

    panel.set_position(_live("ab_mine_pyro_regionc_med_015", 1, 2, 3))
    assert panel.you.text() == "You: in ab_mine_pyro_regionc_med_015 (not a planet or moon)"
    panel.set_position(_live("pyro1", R_PYRO1, 0, 0))  # back on a body: shown again
    assert panel.body == "pyro1" and panel.view.me_item is not None

    space = Position(zones=(ZonePosition(0, "SolarSystem_1", 1e9, 0, 0),))
    panel.set_position(space)
    assert panel.you.text() == "You: in open space, not near a planet or moon"
    assert panel.view.me_item is None
    panel.set_position(None)  # a read without the debug text: the last place stays
    assert "open space" in panel.you.text()


def test_crew_shows_on_their_body_and_dims_when_old(qtbot: Any, db: Database) -> None:
    panel, _ = _panel(qtbot, db, analyst=False)
    now = time.time()
    al = CrewSpot("al", "<b>Al</b>", "MOLE", "Calliope · 90.00°, 0.00°", "stanton4a", (90.0, 0.0),
                  now - 5)  # fmt: skip
    bo = CrewSpot("bo", "Bo", "", "Daymar · 1.00°, 2.00°", "stanton2b", (1.0, 2.0), now - 300)
    cy = CrewSpot("cy", "Cy", "", "in open space, not near a planet or moon", None, None, now)
    panel.pick("stanton4a")
    panel.set_crew([al, bo, cy])
    diamond, label = panel.view.crew_items
    assert (diamond.pos().x(), diamond.pos().y()) == scene_pos(90, 0)
    assert isinstance(label, NameTag) and label.name == "<b>Al</b>"  # drawn as plain text
    assert "&lt;b&gt;Al&lt;/b&gt;" in diamond.toolTip() and "MOLE" in diamond.toolTip()
    assert diamond.pen().color() == QColor(style.CYAN)  # type: ignore[attr-defined]
    assert "crew (1)" in panel.legend.text()
    line = panel.crew_line.text()
    assert "&lt;b&gt;Al&lt;/b&gt;" in line and "open space" in line
    assert 'href="stanton2b"' in line and "(position 5 min old)" in line
    assert 'href="stanton4a"' not in line  # shown already

    panel.crew_line.linkActivated.emit("stanton2b")  # Bo's body, Bo dimmed
    assert panel.body == "stanton2b"
    (diamond, _) = panel.view.crew_items
    assert diamond.pen().color() == QColor(style.TEXT_SUBTLE)  # type: ignore[attr-defined]
    assert "position 5 min old" in diamond.toolTip()

    panel.set_crew([])
    assert panel.view.crew_items == [] and not panel.crew_line.isVisibleTo(panel)
    assert "crew" not in panel.legend.text()


def test_members_get_no_old_scans(qtbot: Any, db: Database, scans: dict[str, str]) -> None:
    panel, _ = _panel(qtbot, db, analyst=False)
    assert not panel.picker.isVisibleTo(panel) and panel.targets == []
    received: list[object] = []
    panel.navigate_requested.connect(received.append)
    panel.view.dot_clicked.emit(panel.view.dots[0].data(0))
    assert panel.selected is None and received == []


def test_analyst_picks_an_old_scan_and_navigates(
    qtbot: Any, db: Database, scans: dict[str, str]
) -> None:
    uploads = [
        ScanPosition("u1", "k1", "pyro1", 0, 0, R_PYRO1, "Gold", "Pyro I",
                     zone_index=1, timestamp="2026-12-05T10:00:00.000Z", who="DocBanzai99"),
        ScanPosition("u2", "k2", "ab_mine_stanton4_med_003", 9e3, 0, 0, "Iron", "Calliope",
                     zone_index=1, timestamp="2026-11-01T10:00:00.000Z", who="Mort13"),
    ]  # fmt: skip
    panel, _ = _panel(qtbot, db, analyst=True, uploads=uploads)
    picker = panel.picker
    assert picker.isVisibleTo(panel)
    # Every cluster with a position, newest first: own ones too, and the field ones
    keys = [picker.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(picker.list.count())]
    assert keys[0] == "k1" and set(keys) >= {"k1", "k2"} and len(keys) == len(panel.targets)
    assert picker.list.item(0).text() == "Gold · 1 rock\nPyro I · 2026-12-05 · DocBanzai99"
    assert not picker.go.isEnabled()

    picker.search.setText("iron calliope")
    assert picker.list.count() == 2  # the field upload, and this PC's Calliope cluster
    picker.search.clear()

    # Picking one in the list shows its body and rings it
    panel.pick("stanton4a")
    picker.list.setCurrentRow(0)
    assert panel.selected == "k1" and panel.body == "pyro1" and picker.go.isEnabled()
    assert panel.view.selected_item is not None

    received: list[Any] = []
    panel.navigate_requested.connect(received.append)
    picker.go.click()
    assert [t.key for t in received] == ["k1"]

    # A click on a dot picks it in the list
    mine = next(d.data(0) for d in panel.view.dots if d.data(0) != "k1")
    panel.view.dot_clicked.emit(mine)
    assert panel.selected == mine and picker.key == mine
    assert picker.list.currentItem().data(Qt.ItemDataRole.UserRole) == mine

    # The navigation line, the target ring and the route from you
    panel.set_position(_live("pyro1", R_PYRO1, 0, 0))
    stops: list[bool] = []
    panel.stop_requested.connect(lambda: stops.append(True))
    panel.show_navigation("k1", "Gold · 1 rock · Pyro I")
    assert panel.nav_row.isVisibleTo(panel)
    assert panel.nav_text.text().startswith("Navigating to Gold · 1 rock · Pyro I: no position")
    assert panel.view.target_item is not None and panel.view.route_item is not None
    panel.stop_button.click()
    assert stops == [True]
    panel.show_navigation(None)
    assert not panel.nav_row.isVisibleTo(panel) and panel.view.target_item is None


def test_the_old_scans_filter_narrows_the_map(
    qtbot: Any, db: Database, scans: dict[str, str]
) -> None:
    panel, _ = _panel(qtbot, db, analyst=True)
    search = panel.picker.search
    assert panel.body == "pyro1" and len(panel.view.dots) == 2
    shale = next(d for d in panel.view.dots if "Shale" in d.toolTip()).brush().color().name()

    search.setText("shale")
    assert [d.toolTip().split("<br>")[0] for d in panel.view.dots] == ["<b>Shale</b>"]
    assert panel.view.dots[0].brush().color().name() == shale  # colours stay put
    assert [c.text() for c in panel.chip_group.buttons()] == ["Pyro I  1"]
    assert "Pyro I: 1 of 2 clusters match the filter" in panel.summary.text()
    assert "Shale (1)" in panel.legend.text() and "Granite" not in panel.legend.text()

    search.setText("iron")  # nothing on Pyro I: the map goes where the matches are
    assert panel.body == "stanton4a" and len(panel.view.dots) == 1
    assert [c.text() for c in panel.chip_group.buttons()] == ["Calliope  1"]

    search.clear()
    assert panel.body == "stanton4a"
    assert [c.text() for c in panel.chip_group.buttons()] == ["Pyro I  2", "Calliope  1"]
    panel.pick("pyro1")
    assert len(panel.view.dots) == 2 and "match the filter" not in panel.summary.text()


def test_members_have_no_filter(qtbot: Any, db: Database, scans: dict[str, str]) -> None:
    panel, _ = _panel(qtbot, db, analyst=False)
    panel.picker.search.setText("shale")  # the list is hidden, and so is its filter
    assert len(panel.view.dots) == 2


def _move(panel: MapPanel, at: QPoint, buttons: Qt.MouseButton = Qt.MouseButton.NoButton) -> None:
    viewport = panel.view.viewport()
    QApplication.sendEvent(
        viewport,
        QMouseEvent(
            QEvent.Type.MouseMove, QPointF(at), QPointF(viewport.mapToGlobal(at)),
            Qt.MouseButton.NoButton, buttons, Qt.KeyboardModifier.NoModifier,
        ),
    )  # fmt: skip


def test_tooltips_show_at_once_without_the_focus(
    qtbot: Any, db: Database, scans: dict[str, str]
) -> None:
    """Qt's own tooltips wait 0.7 s and need the active window: with the game in front, the
    map showed none."""
    panel, _ = _panel(qtbot, db, analyst=True)
    panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    panel.resize(1200, 800)
    panel.show()
    view = panel.view
    effects = (Qt.UIEffect.UI_FadeTooltip, Qt.UIEffect.UI_AnimateTooltip)
    was = [QApplication.isEffectEnabled(e) for e in effects]
    for effect in effects:  # shown at once, not faded in by a timer
        QApplication.setEffectEnabled(effect, False)
    try:
        panel.pick("stanton2b")
        marker = next(m for m in view.qt_items if "<b>Kudre Ore</b>" in m.toolTip())
        at = view.mapFromScene(marker.pos())
        _move(panel, at + QPoint(2, 1))  # a few pixels off still counts
        assert QToolTip.isVisible() and "Kudre Ore" in QToolTip.text()

        empty = view.mapFromScene(*scene_pos(87, -170))
        assert view.tip_at(empty) == ""
        _move(panel, empty)
        qtbot.waitUntil(lambda: not QToolTip.isVisible(), timeout=2000)  # Qt hides after 0.3 s
        _move(panel, at, buttons=Qt.MouseButton.LeftButton)  # dragging the map
        assert not QToolTip.isVisible()

        # A dot inside the picked cluster's ring: the dot's tooltip, and the ring's line
        panel.pick("pyro1")
        dot = next(d for d in view.dots if "Shale" in d.toolTip())
        panel.picker.select(dot.data(0))
        panel._target_picked(dot.data(0))
        at = view.mapFromScene(dot.pos())
        _move(panel, at)
        assert "<b>Shale</b>" in QToolTip.text() and "Picked in the list" in QToolTip.text()
        # Qt's own late tooltip event shows the same
        QToolTip.hideText()
        QApplication.sendEvent(
            view.viewport(), QHelpEvent(QEvent.Type.ToolTip, at, view.viewport().mapToGlobal(at))
        )
        assert "<b>Shale</b>" in QToolTip.text() and "Picked in the list" in QToolTip.text()
    finally:
        QToolTip.hideText()
        for effect, on in zip(effects, was, strict=True):
            QApplication.setEffectEnabled(effect, on)


def _drag(panel: MapPanel, start: QPoint, end: QPoint) -> None:
    """Drags the map with the left button, in a few steps."""
    viewport = panel.view.viewport()

    def send(kind: QEvent.Type, at: QPoint, button: Qt.MouseButton, held: Qt.MouseButton) -> None:
        QApplication.sendEvent(
            viewport,
            QMouseEvent(kind, QPointF(at), QPointF(viewport.mapToGlobal(at)), button, held,
                        Qt.KeyboardModifier.NoModifier),
        )  # fmt: skip

    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    send(QEvent.Type.MouseButtonPress, start, left, left)
    for i in range(1, 5):
        send(QEvent.Type.MouseMove, start + (end - start) * (i / 4), none, left)
    send(QEvent.Type.MouseButtonRelease, end, left, none)


def test_the_map_wraps_round_in_longitude(qtbot: Any, db: Database, scans: dict[str, str]) -> None:
    from scanlake_desktop.ui.map_panel import WORLD, Echo

    panel, _ = _panel(qtbot, db, analyst=False)
    panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    panel.resize(1200, 800)
    panel.show()
    panel.pick("pyro1")
    view = panel.view
    px = 1 / view.transform().m11()  # scene units per pixel
    assert abs(view.middle() - WORLD / 2) < 2 * px  # 0° in the middle
    echoes = [item for item in view.scene().items() if isinstance(item, Echo)]
    assert sum(echo.source in view.dots for echo in echoes) == 2 * len(view.dots)

    # Dragged 700 px to the left: past 180°, and back in at −180° (a turn back, the same view)
    _drag(panel, QPoint(1000, 300), QPoint(300, 300))
    turned = WORLD / 2 + 700 * px - WORLD
    assert abs(view.middle() - turned) < 2 * px

    # The dot at 90°E now shows to the left of −180°, on the echo: it answers there all the same
    dot = next(d for d in view.dots if "Granite" in d.toolTip())
    at = view.mapFromScene(dot.pos() - QPointF(WORLD, 0))
    assert view.viewport().rect().contains(at)
    assert view.dot_at(at) == dot.data(0)
    assert "<b>Granite</b>" in view.tip_at(at)

    panel.resize(1100, 800)  # the whole map stays turned
    QApplication.processEvents()
    assert abs(view.middle() - turned) < 2 * px
    QApplication.sendEvent(
        view.viewport(),
        QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(500, 300),
                    QPointF(view.viewport().mapToGlobal(QPoint(500, 300))),
                    Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier),
    )  # fmt: skip
    assert abs(view.middle() - WORLD / 2) < 2 * px  # a double click: 0° in the middle again


def test_navigation_text_from_a_fix() -> None:
    from scanlake_core.domain.navigation import NavFix, NavFrame
    from scanlake_core.domain.scan_targets import scan_targets

    (target,) = scan_targets([ScanPosition("u", "k", "pyro1", R_PYRO1, 0, 0, zone_index=1)])
    text = MapPanel._fix_text
    assert "no zone in common" in text(NavFix(target.summary, age=0.5))
    frame = NavFrame("pyro1", (R_PYRO1, 0, 1200), (R_PYRO1, 0, 0))
    fix = NavFix(target.summary, frame=frame, closing_speed=100.0, age=0.5)
    assert text(fix) == " · 1.20 km · ▼ 100 m/s closing · ETA 0:12"


def test_route_goes_the_short_way_round() -> None:
    from scanlake_desktop.ui.map_panel import route_path

    def points(path: Any) -> list[tuple[float, float]]:
        return [(round(path.elementAt(i).x, 1), round(path.elementAt(i).y, 1))
                for i in range(path.elementCount())]  # fmt: skip

    assert points(route_path(scene_pos(0, -10), scene_pos(0, 10))) == [(1700, 900), (1900, 900)]
    # From 170°W to 170°E: out at the left edge, back in at the right one
    across = points(route_path(scene_pos(10, -170), scene_pos(-10, 170)))
    assert across == [(100, 800), (0, 900), (3600, 900), (3500, 1000)]
