"""The Map tab: this PC's scans from SQLite, everyone's uploads and textures from the Dashboard
(Analysts only), the panel and its controller."""

from __future__ import annotations

import io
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
from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QImage

from scanlake_core.domain.capture import Capture, FieldValue
from scanlake_core.domain.planet_map import ScanPosition
from scanlake_core.domain.position import Position, ZonePosition
from scanlake_desktop.auth.client import Me
from scanlake_desktop.db.database import Database
from scanlake_desktop.map_controller import MapController
from scanlake_desktop.services.map_data import MapDataClient, MapDataError
from scanlake_desktop.ui.map_panel import MapPanel, deposit_colors, point_tooltip, scene_pos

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
