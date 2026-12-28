"""The Overview's small map and the window with a cluster's rocks."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import pytest

from scanlake_core.domain.crew import CrewSpot, SharedCluster
from scanlake_core.domain.navigation import ClusterSummary
from scanlake_core.domain.position import Position
from tests.test_crew import DAYMAR, _on_daymar
from tests.test_navigation import SHIP, _in_field, _position
from tests.test_rocks import ROCK

R = 295_000.0


def _cluster(cluster_id: str, zone: str = DAYMAR, y: float = 0.0, **extra: Any) -> SharedCluster:
    summary = ClusterSummary(cluster_id, 1, "Gold", 1, 25.5, zone, {zone: (R, y, 0.0)},
                             last_scan="2026-11-10T10:00:00.000Z", details=(ROCK,))  # fmt: skip
    return SharedCluster(replace(summary, **extra), mine="owner" not in extra)


def _at(zone: str, x: float, y: float, z: float) -> Position:
    return _position((SHIP, 0.0, 9.0, 0.0), (zone, x, y, z), ("Root", 1e10, 1e10, 0.0))


@pytest.fixture
def mini(qtbot: Any) -> Any:
    from scanlake_desktop.ui.mini_map import MiniMap

    widget = MiniMap()
    qtbot.addWidget(widget)
    widget.resize(400, 240)
    widget.show()
    return widget


def test_small_map_shows_and_frames_the_clusters(mini: Any) -> None:
    assert mini.body is None and "none yet" in mini.caption.text()
    clusters = [_cluster("a"), _cluster("b", y=5000.0, owner="<i>Bob</i>"), _cluster("f", "belt")]
    mini.set_clusters(clusters)
    assert mini.body == "stanton2b" and len(mini.view.dots) == 2
    assert mini.caption.text() == "Daymar · 2 clusters · 1 elsewhere or without a position"
    tips = " ".join(dot.toolTip() for dot in mini.view.dots)
    assert "&lt;i&gt;Bob&lt;/i&gt; #1 · Gold" in tips and "25.50 SCU" in tips
    # About 1° apart: framed closely, not lost in the whole map
    a, b = (mini.view.mapFromScene(dot.pos()) for dot in mini.view.dots)
    assert abs(a.x() - b.x()) > 20
    middle = mini.view.viewport().rect().center()
    assert abs((a.x() + b.x()) / 2 - middle.x()) < 6 and abs(a.y() - middle.y()) < 6


def test_small_map_follows_you_then_the_target(mini: Any) -> None:
    mini.set_clusters([_cluster("a")])
    mini.set_target(_cluster("c", "pyro3").summary)
    assert mini.body == "pyro3" and mini.view.target_item is not None
    assert mini.view.dots == []  # the target is an old scan: a ring without a dot
    mini.set_position(_on_daymar())
    assert mini.body == "stanton2b" and mini.view.me_item is not None
    assert mini.view.target_item is None
    mini.set_position(None)  # a read without a position: the last one stays
    assert mini.view.me_item is not None
    mini.set_position(_in_field(1, 2, 3))  # off into a field
    assert mini.view.me_item is None and mini.body == "pyro3"


def test_ships_point_where_they_fly(mini: Any) -> None:
    def nose(item: Any) -> tuple[float, float]:
        tip = item.polygon().at(0)
        return round(tip.x(), 1), round(tip.y(), 1)

    mini.set_position(_at(DAYMAR, R, 0.0, 0.0))
    assert nose(mini.view.me_item) == (0.0, -10.0)  # up, until it moved
    mini.set_position(_at(DAYMAR, R, 2000.0, 0.0))  # +Y is 90° E
    assert nose(mini.view.me_item) == (10.0, 0.0)

    def spot(lat: float, age: float = 0.0) -> CrewSpot:
        return CrewSpot("bob", "Bob", "MOLE", "Daymar", "stanton2b", (lat, 0.0), time.time() - age)

    mini.set_crew([spot(1.0)])
    mini.set_crew([spot(0.5)])
    ship, label = mini.view.crew_items
    assert nose(ship) == (0.0, 9.0) and label.name == "Bob"  # south
    mini.set_crew([])
    assert mini.view.crew_items == []


def test_a_view_set_by_hand_stays_until_a_double_click(mini: Any, qtbot: Any) -> None:
    from PySide6.QtCore import Qt

    mini.set_clusters([_cluster("a")])
    framed = mini.view.transform().m11()
    mini.view.held = True
    mini.view.scale(0.5, 0.5)
    mini.set_position(_at(DAYMAR, R, 2000.0, 0.0))
    assert mini.view.transform().m11() == pytest.approx(framed / 2)
    qtbot.mouseDClick(mini.view.viewport(), Qt.MouseButton.LeftButton)
    assert mini.view.transform().m11() == pytest.approx(framed, rel=0.01)


def test_small_map_uses_the_map_tabs_textures(qtbot: Any) -> None:
    from PySide6.QtGui import QPixmap

    from scanlake_desktop.ui.main_window import MainWindow

    window = MainWindow([("mole", "MOLE")], "test")
    qtbot.addWidget(window)
    wanted: list[str] = []
    window.map.texture_wanted.connect(wanted.append)
    mini = window.overview.map
    window.overview.show_clusters([_cluster("a")])
    assert wanted == [] and mini.view.texture_item is None  # textures are for Analysts
    window.map.set_access(True)
    mini.redraw()
    assert "stanton2b" in wanted
    pixmap = QPixmap(64, 32)
    pixmap.fill()
    window.map.set_texture("stanton2b", pixmap)
    assert mini.view.texture_item is not None and "VerseGuide" in mini.caption.toolTip()
    window.map.set_access(False)
    assert mini.view.texture_item is None


def test_rocks_of_a_cluster_in_their_window(qtbot: Any) -> None:
    from scanlake_desktop.ui.overview_panel import OverviewPanel

    panel = OverviewPanel()
    qtbot.addWidget(panel)
    picked: list[str] = []
    panel.target_selected.connect(picked.append)
    theirs = _cluster("b", owner="<b>Bob</b>", details=(), rocks=3)
    panel.show_clusters([_cluster("a"), theirs])
    panel.cards["a"].rocks.click()
    details = panel.details
    assert details is not None and details.isVisible() and picked == []  # no navigation
    assert details.title.text() == "#1 · Gold" and details.note.isHidden()
    assert details.totals.texts() == [
        ["Gold", "10.20", "1", "500"],
        ["Inert Materials", "15.30", "1", "0"],
    ]
    assert details.rocks.texts() == [
        ["1", "11,826", "25.50", "12 %", "0.42",
         "Gold 40.00 % · Q 500\nInert Materials 60.00 % · Q 0", "10:00"],
    ]  # fmt: skip

    # Another scan shows in the open window
    panel.show_clusters([_cluster("a", rocks=2, details=(ROCK, replace(ROCK, mass=5.0))), theirs])
    assert [row[1] for row in details.rocks.texts()] == ["11,826", "5"]

    panel.map.cluster_clicked.emit("b")  # a dot on the small map: the same window
    assert panel.details is details and details.title.text() == "<b>Bob</b> #1 · Gold"
    assert details.rocks.texts() == [] and "too old" in details.note.text()
    panel.show_clusters([_cluster("a")])
    assert details.isHidden()  # its cluster is gone
