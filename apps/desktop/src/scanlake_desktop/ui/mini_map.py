"""The Overview's small map: the session's clusters, you, the crew and the navigation target on
one planet or moon.

It shows the body you are on, else the target's, else the one with the newest cluster, and
frames what is on it. Zooming or dragging keeps the view where you put it until a double click.
Clicking a dot lists the cluster's rocks. The Map tab has everything else: other bodies, old
scans, everyone's uploads.
"""

from __future__ import annotations

import html
import time
from collections.abc import Callable, Sequence

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QPixmap, QResizeEvent, QShowEvent, QWheelEvent
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from scanlake_core.domain import crew
from scanlake_core.domain.crew import CrewSpot, SharedCluster
from scanlake_core.domain.navigation import ClusterSummary
from scanlake_core.domain.planet_map import (
    BODIES,
    Courses,
    LatLon,
    MapPoint,
    body_of,
    lat_lon,
    quantum_markers,
)
from scanlake_core.domain.position import Position
from scanlake_desktop.ui.cluster_card import format_scu
from scanlake_desktop.ui.map_panel import (
    CREDIT,
    CREW_STALE_S,
    SCALE,
    MapView,
    crew_marks,
    deposit_colors,
    scene_pos,
    where_text,
)

MIN_SPAN = 9.0  # degrees of longitude the frame shows at least (the view's closest zoom)
MARGIN = 0.25  # of the frame's size, left free around what it holds
EMPTY = "Shows the planet or moon you are on, or your clusters' (none yet)."


def cluster_point(card: SharedCluster) -> MapPoint | None:
    """A card's cluster on its planet or moon; None without a position there."""
    s = card.summary
    centre = s.centre
    body = body_of(s.local_zone)
    if centre is None or body is None:
        return None
    found = lat_lon(centre.x, centre.y, centre.z)
    if found is None:
        return None
    lat, lon, r = found
    return MapPoint(body, s.cluster_id, lat, lon, r, s.rocks, s.deposit or None, "", "", card.mine)


def cluster_tooltip(s: ClusterSummary) -> str:
    rocks = "1 rock" if s.rocks == 1 else f"{s.rocks} rocks"
    return (
        f"<b>{html.escape(crew.label(s))}</b><br>{rocks} · {format_scu(s.total_scu)} SCU"
        "<br>Click: list the rocks"
    )


def frame_of(places: Sequence[LatLon]) -> QRectF:
    """The part of the map (scene units) that holds all `places`, with a margin. Longitudes
    count the short way from the first one, so a group across ±180° stays together."""
    first = places[0][1]
    lons = [first + (lon - first + 180.0) % 360.0 - 180.0 for _, lon in places]
    lats = [lat for lat, _ in places]
    width = max((max(lons) - min(lons)) * (1 + 2 * MARGIN), MIN_SPAN)
    height = max((max(lats) - min(lats)) * (1 + 2 * MARGIN), MIN_SPAN / 2)
    x, y = scene_pos((max(lats) + min(lats)) / 2, (max(lons) + min(lons)) / 2)
    w, h = width * SCALE, height * SCALE
    return QRectF(x - w / 2, y - h / 2, w, h)


class MiniView(MapView):
    """The map framed on what it holds, until someone zooms or drags it."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(140)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.held = False  # zoomed or dragged by hand
        self._frame: QRectF | None = None

    def set_frame(self, frame: QRectF | None, release: bool = False) -> None:
        """What to show (None: the whole map); `release` drops a view set by hand."""
        self._frame = frame
        if release:
            self.held = False
        self._apply()

    def _apply(self) -> None:
        if self.held:
            return
        if self._frame is None:
            self.fit()
            return
        self.fitInView(self._frame, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoomed = True
        self._wrap()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        self.held = True
        super().wheelEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.held = True
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.held = False
        self._apply()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply()


class MiniMap(QWidget):
    cluster_clicked = Signal(str)  # cluster_id
    texture_wanted = Signal(str)  # body id

    def __init__(self) -> None:
        super().__init__()
        self.texture: Callable[[str], QPixmap | None] = lambda _body: None  # the Map tab's
        self.body: str | None = None
        self.clusters: list[SharedCluster] = []
        self.points: list[MapPoint] = []  # of `clusters`, on any body
        self.target: ClusterSummary | None = None
        self.crew: list[CrewSpot] = []
        self.me: tuple[str, LatLon] | None = None
        self._courses = Courses()
        self._my_course: float | None = None
        self._crew_courses: dict[str, float | None] = {}
        self._crew_drawn: tuple[object, ...] = ()

        self.caption = QLabel(EMPTY)
        self.caption.setProperty("role", "hint")
        self.caption.setWordWrap(True)
        self.view = MiniView()
        self.view.dot_clicked.connect(self.cluster_clicked.emit)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.caption)
        box.addWidget(self.view, 1)
        self.ages = QTimer(self)
        self.ages.setInterval(1000)
        self.ages.timeout.connect(self._draw_crew)  # dims a member whose position stopped
        self.ages.start()
        self.redraw()

    # -- what it is told ----------------------------------------------------------------------

    def set_clusters(self, clusters: Sequence[SharedCluster]) -> None:
        if list(clusters) == self.clusters:
            return
        self.clusters = list(clusters)
        self.points = [p for card in self.clusters if (p := cluster_point(card)) is not None]
        self.redraw()

    def set_target(self, target: ClusterSummary | None) -> None:
        if target != self.target:
            self.target = target
            self.redraw()

    def set_position(self, position: Position | None) -> None:
        """A new live position (None: this read had none; the last one stays)."""
        if position is None:
            return
        _, at, body = where_text(position)
        me = (body, at) if body is not None and at is not None else None
        if me == self.me:
            return
        self.me = me
        self._my_course = self._courses.update("", body, at)
        if self._pick() != self.body:
            self.redraw()
        else:
            self._draw_markers()

    def set_crew(self, spots: Sequence[CrewSpot]) -> None:
        self.crew = list(spots)
        self._crew_courses = {
            s.user_id: self._courses.update(s.user_id, s.body, s.at) for s in self.crew
        }
        self._courses.keep(["", *self._crew_courses])
        self._draw_crew()

    # -- drawing ------------------------------------------------------------------------------

    def _target_point(self) -> MapPoint | None:
        return cluster_point(SharedCluster(self.target)) if self.target is not None else None

    def _pick(self) -> str | None:
        """The body to show: yours, else the target's, else the newest cluster's."""
        if self.me is not None:
            return self.me[0]
        target = self._target_point()
        if target is not None:
            return target.body
        if not self.points:
            return None
        newest = {c.cluster_id: c.summary.last_scan for c in self.clusters}
        return max(self.points, key=lambda p: newest[p.cluster_key]).body

    def redraw(self) -> None:
        """Everything anew: other clusters, another body, a texture."""
        body = self._pick()
        moved_on = body != self.body
        self.body = body
        here = [p for p in self.points if p.body == body]
        pixmap = self.texture(body) if body is not None else None
        self.view.set_texture(pixmap)
        self.view.set_points(
            here,
            deposit_colors(self.points),
            ring_own=any(not p.own for p in self.points),
            tips={c.cluster_id: cluster_tooltip(c.summary) for c in self.clusters},
        )
        self.view.set_quantum_markers(quantum_markers(body))
        self._crew_drawn = ()
        self._draw_crew()
        self._draw_markers(release=moved_on)
        self.caption.setToolTip(CREDIT if pixmap is not None else "")
        if body is None:
            self.caption.setText(EMPTY)
            return
        parts = [BODIES[body], "1 cluster" if len(here) == 1 else f"{len(here)} clusters"]
        elsewhere = len(self.clusters) - len(here)
        if elsewhere:
            parts.append(f"{elsewhere} elsewhere or without a position")
        self.caption.setText(" · ".join(parts))
        if pixmap is None:
            self.texture_wanted.emit(body)  # last: it may come at once and redraw

    def _draw_markers(self, release: bool = False) -> None:
        me = self.me[1] if self.me is not None and self.me[0] == self.body else None
        point = self._target_point()
        target = (point.lat, point.lon) if point is not None and point.body == self.body else None
        self.view.set_markers(me, target, None, self._my_course)
        # Crewmates are not framed: one far away would shrink the clusters to a speck
        places = [(p.lat, p.lon) for p in self.points if p.body == self.body]
        places += [at for at in (target, me) if at is not None]
        self.view.set_frame(frame_of(places) if places else None, release)

    def _draw_crew(self) -> None:
        now = time.time()
        marks = crew_marks(self.crew, self.body, now, self._crew_courses)
        # The tooltips tell the age of an old position: its minutes count, not every second
        ages = tuple(int((now - s.read_at) // 60) for s in self.crew
                     if now - s.read_at > CREW_STALE_S)  # fmt: skip
        drawn = (*((m.at, m.name, m.stale, m.course) for m in marks), ages, self.body)
        if drawn != self._crew_drawn:
            self._crew_drawn = drawn
            self.view.set_crew(marks)
