"""The Map tab: scan clusters on planets and moons, on VerseGuide's planet textures, and you.

Everyone sees the scans of this PC and their own live position: a small ship on the planet or
moon they are on, pointing where it flies (the map follows them there), else a line saying where
they are. In a shared session the other members who share their location show as open ships with
their names, and a line says where each of them is (a click there shows their planet or moon).
Analysts (a role the admins give in the Dashboard; admins are Analysts too) also get everyone's
uploads, loaded when they log in, the planet textures, and the list of old scans: pick one (or
click its dot) and Navigate, and the Overview's navigation and the in-game compass steer to it.
The list's filter narrows the map's dots too.

One dot per cluster at the mean ship position, coloured by deposit and sized by its rocks; in
the everyone view a ring marks the clusters scanned on this PC. Under the dots, for everyone:
the game's quantum markers (pale diamonds, read from the game files), which a button hides.
Pointing at a dot or a marker shows what it is at once, also while the game has the focus.

The panel only shows: `MapController` (map_controller.py) loads the scans and the textures,
and the app feeds the live position and the navigation.
"""

from __future__ import annotations

import html
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
    QShowEvent,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QStyleOptionGraphicsItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from scanlake_core.domain.crew import CrewSpot
from scanlake_core.domain.navigation import NavFix
from scanlake_core.domain.planet_map import (
    BODIES,
    Courses,
    LatLon,
    MapPoint,
    QuantumMarker,
    ScanPosition,
    body_choices,
    cluster_points,
    marker_size,
    merge_scans,
    quantum_markers,
    quantum_markers_build,
    where,
)
from scanlake_core.domain.position import Position
from scanlake_core.domain.scan_targets import ScanTarget, matches, scan_targets
from scanlake_desktop.ui import style
from scanlake_desktop.ui.flow_layout import FlowArea
from scanlake_desktop.ui.readouts import (
    STALE_S,
    TURN_ON,
    format_distance,
    format_eta,
    format_speed,
)

# The Dashboard's categorical chart colours (src/lib/chartTheme.js there), in the same order
DEPOSIT_COLORS = ("#c68206", "#407bc5", "#34893c", "#d56a8f", "#7b50b9", "#08a2af")
UNKNOWN_DEPOSIT = "unknown deposit"
SCALE = 10.0  # scene units per degree: the map is 3600 × 1800
WORLD = 360 * SCALE  # one turn round the body
HEIGHT = 180 * SCALE
ECHOES = (-WORLD, WORLD)  # the map once more on either side: it wraps round in longitude
GRID_STEP = 30  # degrees between grid lines
MAX_ZOOM = 40.0  # times the whole-map view
CREDIT = "Planet texture: VerseGuide (rendered with PlanetFab)."
QT_MARKER_COLOR = "#ffe9b8"  # pale amber, as on the Dashboard; the ships are cyan
CLICK_SLOP = 4  # px a press may move and still count as a click on a dot (not a drag)
TIP_SLOP = 3  # px around the pointer in which a dot or a marker shows its tooltip
SHIP_SIZE = 10.0  # px from the middle of a ship to its nose
PICKER_WIDTH = 280  # px: the old-scan list's entries fit on two lines
# A member's position comes at least once a minute while it is read: older, it is dimmed
CREW_STALE_S = 90.0


def scene_pos(lat: float, lon: float) -> tuple[float, float]:
    """Equirectangular: longitude −180° at the left edge, north up."""
    return (lon + 180.0) * SCALE, (90.0 - lat) * SCALE


def deposit_colors(points: Sequence[MapPoint]) -> dict[str, str]:
    """Deposit -> colour; the most common deposit gets the first colour, as on the Dashboard."""
    counts = Counter(p.deposit or UNKNOWN_DEPOSIT for p in points)
    ordered = sorted(counts, key=lambda d: (-counts[d], d))
    return {d: DEPOSIT_COLORS[i % len(DEPOSIT_COLORS)] for i, d in enumerate(ordered)}


def point_tooltip(p: MapPoint) -> str:
    where = " · ".join(x for x in (p.region, p.gravity_well) if x)
    rocks = f"{p.rocks} rock" + ("" if p.rocks == 1 else "s")
    lines = [
        f"<b>{html.escape(p.deposit or UNKNOWN_DEPOSIT)}</b>",
        rocks + (" · scanned here" if p.own else ""),
        f"{p.lat:.2f}°, {p.lon:.2f}°",
    ]
    if where:
        lines.append(html.escape(where))
    return "<br>".join(lines)


def format_age(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.0f} min"


def crew_tooltip(spot: CrewSpot, age: float) -> str:
    """A member's ship on the map; names come from the network: escaped."""
    lines = [f"<b>{html.escape(spot.name)}</b>"]
    if spot.ship:
        lines.append(html.escape(spot.ship))
    lines.append(html.escape(spot.where))
    if age > CREW_STALE_S:
        lines.append(f"position {format_age(age)} old")
    return "<br>".join(lines)


def ship_shape(size: float, course: float | None = None) -> QPolygonF:
    """A small ship seen from above, `size` px from its middle to its nose: a triangle with a
    notched stern. It points along `course` (degrees clockwise from up), or up without one."""
    nose, side, stern, notch = -size, 0.72 * size, 0.85 * size, 0.45 * size
    ship = QPolygonF(
        [QPointF(0, nose), QPointF(side, stern), QPointF(0, notch), QPointF(-side, stern)]
    )
    # Turned here, not as the item's rotation: the item's echoes paint the same shape
    return QTransform().rotate(course or 0.0).map(ship)


@dataclass(frozen=True)
class CrewMark:
    """Another member's ship on a map."""

    at: LatLon
    name: str
    tip: str
    stale: bool
    course: float | None = None


def crew_marks(
    spots: Sequence[CrewSpot], body: str | None, now: float, courses: Mapping[str, float | None]
) -> list[CrewMark]:
    """The members whose ships are on `body`; `courses` by user id."""
    return [
        CrewMark(
            s.at, s.name, crew_tooltip(s, now - s.read_at), now - s.read_at > CREW_STALE_S,
            courses.get(s.user_id),
        )
        for s in spots
        if s.body == body and s.at is not None
    ]  # fmt: skip


def marker_tooltip(m: QuantumMarker) -> str:
    where = f"{m.lat:.2f}°, {m.lon:.2f}°"
    return f"<b>{html.escape(m.name)}</b><br>Quantum marker · {m.kind}<br>{where}"


def route_path(start: tuple[float, float], end: tuple[float, float]) -> QPainterPath:
    """A line from `start` to `end` (scene points) the short way round: when that crosses the
    ±180° edge, it leaves the map there and comes back in on the other side."""
    (x0, y0), (x1, y1) = start, end
    width = 360 * SCALE
    path = QPainterPath(QPointF(x0, y0))
    shift = -width if x1 - x0 > width / 2 else width if x0 - x1 > width / 2 else 0.0
    if not shift:
        path.lineTo(x1, y1)
        return path
    far = x1 + shift  # where the end lies past the edge
    edge = 0.0 if far < 0 else width
    y = y0 + (edge - x0) / (far - x0) * (y1 - y0)
    path.lineTo(edge, y)
    path.moveTo(width - edge, y)
    path.lineTo(x1, y1)
    return path


def where_text(position: Position) -> tuple[str, LatLon | None, str | None]:
    """Where the live position is: (text, lat/lon on a planet or moon, its body id)."""
    frames = position.frames
    if not frames:
        return "only your ship's own frame was read", None, None
    local = frames[0]
    text, body, at = where(local.zone, local.x, local.y, local.z)
    return text, at, body


def _set_role(label: QLabel, role: str) -> None:
    """The theme's label look (`hint`, `issues`, or none), applied at once."""
    if label.property("role") == role:
        return
    label.setProperty("role", role)
    label.style().unpolish(label)
    label.style().polish(label)


def _rocks(n: int) -> str:
    return f"{n} rock" + ("" if n == 1 else "s")


class Echo(QGraphicsItem):
    """A map item once more, a whole turn (360°) to one side, painted by the item itself.

    The map wraps round in longitude this way: every item has an echo on either side, and the
    view jumps a turn back when its middle passes ±180°, which looks the same.
    """

    def __init__(self, source: QGraphicsItem, dx: float) -> None:
        super().__init__()
        self.source = source
        self.setFlags(source.flags())
        self.setTransform(source.transform())
        self.setScale(source.scale())
        self.setPos(source.pos() + QPointF(dx, 0))
        self.setZValue(source.zValue())
        self.setToolTip(source.toolTip())

    def boundingRect(self) -> QRectF:  # noqa: N802
        return self.source.boundingRect()

    def shape(self) -> QPainterPath:
        return self.source.shape()

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        self.source.paint(painter, option, widget)


class NameTag(QGraphicsItem):
    """A member's name beside their ship: plain text on a dark tag, readable on any texture.
    It paints itself whole, so its echoes (which call `paint`) show it too."""

    PAD = 3.0

    def __init__(self, name: str, color: QColor, dx: float) -> None:
        super().__init__()
        self.name = name  # drawn as plain text: it is someone's own
        self.color = color
        self.font = QFont()
        metrics = QFontMetricsF(self.font)
        width = metrics.horizontalAdvance(name) + 2 * self.PAD
        height = metrics.height() + self.PAD
        self._rect = QRectF(dx, -height / 2, width, height)

    def boundingRect(self) -> QRectF:  # noqa: N802
        return self._rect

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        tag = QColor(style.BG)
        tag.setAlpha(210)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tag)
        painter.drawRoundedRect(self._rect, 3, 3)
        painter.setPen(self.color)
        painter.setFont(self.font)
        painter.drawText(self._rect, Qt.AlignmentFlag.AlignCenter, self.name)


class MapView(QGraphicsView):
    """The map: a texture (or a dark field) with a 30° grid and one dot per cluster.

    Wheel zooms around the mouse, dragging pans, a double click shows the whole map again.
    The map wraps round in longitude: dragging sideways goes on past ±180° without end.
    Dots and labels keep their size in pixels at any zoom. On top: you (a ship), the
    navigation target (a ring, with a dashed line from you) and the cluster picked in the list.

    Tooltips show as soon as the pointer is on a dot or a marker. Qt's own wait 0.7 s and come
    only in the active window, and with the game in front the app never is.
    """

    dot_clicked = Signal(str)  # cluster key

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        # Sideways there is no end to scroll to: the bar would only jump about
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.horizontalScrollBar().valueChanged.connect(self._wrap)
        self.setBackgroundBrush(QColor(style.BG))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMinimumHeight(240)
        self._zoomed = False
        self._middle = WORLD / 2  # the scene x the whole-map view puts in the middle
        self._press: QPoint | None = None
        self._echoes: dict[QGraphicsItem, list[Echo]] = {}
        self.texture_item: QGraphicsPixmapItem | None = None
        self.dots: list[QGraphicsEllipseItem] = []
        self.qt_items: list[QGraphicsPolygonItem] = []
        self.crew_items: list[QGraphicsItem] = []  # the other members' ships and names
        self.me_item: QGraphicsPolygonItem | None = None
        self.target_item: QGraphicsEllipseItem | None = None
        self.selected_item: QGraphicsEllipseItem | None = None
        self.route_item: QGraphicsPathItem | None = None
        self._tip = ""  # the tooltip this view shows
        self.viewport().setMouseTracking(True)  # moves without a button pressed: the tooltips
        self._build_base()

    def _build_base(self) -> None:
        scene = self.scene()
        scene.setSceneRect(QRectF(ECHOES[0], 0, 3 * WORLD, HEIGHT))  # the map and its echoes
        scene.addRect(scene.sceneRect(), QPen(Qt.PenStyle.NoPen), QBrush(QColor(style.BG_RAISED)))
        self._grid: list[QGraphicsItem] = []
        self.set_textured(False)

    def _add(self, item: QGraphicsItem) -> None:
        """Puts an item on the map (if it is not yet) and its echoes a turn to either side."""
        if item.scene() is None:
            self.scene().addItem(item)
        self._echoes[item] = [Echo(item, dx) for dx in ECHOES]
        for echo in self._echoes[item]:
            self.scene().addItem(echo)

    def _remove(self, item: QGraphicsItem | None) -> None:
        if item is None:
            return
        for echo in self._echoes.pop(item, []):
            self.scene().removeItem(echo)
        self.scene().removeItem(item)

    @staticmethod
    def _source(item: QGraphicsItem) -> QGraphicsItem:
        """The item an echo shows again; any other item is its own."""
        return item.source if isinstance(item, Echo) else item

    def set_textured(self, textured: bool) -> None:
        """Grid lines dark over a texture, amber on the plain field."""
        for item in self._grid:
            self._remove(item)
        self._grid = []
        color = QColor(10, 6, 2, 110) if textured else QColor(style.BORDER)
        pen = QPen(color)
        pen.setCosmetic(True)
        label_color = QColor(style.TEXT_MUTED)
        # From −150° on: the −180° line is the 180° one of the echo to the left
        for lon in range(-180 + GRID_STEP, 181, GRID_STEP):
            x, _ = scene_pos(0, lon)
            line = self.scene().addLine(x, 0, x, HEIGHT, pen)
            line.setZValue(1)
            self._grid.append(line)
            self._grid.append(self._label(f"{lon}°", x, HEIGHT, label_color))
        for lat in range(-90, 91, GRID_STEP):
            _, y = scene_pos(lat, 0)
            line = self.scene().addLine(0, y, WORLD, y, pen)
            line.setZValue(1)
            self._grid.append(line)
            if -90 < lat < 90:
                self._grid.append(self._label(f"{lat}°", 0, y, label_color))
        for item in self._grid:
            self._add(item)

    def _label(self, text: str, x: float, y: float, color: QColor) -> QGraphicsItem:
        """A grid label whose bottom-left corner sits at x, y; its size is in pixels."""
        item = QGraphicsSimpleTextItem(text)
        item.setBrush(color)
        item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        item.setTransform(QTransform.fromTranslate(2, -item.boundingRect().height() - 1))
        item.setPos(x, y)
        item.setZValue(2)
        self.scene().addItem(item)
        return item

    def set_texture(self, pixmap: QPixmap | None) -> None:
        self._remove(self.texture_item)
        self.texture_item = None
        if pixmap is not None and not pixmap.isNull():
            item = QGraphicsPixmapItem(pixmap)
            item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            item.setShapeMode(QGraphicsPixmapItem.ShapeMode.BoundingRectShape)
            item.setScale(WORLD / pixmap.width())
            item.setZValue(0.5)
            self._add(item)
            self.texture_item = item
        self.set_textured(self.texture_item is not None)

    def set_points(
        self,
        points: Sequence[MapPoint],
        colors: dict[str, str],
        ring_own: bool,
        tips: Mapping[str, str] | None = None,
    ) -> None:
        """One dot per cluster; `tips` has tooltips by cluster key, in place of the usual one."""
        for dot in self.dots:
            self._remove(dot)
        self.dots = []
        outline = QPen(QColor(style.BG))
        outline.setWidthF(1.5)
        ring = QPen(QColor(style.CYAN))
        ring.setWidthF(2.5)
        # Big clusters first, so small ones stay on top and can be pointed at
        for p in sorted(points, key=lambda q: -q.rocks):
            d = marker_size(p.rocks)
            dot = QGraphicsEllipseItem(-d / 2, -d / 2, d, d)
            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            dot.setBrush(QColor(colors.get(p.deposit or UNKNOWN_DEPOSIT, DEPOSIT_COLORS[0])))
            dot.setPen(ring if ring_own and p.own else outline)
            dot.setPos(*scene_pos(p.lat, p.lon))
            dot.setZValue(3)
            dot.setToolTip((tips or {}).get(p.cluster_key) or point_tooltip(p))
            dot.setData(0, p.cluster_key)
            self._add(dot)
            self.dots.append(dot)

    def set_quantum_markers(self, markers: Sequence[QuantumMarker]) -> None:
        """The game's quantum markers: pale diamonds under the dots, larger for landing zones."""
        for item in self.qt_items:
            self._remove(item)
        self.qt_items = []
        pen = QPen(QColor(style.BG), 1.5)
        for m in markers:
            s = 7.0 if m.type == "LandingZone" else 5.0
            item = QGraphicsPolygonItem(
                QPolygonF([QPointF(0, -s), QPointF(s, 0), QPointF(0, s), QPointF(-s, 0)])
            )
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            item.setBrush(QColor(QT_MARKER_COLOR))
            item.setPen(pen)
            item.setPos(*scene_pos(m.lat, m.lon))
            item.setZValue(2.5)
            item.setToolTip(marker_tooltip(m))
            self._add(item)
            self.qt_items.append(item)

    def set_crew(self, crew: Sequence[CrewMark]) -> None:
        """The other members' ships on this body: an open ship with the name beside it, under
        you; a stale one dimmed."""
        for item in self.crew_items:
            self._remove(item)
        self.crew_items = []
        for mark in crew:
            color = QColor(style.TEXT_SUBTLE if mark.stale else style.CYAN)
            ship = QGraphicsPolygonItem(ship_shape(SHIP_SIZE - 1, mark.course))
            ship.setBrush(QColor(style.BG))
            ship.setPen(QPen(color, 2.0))
            for item in (ship, NameTag(mark.name, color, SHIP_SIZE + 4)):
                item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                item.setPos(*scene_pos(*mark.at))
                item.setZValue(5.5)
                item.setToolTip(mark.tip)
                self._add(item)
                self.crew_items.append(item)

    # -- you, the target, the picked cluster ------------------------------------------------

    def set_markers(
        self,
        me: LatLon | None,
        target: LatLon | None,
        selected: LatLon | None,
        course: float | None = None,
    ) -> None:
        """Places the three markers on this body's map (None: not on it); `course` is yours."""
        for item in (self.me_item, self.target_item, self.selected_item, self.route_item):
            self._remove(item)
        self.me_item = self.target_item = self.selected_item = self.route_item = None

        if selected is not None and selected != target:
            pen = QPen(QColor(style.CYAN), 2.0, Qt.PenStyle.DashLine)
            self.selected_item = self._ring(selected, 26, pen, 4.5, "Picked in the list")
        if target is not None:
            pen = QPen(QColor(style.AMBER_HI), 3.0)
            self.target_item = self._ring(target, 30, pen, 5, "Navigation target")
        if me is not None:
            item = QGraphicsPolygonItem(ship_shape(SHIP_SIZE, course))
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            item.setBrush(QColor(style.CYAN))
            item.setPen(QPen(QColor(style.BG), 1.5))
            item.setPos(*scene_pos(*me))
            item.setZValue(6)
            item.setToolTip("You")
            self._add(item)
            self.me_item = item
        if me is not None and target is not None:
            pen = QPen(QColor(style.CYAN), 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            path = route_path(scene_pos(*me), scene_pos(*target))
            self.route_item = self.scene().addPath(path, pen)
            self.route_item.setZValue(4)
            self._add(self.route_item)

    def _ring(self, at: LatLon, size: float, pen: QPen, z: float, tip: str) -> QGraphicsEllipseItem:
        ring = QGraphicsEllipseItem(-size / 2, -size / 2, size, size)
        ring.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        ring.setPen(pen)
        ring.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        ring.setPos(*scene_pos(*at))
        ring.setZValue(z)
        ring.setToolTip(tip)
        self._add(ring)
        return ring

    def show_point(self, at: LatLon) -> None:
        """Brings a point into view when zoomed in (the whole map shows it anyway)."""
        if self._zoomed:
            self.centerOn(*scene_pos(*at))

    # -- zoom, pan, click ---------------------------------------------------------------------

    def fit(self, middle: float | None = None) -> None:
        """Shows the whole map, turned as last time or with `middle` (a scene x) in the middle."""
        if middle is not None:
            self._middle = middle
        self.fitInView(QRectF(0, 0, WORLD, HEIGHT), Qt.AspectRatioMode.KeepAspectRatio)
        self.centerOn(self._middle, HEIGHT / 2)
        self._zoomed = False

    def _fit_scale(self) -> float:
        view = self.viewport().rect()
        return min(view.width() / WORLD, view.height() / HEIGHT)

    def middle(self) -> float:
        """The scene x in the middle of the view."""
        viewport = self.viewport()
        return self.mapToScene(viewport.width() // 2, viewport.height() // 2).x()

    def _wrap(self) -> None:
        """Keeps the view's middle on the map, not an echo: past ±180° it jumps a turn back."""
        turns = math.floor(self.middle() / WORLD)
        if turns:
            bar = self.horizontalScrollBar()
            bar.setValue(bar.value() - round(turns * WORLD * self.transform().m11()))

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120
        if not steps:
            return
        current = self.transform().m11()
        base = self._fit_scale()
        target = min(max(current * 1.25**steps, base), base * MAX_ZOOM)
        if target == base:
            self.fit(self.middle())  # turned as the zoomed view was
            return
        self.scale(target / current, target / current)
        self._zoomed = True

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        press, self._press = self._press, None
        at = event.position().toPoint()
        if press is None or (at - press).manhattanLength() > CLICK_SLOP:
            if not self._zoomed:
                self._middle = self.middle()  # the whole map turned: it stays so
            return  # a drag (pan), not a click
        key = self.dot_at(at)
        if key is not None:
            self.dot_clicked.emit(key)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        super().mouseMoveEvent(event)
        if event.buttons() == Qt.MouseButton.NoButton:  # not while dragging
            self.show_tip(event.position().toPoint())

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.ToolTip:  # Qt's own, late: the same tooltip
            self.show_tip(event.pos())  # type: ignore[attr-defined]
            return True
        return super().viewportEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802
        super().leaveEvent(event)
        self._hide_tip()

    def show_tip(self, at: QPoint) -> None:
        """Shows the tooltip of what is under a viewport point at once (or hides this view's)."""
        tip = self.tip_at(at)
        if tip:
            QToolTip.showText(self.viewport().mapToGlobal(at), tip, self.viewport())
            self._tip = tip
        else:
            self._hide_tip()

    def _hide_tip(self) -> None:
        if self._tip and QToolTip.isVisible() and QToolTip.text() == self._tip:
            QToolTip.hideText()
        self._tip = ""

    def tip_at(self, at: QPoint) -> str:
        """The tooltip for a viewport point: the topmost dot or marker within a few pixels;
        a ring around it (the target, the picked cluster) adds its line."""
        near = QRect(at - QPoint(TIP_SLOP, TIP_SLOP), QSize(2 * TIP_SLOP + 1, 2 * TIP_SLOP + 1))
        items = [self._source(item) for item in self.items(near) if item.toolTip()]
        rings = [item for item in items if item in (self.target_item, self.selected_item)]
        main = next((item.toolTip() for item in items if item not in rings), "")
        return "<br>".join([*([main] if main else []), *(ring.toolTip() for ring in rings)])

    def dot_at(self, at: QPoint) -> str | None:
        """The cluster key of the topmost dot under a viewport point."""
        for item in map(self._source, self.items(at)):
            if item in self.dots:
                return str(item.data(0))
        return None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.fit(WORLD / 2)  # 0° in the middle again

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._zoomed:
            self.fit()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._zoomed:
            self.fit()


class ScanPicker(QWidget):
    """The old scans an Analyst can navigate to: a filter, the list, and Navigate."""

    selected = Signal(str)  # target key
    navigate = Signal(str)
    query_changed = Signal()  # the filter's text: the map shows the same clusters

    def __init__(self) -> None:
        super().__init__()
        self.title = QLabel("Old scans")
        self.title.setProperty("role", "heading")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter: deposit, place, uploader, date")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._query_changed)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setSpacing(3)  # the two-line entries apart
        self.list.currentItemChanged.connect(self._current_changed)
        self.list.itemDoubleClicked.connect(lambda item: self.navigate.emit(self._key(item)))
        self.go = QPushButton("Navigate")
        self.go.setToolTip(
            "Steer to the picked cluster: the Overview's navigation and the in-game compass"
        )
        self.go.setEnabled(False)
        self.go.clicked.connect(self._go)
        self.count = QLabel()
        self.count.setProperty("role", "hint")
        self.count.setWordWrap(True)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.title)
        box.addWidget(self.search)
        box.addWidget(self.list, 1)
        box.addWidget(self.count)
        box.addWidget(self.go)
        self.targets: list[ScanTarget] = []
        self.key: str | None = None
        self.setMinimumWidth(PICKER_WIDTH)

    def set_targets(self, targets: list[ScanTarget]) -> None:
        self.targets = targets
        self._fill()

    def query(self) -> str:
        return self.search.text().strip()

    def _query_changed(self) -> None:
        self._fill()
        self.query_changed.emit()

    def select(self, key: str | None) -> None:
        """Picks a target without telling anyone (it was picked on the map)."""
        self.key = key
        self.list.blockSignals(True)
        current = self._set_current(self._item(key))
        self.list.blockSignals(False)
        if current is not None:
            self.list.scrollToItem(current)
        self.go.setEnabled(current is not None)

    def _set_current(self, item: QListWidgetItem | None) -> QListWidgetItem | None:
        if item is None:
            self.list.setCurrentRow(-1)
        else:
            self.list.setCurrentItem(item)
        return item

    def _fill(self) -> None:
        query = self.search.text()
        shown = [t for t in self.targets if matches(t, query)]
        self.list.blockSignals(True)
        self.list.clear()
        for t in shown:
            deposit = t.summary.deposit or UNKNOWN_DEPOSIT
            who = t.who or "this PC"
            item = QListWidgetItem(
                f"{deposit} · {_rocks(t.summary.rocks)}\n{t.place} · {t.date or '—'} · {who}"
            )
            item.setData(Qt.ItemDataRole.UserRole, t.key)
            spot = f"{t.lat:.2f}°, {t.lon:.2f}°" if t.lat is not None and t.lon is not None else ""
            item.setToolTip("\n".join(x for x in (t.summary.local_zone, spot) if x))
            self.list.addItem(item)
        current = self._set_current(self._item(self.key))
        self.list.blockSignals(False)
        self.go.setEnabled(current is not None)
        total = len(self.targets)
        if not total:
            self.count.setText("No old scans with a position yet.")
        elif len(shown) == total:
            self.count.setText(f"{total} clusters with a position, newest first.")
        else:
            self.count.setText(f"{len(shown)} of {total} clusters match.")

    def _item(self, key: str | None) -> QListWidgetItem | None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            if self._key(item) == key:
                return item
        return None

    @staticmethod
    def _key(item: QListWidgetItem) -> str:
        return str(item.data(Qt.ItemDataRole.UserRole))

    def _current_changed(
        self, item: QListWidgetItem | None, _previous: QListWidgetItem | None = None
    ) -> None:
        self.go.setEnabled(item is not None)
        if item is not None:
            self.key = self._key(item)
            self.selected.emit(self.key)

    def _go(self) -> None:
        if self.key is not None:
            self.navigate.emit(self.key)


class MapPanel(QWidget):
    shown = Signal()  # the tab came into view: time to read this PC's scans again
    refresh_clicked = Signal()
    everyone_toggled = Signal(bool)
    texture_wanted = Signal(str)  # body id: an Analyst looks at it and it has no texture yet
    navigate_requested = Signal(object)  # ScanTarget: an Analyst wants to fly to it
    stop_requested = Signal()
    texture_changed = Signal()  # a texture came, or they all went with the role

    def __init__(self) -> None:
        super().__init__()
        self.analyst = False
        self.everyone = False
        self.body: str | None = None
        self._picked = False  # until someone picks a body, the map follows the busiest one
        self._local: list[ScanPosition] = []
        self._uploaded: list[ScanPosition] | None = None
        self.by_body: dict[str, list[MapPoint]] = {}
        self.targets: list[ScanTarget] = []
        self.shown_keys: set[str] | None = None  # clusters the list's filter lets through
        self._textures: dict[str, QPixmap] = {}
        self._texture_notes: dict[str, str] = {}
        self.selected: str | None = None  # the target key picked in the list or on the map
        self.me: tuple[str, LatLon] | None = None  # your body and lat/lon, on a planet or moon
        self._courses = Courses()
        self._my_course: float | None = None
        self._crew_courses: dict[str, float | None] = {}  # by user id
        self._me_body: str | None = None  # the body you were last on: the map follows changes
        self._where = ""
        self._position_at = 0.0  # time.monotonic() of the newest position
        self.nav_key: str | None = None  # the cluster being navigated to
        self.crew: list[CrewSpot] = []  # the other members' ships, in a shared session
        self._crew_drawn: tuple[object, ...] = ()  # what the crew markers show, to redraw on change

        self.mine_button = QPushButton("Mine")
        self.everyone_button = QPushButton("Everyone")
        self.source = QButtonGroup(self)
        for button in (self.mine_button, self.everyone_button):
            button.setCheckable(True)
            self.source.addButton(button)
        self.mine_button.setChecked(True)
        self.mine_button.setToolTip("The scans taken on this PC")
        self.everyone_button.clicked.connect(lambda: self._set_everyone(True))
        self.mine_button.clicked.connect(lambda: self._set_everyone(False))
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_clicked.emit)
        self.qt_button = QPushButton("QT markers")
        self.qt_button.setCheckable(True)
        self.qt_button.setChecked(True)
        self.qt_button.setToolTip("The game's quantum markers on this planet or moon")
        self.qt_button.toggled.connect(lambda _on: self._draw())

        self.chips = FlowArea()
        self.chips.flow.setContentsMargins(0, 0, 0, 0)
        self.chip_group = QButtonGroup(self)
        self.others = QComboBox()
        self.others.setMinimumContentsLength(14)
        self.others.activated.connect(self._other_picked)

        top = QHBoxLayout()
        top.addWidget(self.chips, 1)
        top.addWidget(self.others)
        top.addSpacing(12)
        top.addWidget(self.qt_button)
        top.addSpacing(12)
        top.addWidget(self.mine_button)
        top.addWidget(self.everyone_button)
        top.addWidget(self.refresh_button)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.you = QLabel()
        self.you.setWordWrap(True)
        self.you.setTextFormat(Qt.TextFormat.PlainText)
        self.crew_line = QLabel()  # rich text: everything from the network is escaped
        self.crew_line.setWordWrap(True)
        self.crew_line.setTextFormat(Qt.TextFormat.RichText)
        self.crew_line.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.crew_line.linkActivated.connect(self.pick)
        self.crew_line.setVisible(False)
        self.nav_text = QLabel()
        self.nav_text.setWordWrap(True)
        self.nav_text.setTextFormat(Qt.TextFormat.PlainText)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.nav_row = QWidget()
        nav = QHBoxLayout(self.nav_row)
        nav.setContentsMargins(0, 0, 0, 0)
        nav.addWidget(self.nav_text, 1)
        nav.addWidget(self.stop_button)
        self.nav_row.setVisible(False)

        self.view = MapView()
        self.view.dot_clicked.connect(self._dot_clicked)
        self.legend = QLabel()
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        self.credit = QLabel()
        self.credit.setProperty("role", "hint")
        self.credit.setWordWrap(True)
        map_column = QWidget()
        column = QVBoxLayout(map_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.view, 1)
        column.addWidget(self.legend)
        column.addWidget(self.credit)

        self.picker = ScanPicker()
        self.picker.selected.connect(self._target_picked)
        self.picker.navigate.connect(self._navigate)
        self.picker.query_changed.connect(self._filter_changed)
        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.addWidget(map_column)
        self.split.addWidget(self.picker)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 1)
        self.split.setChildrenCollapsible(False)

        box = QVBoxLayout(self)
        box.addLayout(top)
        box.addWidget(self.summary)
        box.addWidget(self.you)
        box.addWidget(self.crew_line)
        box.addWidget(self.nav_row)
        box.addWidget(self.split, 1)
        self._notice: tuple[str, bool] | None = None
        self.ages = QTimer(self)
        self.ages.setInterval(1000)
        self.ages.timeout.connect(self._show_you)
        self.ages.timeout.connect(self._show_crew)  # dims a member whose position stopped
        self.ages.start()
        self._show_you()
        self.set_access(False)

    # -- what the controller tells it -----------------------------------------------------

    def set_access(self, analyst: bool) -> None:
        """Analysts get the everyone view, the textures and the old scans; anyone else none."""
        self.analyst = analyst
        self.everyone_button.setEnabled(analyst)
        self.everyone_button.setToolTip(
            "Everyone's uploaded scans" if analyst else "For Analysts: ask an admin for the role"
        )
        self.picker.setVisible(analyst)
        if not analyst:
            self._uploaded = None
            self._textures.clear()
            self._texture_notes.clear()
            self.selected = None
            self.picker.select(None)
            if self.everyone:
                self.mine_button.setChecked(True)
                self.everyone = False
            self.texture_changed.emit()
        self._rebuild()

    def show_everyone(self, on: bool) -> None:
        """Switches to everyone's scans (or back) as if the button had been clicked."""
        if on and not self.analyst:
            return
        (self.everyone_button if on else self.mine_button).setChecked(True)
        self._set_everyone(on)

    def set_local(self, scans: list[ScanPosition]) -> None:
        self._local = scans
        self._rebuild()

    def set_uploaded(self, scans: list[ScanPosition] | None) -> None:
        self._uploaded = scans
        self._rebuild()

    def set_notice(self, text: str | None, error: bool = False) -> None:
        self._notice = (text, error) if text else None
        self._show_summary()

    def set_texture(self, body: str, pixmap: QPixmap | None, note: str = "") -> None:
        if pixmap is not None and not pixmap.isNull():
            self._textures[body] = pixmap
            self._texture_notes.pop(body, None)
        elif note:
            self._texture_notes[body] = note
        if body == self.body:
            self._draw()
        self.texture_changed.emit()

    def texture(self, body: str) -> QPixmap | None:
        """A body's texture, if an Analyst is logged in and it is loaded."""
        return self._textures.get(body) if self.analyst else None

    def want_texture(self, body: str) -> None:
        """Another view shows this body: loads its texture, unless that failed already."""
        if self.analyst and body not in self._textures and body not in self._texture_notes:
            self.texture_wanted.emit(body)

    def has_texture(self, body: str) -> bool:
        return body in self._textures

    @property
    def has_uploads(self) -> bool:
        """Everyone's scans are loaded (they stay until the role goes or Refresh)."""
        return self._uploaded is not None

    # -- what the app tells it --------------------------------------------------------------

    def set_position(self, position: Position | None) -> None:
        """A new live position (None: this read had none; the last one stays, ageing).

        Arriving on another planet or moon shows that body's map."""
        if position is None:
            return
        self._position_at = time.monotonic()
        self._where, at, body = where_text(position)
        me = (body, at) if body is not None and at is not None else None
        moved = me != self.me
        self.me = me
        self._my_course = self._courses.update("", body, at)
        if body != self._me_body:
            self._me_body = body
            if body is not None and body != self.body:
                self.pick(body)
                moved = False  # pick() drew everything
        if moved:
            self._draw_markers()
            self._show_legend()
        self._show_you()

    def set_crew(self, spots: Sequence[CrewSpot]) -> None:
        """Where the other members' ships are (empty: not shared, or no one shares theirs)."""
        self.crew = list(spots)
        self._crew_courses = {
            s.user_id: self._courses.update(s.user_id, s.body, s.at) for s in self.crew
        }
        self._courses.keep(["", *self._crew_courses])
        self._show_crew()

    def show_navigation(self, key: str | None, label: str = "", fix: NavFix | None = None) -> None:
        """The navigation's target (None: none) and its latest fix, for the line above the map."""
        changed = key != self.nav_key
        self.nav_key = key
        self.nav_row.setVisible(key is not None)
        if key is not None:
            self.nav_text.setText(f"Navigating to {label}" + self._fix_text(fix))
        if changed:
            self._draw_markers()

    @staticmethod
    def _fix_text(fix: NavFix | None) -> str:
        if fix is None or fix.age is None:
            return f": no position yet ({TURN_ON})"
        frame = fix.frame
        if frame is None:
            return ": no zone in common with it yet; fly to its planet, moon or field"
        parts = [format_distance(frame.distance)]
        if fix.closing_speed is not None:
            parts.append(format_speed(fix.closing_speed))
        if fix.eta is not None:
            parts.append(f"ETA {format_eta(fix.eta)}")
        if frame.approximate:
            parts.append("approximate until you reach its zone")
        if fix.age > STALE_S:
            parts.append(f"position {fix.age:.0f} s old")
        return " · " + " · ".join(parts)

    # -- building ---------------------------------------------------------------------------

    def _scans(self) -> list[ScanPosition]:
        if self.everyone and self._uploaded is not None:
            return merge_scans(self._local, self._uploaded)
        return self._local

    def _rebuild(self) -> None:
        scans = self._scans()
        self.by_body = cluster_points(scans)
        self.targets = scan_targets(scans) if self.analyst else []
        self.picker.set_targets(self.targets)
        if self.selected is not None and self._target(self.selected) is None:
            self.selected = None
        self._update_filter()
        self._show_bodies()

    def _update_filter(self) -> None:
        query = self.picker.query() if self.analyst else ""
        self.shown_keys = {t.key for t in self.targets if matches(t, query)} if query else None

    def _points(self, body: str | None) -> list[MapPoint]:
        """A body's dots: its clusters the old-scans filter lets through."""
        points = self.by_body.get(body or "", [])
        if self.shown_keys is None:
            return points
        return [p for p in points if p.cluster_key in self.shown_keys]

    def _filter_changed(self) -> None:
        self._update_filter()
        self._show_bodies(to_matches=True)

    def _show_bodies(self, to_matches: bool = False) -> None:
        """The body chips with their (filtered) cluster counts, the other bodies, and the map.

        Until someone picks a body the map shows the busiest one. `to_matches`: the filter
        changed, and a body without matches gives way to the one with the most."""
        choices = body_choices({body: self._points(body) for body in self.by_body})
        with_points = [c for c in choices if c[2] > 0]
        if to_matches:  # the body stays, also when the filter is cleared
            if with_points and not self._points(self.body):
                self.body = with_points[0][0]
        elif not self._picked or self.body not in BODIES:
            self.body = with_points[0][0] if with_points else (self.body or "pyro3")

        for button in self.chip_group.buttons():
            self.chip_group.removeButton(button)
            button.deleteLater()
        for body, name, count in with_points:
            chip = QPushButton(f"{name}  {count}")
            chip.setCheckable(True)
            chip.setChecked(body == self.body)
            chip.clicked.connect(lambda _=False, b=body: self.pick(b))
            self.chip_group.addButton(chip)
            self.chips.flow.addWidget(chip)
        self.chips.fit()

        self.others.blockSignals(True)
        self.others.clear()
        self.others.addItem("Other bodies…" if with_points else "Pick a body…", None)
        for body, name, count in choices:
            if count == 0:
                self.others.addItem(name, body)
        index = self.others.findData(self.body)
        self.others.setCurrentIndex(max(index, 0))
        self.others.blockSignals(False)
        self._draw()

    def pick(self, body: str) -> None:
        if body not in BODIES:
            return
        self._picked = True
        self.body = body
        for button in self.chip_group.buttons():
            button.setChecked(button.text().startswith(BODIES[body] + "  "))
        index = self.others.findData(body)
        self.others.setCurrentIndex(max(index, 0))
        self._draw()

    def _other_picked(self, index: int) -> None:
        body = self.others.itemData(index)
        if body:
            self.pick(body)

    def _set_everyone(self, on: bool) -> None:
        if on and not self.analyst:
            self.mine_button.setChecked(True)
            return
        if on == self.everyone:
            return
        self.everyone = on
        self.everyone_toggled.emit(on)
        self._rebuild()

    def _draw(self) -> None:
        body = self.body
        colors = deposit_colors(self.by_body.get(body or "", []))  # the same with any filter
        texture = self._textures.get(body or "") if self.analyst else None
        self.view.set_texture(texture)
        self.view.set_points(self._points(body), colors, ring_own=self.everyone)
        self.view.set_quantum_markers(self._quantum_markers())
        self._draw_markers()
        self._crew_drawn = ()  # another body: draw its members
        self._show_crew()
        self._show_legend()
        self._show_credit(texture, body)

    def _quantum_markers(self) -> list[QuantumMarker]:
        return quantum_markers(self.body) if self.qt_button.isChecked() else []

    def _show_legend(self) -> None:
        colors = deposit_colors(self.by_body.get(self.body or "", []))
        points = self._points(self.body)
        counts = Counter(p.deposit or UNKNOWN_DEPOSIT for p in points)
        qt = len(self._quantum_markers())
        crew = len(self._crew_here())
        qt_entry = (
            f'  <span style="color:{QT_MARKER_COLOR}">◆</span> quantum marker ({qt})' if qt else ""
        )
        self.legend.setText(
            "  ".join(
                f'<span style="color:{c}">●</span> {html.escape(d)} ({counts[d]})'
                for d, c in colors.items()
                if counts[d]
            )
            + (
                f'  <span style="color:{style.CYAN}">◯</span> scanned on this PC'
                if self.everyone and points
                else ""
            )
            + qt_entry
            + (f'  <span style="color:{style.CYAN}">▲</span> you' if self._me_here() else "")
            + (f'  <span style="color:{style.CYAN}">△</span> crew ({crew})' if crew else "")
        )

    def _show_credit(self, texture: QPixmap | None, body: str | None) -> None:
        build = quantum_markers_build(body)
        markers = f" Quantum markers from the game files, Star Citizen {build}."
        if texture is not None:
            self.credit.setText(
                CREDIT + " Wheel to zoom, drag to pan, double-click for the whole map." + markers
            )
        elif not self.analyst:
            self.credit.setText(
                "Planet textures are for Analysts. Wheel to zoom, drag to pan." + markers
            )
        else:
            note = self._texture_notes.get(body or "")
            self.credit.setText(
                (f"No texture: {note}" if note else "Loading the planet texture…") + markers
            )
            if not note and body:
                self.texture_wanted.emit(body)
        self._show_summary()

    # -- markers and picking ---------------------------------------------------------------

    def _me_here(self) -> LatLon | None:
        return self.me[1] if self.me is not None and self.me[0] == self.body else None

    def _spot(self, key: str | None) -> LatLon | None:
        """Where a cluster sits on the body shown: its dot, else its target's lat/lon."""
        if key is None:
            return None
        for p in self.by_body.get(self.body or "", []):
            if p.cluster_key == key:
                return (p.lat, p.lon)
        target = self._target(key)
        if target is not None and target.body == self.body and target.lat is not None:
            return (target.lat, target.lon)  # type: ignore[return-value]
        return None

    def _draw_markers(self) -> None:
        self.view.set_markers(
            self._me_here(),
            self._spot(self.nav_key),
            self._spot(self.selected),
            self._my_course,
        )

    def _crew_here(self) -> list[CrewSpot]:
        return [s for s in self.crew if s.body == self.body and s.at is not None]

    def _show_crew(self) -> None:
        """The other members on this body's map and in the line above it; redrawn only when
        what they show changed (a move, someone's position going stale, another body)."""
        now = time.time()
        drawn = tuple(
            (s.user_id, s.name, s.ship, s.where, s.at, *self._staleness(now - s.read_at))
            for s in self.crew
        ) + (self.body,)
        if drawn == self._crew_drawn:
            return
        self._crew_drawn = drawn
        self.view.set_crew(crew_marks(self.crew, self.body, now, self._crew_courses))
        self._show_crew_line(now)
        self._show_legend()

    @staticmethod
    def _staleness(age: float) -> tuple[bool, int]:
        """What of a position's age shows: stale or not, and its minutes once stale."""
        stale = age > CREW_STALE_S
        return stale, int(age // 60) if stale else 0

    def _show_crew_line(self, now: float) -> None:
        """ "Crew: Alice · Daymar · 12.34°, 56.78° · Bob · in open space …"; a planet or moon
        is a link that shows its map."""
        if not self.crew:
            self.crew_line.setVisible(False)
            return
        link = f"color:{style.CYAN}"
        parts = []
        for s in self.crew:
            where = html.escape(s.where)
            if s.body is not None and s.body != self.body:
                where = f'<a href="{s.body}" style="{link}">{where}</a>'
            age = now - s.read_at
            old = f" (position {format_age(age)} old)" if age > CREW_STALE_S else ""
            parts.append(f"<b>{html.escape(s.name)}</b>: {where}{old}")
        self.crew_line.setText("Crew: " + " · ".join(parts))
        self.crew_line.setVisible(True)

    def _target(self, key: str) -> ScanTarget | None:
        return next((t for t in self.targets if t.key == key), None)

    def _target_picked(self, key: str) -> None:
        """Picked in the list: show its body, ring its dot."""
        self.selected = key
        target = self._target(key)
        if target is not None and target.body is not None and target.body != self.body:
            self.pick(target.body)
        else:
            self._draw_markers()
        spot = self._spot(key)
        if spot is not None:
            self.view.show_point(spot)

    def _dot_clicked(self, key: str) -> None:
        if not self.analyst or self._target(key) is None:
            return
        self.selected = key
        self.picker.select(key)
        self._draw_markers()

    def _navigate(self, key: str) -> None:
        target = self._target(key)
        if self.analyst and target is not None:
            self.navigate_requested.emit(target)

    # -- text lines ---------------------------------------------------------------------------

    def _show_you(self) -> None:
        if not self._position_at:
            self.you.setText(f"You: no position yet ({TURN_ON}).")
            _set_role(self.you, "hint")
            return
        age = time.monotonic() - self._position_at
        stale = age > STALE_S
        self.you.setText(f"You: {self._where}" + (f" (read {age:.0f} s ago)" if stale else ""))
        _set_role(self.you, "hint" if stale else "")

    def _show_summary(self) -> None:
        if self._notice is not None:
            text, error = self._notice
            self.summary.setText(text)
            _set_role(self.summary, "issues" if error else "hint")
            return
        _set_role(self.summary, "")
        total = sum(len(p) for p in self.by_body.values())
        bodies = sum(1 for p in self.by_body.values() if p)
        points = self.by_body.get(self.body or "", [])
        whose = "everyone's uploads and this PC" if self.everyone else "this PC"
        if total == 0:
            self.summary.setText(
                f"No scans with a position on a planet or moon ({whose}). Positions come from the "
                "game's debug info (r_DisplayInfo) while you scan."
            )
            return
        name = BODIES.get(self.body or "", "—")
        shown = self._points(self.body)
        rocks = sum(p.rocks for p in shown)
        clusters = (
            f"{len(points)} clusters"
            if self.shown_keys is None
            else f"{len(shown)} of {len(points)} clusters match the filter"
        )
        qt = len(quantum_markers(self.body))
        self.summary.setText(
            f"{total} clusters on {bodies} {'body' if bodies == 1 else 'bodies'} ({whose}) · "
            f"{name}: {clusters}, {rocks} rocks, {qt} quantum marker{'' if qt == 1 else 's'}"
        )

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self.shown.emit()
