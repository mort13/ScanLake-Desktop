"""The Map tab: scan clusters on planets and moons, on VerseGuide's planet textures.

Everyone sees the scans of this PC. Analysts (a role the admins give in the Dashboard) can
switch to everyone's uploads, and see the planet textures; for anyone else the map is a plain
latitude/longitude grid. One dot per cluster at the mean ship position, coloured by deposit and
sized by its rocks; in the everyone view a ring marks the clusters scanned on this PC.

The panel only shows: `MapController` (map_controller.py) loads the scans and the textures.
"""

from __future__ import annotations

import html
from collections import Counter
from collections.abc import Sequence

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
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
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from scanlake_core.domain.planet_map import (
    BODIES,
    MapPoint,
    ScanPosition,
    body_choices,
    cluster_points,
    marker_size,
    merge_scans,
)
from scanlake_desktop.ui import style
from scanlake_desktop.ui.flow_layout import FlowArea

# The Dashboard's categorical chart colours (src/lib/chartTheme.js there), in the same order
DEPOSIT_COLORS = ("#c68206", "#407bc5", "#34893c", "#d56a8f", "#7b50b9", "#08a2af")
UNKNOWN_DEPOSIT = "unknown deposit"
SCALE = 10.0  # scene units per degree: the map is 3600 × 1800
GRID_STEP = 30  # degrees between grid lines
MAX_ZOOM = 40.0  # times the whole-map view
CREDIT = "Planet texture: VerseGuide (rendered with PlanetFab)."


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


def _set_role(label: QLabel, role: str) -> None:
    """The theme's label look (`hint`, `issues`, or none), applied at once."""
    if label.property("role") == role:
        return
    label.setProperty("role", role)
    label.style().unpolish(label)
    label.style().polish(label)


class MapView(QGraphicsView):
    """The map: a texture (or a dark field) with a 30° grid and one dot per cluster.

    Wheel zooms around the mouse, dragging pans, a double click shows the whole map again.
    Dots and labels keep their size in pixels at any zoom.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(style.BG))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMinimumHeight(240)
        self._zoomed = False
        self.texture_item: QGraphicsPixmapItem | None = None
        self.dots: list[QGraphicsEllipseItem] = []
        self._build_base()

    def _build_base(self) -> None:
        scene = self.scene()
        scene.setSceneRect(QRectF(0, 0, 360 * SCALE, 180 * SCALE))
        scene.addRect(scene.sceneRect(), QPen(Qt.PenStyle.NoPen), QBrush(QColor(style.BG_RAISED)))
        self._grid: list[QGraphicsItem] = []
        self.set_textured(False)

    def set_textured(self, textured: bool) -> None:
        """Grid lines dark over a texture, amber on the plain field."""
        for item in self._grid:
            self.scene().removeItem(item)
        self._grid = []
        color = QColor(10, 6, 2, 110) if textured else QColor(style.BORDER)
        pen = QPen(color)
        pen.setCosmetic(True)
        label_color = QColor(style.TEXT_MUTED)
        for lon in range(-180, 181, GRID_STEP):
            x, _ = scene_pos(0, lon)
            line = self.scene().addLine(x, 0, x, 180 * SCALE, pen)
            line.setZValue(1)
            self._grid.append(line)
            self._grid.append(self._label(f"{lon}°", x, 180 * SCALE, label_color))
        for lat in range(-90, 91, GRID_STEP):
            _, y = scene_pos(lat, 0)
            line = self.scene().addLine(0, y, 360 * SCALE, y, pen)
            line.setZValue(1)
            self._grid.append(line)
            if -90 < lat < 90:
                self._grid.append(self._label(f"{lat}°", 0, y, label_color))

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
        if self.texture_item is not None:
            self.scene().removeItem(self.texture_item)
            self.texture_item = None
        if pixmap is not None and not pixmap.isNull():
            item = QGraphicsPixmapItem(pixmap)
            item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            item.setScale(360 * SCALE / pixmap.width())
            item.setZValue(0.5)
            self.scene().addItem(item)
            self.texture_item = item
        self.set_textured(self.texture_item is not None)

    def set_points(
        self, points: Sequence[MapPoint], colors: dict[str, str], ring_own: bool
    ) -> None:
        for dot in self.dots:
            self.scene().removeItem(dot)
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
            dot.setToolTip(point_tooltip(p))
            dot.setData(0, p.cluster_key)
            self.scene().addItem(dot)
            self.dots.append(dot)

    # -- zoom and pan ---------------------------------------------------------------------

    def fit(self) -> None:
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoomed = False

    def _fit_scale(self) -> float:
        rect = self.scene().sceneRect()
        view = self.viewport().rect()
        return min(view.width() / rect.width(), view.height() / rect.height())

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120
        if not steps:
            return
        current = self.transform().m11()
        base = self._fit_scale()
        target = min(max(current * 1.25**steps, base), base * MAX_ZOOM)
        if target == base:
            self.fit()
            return
        self.scale(target / current, target / current)
        self._zoomed = True

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.fit()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if not self._zoomed:
            self.fit()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._zoomed:
            self.fit()


class MapPanel(QWidget):
    shown = Signal()  # the tab came into view: time to read this PC's scans again
    refresh_clicked = Signal()
    everyone_toggled = Signal(bool)
    texture_wanted = Signal(str)  # body id: an Analyst looks at it and it has no texture yet

    def __init__(self) -> None:
        super().__init__()
        self.analyst = False
        self.everyone = False
        self.body: str | None = None
        self._picked = False  # until someone picks a body, the map follows the busiest one
        self._local: list[ScanPosition] = []
        self._uploaded: list[ScanPosition] | None = None
        self.by_body: dict[str, list[MapPoint]] = {}
        self._textures: dict[str, QPixmap] = {}
        self._texture_notes: dict[str, str] = {}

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
        top.addWidget(self.mine_button)
        top.addWidget(self.everyone_button)
        top.addWidget(self.refresh_button)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.view = MapView()
        self.legend = QLabel()
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        self.credit = QLabel()
        self.credit.setProperty("role", "hint")
        self.credit.setWordWrap(True)

        box = QVBoxLayout(self)
        box.addLayout(top)
        box.addWidget(self.summary)
        box.addWidget(self.view, 1)
        box.addWidget(self.legend)
        box.addWidget(self.credit)
        self._notice: tuple[str, bool] | None = None
        self.set_access(False)

    # -- what the controller tells it -----------------------------------------------------

    def set_access(self, analyst: bool) -> None:
        """Analysts get the everyone view and the textures; anyone else neither."""
        self.analyst = analyst
        self.everyone_button.setEnabled(analyst)
        self.everyone_button.setToolTip(
            "Everyone's uploaded scans" if analyst else "For Analysts: ask an admin for the role"
        )
        if not analyst:
            self._uploaded = None
            self._textures.clear()
            self._texture_notes.clear()
            if self.everyone:
                self.mine_button.setChecked(True)
                self.everyone = False
        self._rebuild()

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

    def has_texture(self, body: str) -> bool:
        return body in self._textures

    @property
    def has_uploads(self) -> bool:
        """Everyone's scans are loaded (they stay until the role goes or Refresh)."""
        return self._uploaded is not None

    # -- building ---------------------------------------------------------------------------

    def _scans(self) -> list[ScanPosition]:
        if self.everyone and self._uploaded is not None:
            return merge_scans(self._local, self._uploaded)
        return self._local

    def _rebuild(self) -> None:
        self.by_body = cluster_points(self._scans())
        choices = body_choices(self.by_body)
        with_points = [c for c in choices if c[2] > 0]
        if not self._picked or self.body not in BODIES:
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
        points = self.by_body.get(body or "", [])
        colors = deposit_colors(points)
        texture = self._textures.get(body or "") if self.analyst else None
        self.view.set_texture(texture)
        self.view.set_points(points, colors, ring_own=self.everyone)
        self.legend.setText(
            "  ".join(
                f'<span style="color:{c}">●</span> {html.escape(d)}'
                f" ({sum(1 for p in points if (p.deposit or UNKNOWN_DEPOSIT) == d)})"
                for d, c in colors.items()
            )
            + (
                '  <span style="color:#b8f0ff">◯</span> scanned on this PC'
                if self.everyone and points
                else ""
            )
        )
        if texture is not None:
            self.credit.setText(
                CREDIT + " Wheel to zoom, drag to pan, double-click for the whole map."
            )
        elif not self.analyst:
            self.credit.setText("Planet textures are for Analysts. Wheel to zoom, drag to pan.")
        else:
            note = self._texture_notes.get(body or "")
            self.credit.setText(f"No texture: {note}" if note else "Loading the planet texture…")
            if not note and body:
                self.texture_wanted.emit(body)
        self._show_summary()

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
        rocks = sum(p.rocks for p in points)
        self.summary.setText(
            f"{total} clusters on {bodies} {'body' if bodies == 1 else 'bodies'} ({whose}) · "
            f"{name}: {len(points)} clusters, {rocks} rocks"
        )

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self.shown.emit()
