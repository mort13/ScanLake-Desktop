"""A window with the rocks of one cluster: what they hold together, then rock by rock.

It stays open beside the Overview and follows the cluster as scans are added. Another member's
rocks come from the network: everything is shown as plain text.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from scanlake_core.domain import crew
from scanlake_core.domain.navigation import ClusterSummary
from scanlake_core.domain.rocks import Rock, material_totals
from scanlake_desktop.ui.cluster_card import format_scu

NONE = "—"
TOTALS = ("Material", "SCU", "Rocks", "Quality (mean)")
ROCKS = ("#", "Mass", "SCU", "Resistance", "Instability", "Materials", "Scanned (UTC)")


def _number(value: float | None, unit: str = "") -> str:
    if value is None:
        return NONE
    text = f"{value:,.0f}" if value == int(value) else f"{value:,.2f}"
    return text + unit


def materials_text(rock: Rock) -> str:
    """One line per material, most first and inert last: "Gold 12.34 % · Q 500"."""
    ordered = sorted(rock.materials, key=lambda m: (m.inert, -m.amount))
    return "\n".join(
        f"{m.name} {m.amount:.2f} %" + (f" · Q {m.quality:.0f}" if m.quality is not None else "")
        for m in ordered
    )


class _Table(QTableWidget):
    def __init__(self, headers: Sequence[str], wide: int) -> None:
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels(list(headers))
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(wide, QHeaderView.ResizeMode.Stretch)
        self._wide = wide

    def fill(self, rows: Sequence[Sequence[str]]) -> None:
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                side = (
                    Qt.AlignmentFlag.AlignLeft if c == self._wide else Qt.AlignmentFlag.AlignRight
                )
                item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(r, c, item)

    def texts(self) -> list[list[str]]:
        return [
            [item.text() if (item := self.item(r, c)) else "" for c in range(self.columnCount())]
            for r in range(self.rowCount())
        ]


class ClusterDetails(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rocks")
        self.resize(720, 560)
        self.cluster_id = ""
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setProperty("role", "title")
        self.content = QLabel()
        self.content.setTextFormat(Qt.TextFormat.PlainText)
        self.note = QLabel()
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setProperty("role", "hint")
        self.note.setWordWrap(True)
        self.totals = _Table(TOTALS, 0)
        self.rocks = _Table(ROCKS, ROCKS.index("Materials"))
        box = QVBoxLayout(self)
        box.addWidget(self.title)
        box.addWidget(self.content)
        box.addWidget(self.note)
        box.addWidget(self.totals, 2)
        box.addWidget(self.rocks, 3)

    def show_cluster(self, summary: ClusterSummary) -> None:
        self.cluster_id = summary.cluster_id
        self.title.setText(crew.label(summary))
        count = "1 rock" if summary.rocks == 1 else f"{summary.rocks} rocks"
        centre = summary.centre
        place = f"{centre.zone}: {centre.readable()}" if centre else "no position"
        self.content.setText(f"{count} · {format_scu(summary.total_scu)} SCU · {place}")
        known = summary.details
        if len(known) >= summary.rocks:
            self.note.setText("")
        elif known:
            self.note.setText(f"Only the newest {len(known)} of {summary.rocks} rocks are shared.")
        else:
            self.note.setText(
                "The rocks of this cluster are not known here: its owner's ScanLake Desktop or "
                "the shared-session service is too old to send them."
            )
        self.note.setVisible(bool(self.note.text()))
        self.totals.fill(
            [
                [t.name, format_scu(t.scu), str(t.rocks), _number(t.quality and round(t.quality))]
                for t in material_totals(known)
            ]
        )
        first = summary.rocks - len(known) + 1
        self.rocks.fill(
            [
                [
                    str(first + i),
                    _number(rock.mass),
                    NONE if rock.volume is None else format_scu(rock.volume),
                    _number(rock.resistance, " %"),
                    _number(rock.instability),
                    materials_text(rock) or NONE,
                    rock.scanned_at[11:16] or NONE,
                ]
                for i, rock in enumerate(known)
            ]
        )
