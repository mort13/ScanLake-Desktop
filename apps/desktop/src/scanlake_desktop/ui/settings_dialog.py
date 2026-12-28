"""Settings: player, capture, recognition, hotkeys, upload, advanced."""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from scanlake_desktop import paths
from scanlake_desktop.capture.source import Monitor
from scanlake_desktop.settings import Hotkeys, Region, Settings
from scanlake_desktop.ui.region_overlay import RegionOverlay
from scanlake_inference.registry import AUTO, BackendInfo


class KeyEdit(QLineEdit):
    """Press a key to bind it (F1-F12, letters, digits); Backspace clears."""

    def __init__(self, name: str) -> None:
        super().__init__(name.upper())
        self.setReadOnly(True)
        self.setPlaceholderText("press a key")
        self.key_name = name

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            self.key_name = ""
        elif Qt.Key.Key_F1 <= key <= Qt.Key.Key_F24:
            self.key_name = f"f{key - Qt.Key.Key_F1 + 1}"
        elif event.text() and event.text().isalnum() and len(event.text()) == 1:
            self.key_name = event.text().lower()
        else:
            return
        self.setText(self.key_name.upper())


class SettingsDialog(QDialog):
    benchmark_requested = Signal()

    def __init__(
        self,
        settings: Settings,
        monitors: list[Monitor],
        backends: list[BackendInfo],
        active_backend: str,
        parent: QWidget | None = None,
        *,
        telemetry_passphrase: str = "",
        telemetry_status: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(460)
        self._settings = settings
        self._monitors = monitors
        self._manual_region = settings.manual_region
        self._overlay: RegionOverlay | None = None

        tabs = QTabWidget()
        tabs.setUsesScrollButtons(False)  # the dialog is as wide as its tabs need
        tabs.addTab(self._player_tab(), "Player")
        tabs.addTab(self._capture_tab(), "Capture")
        tabs.addTab(self._game_tab(telemetry_passphrase, telemetry_status), "Game")
        tabs.addTab(self._recognition_tab(backends, active_backend), "Recognition")
        tabs.addTab(self._hotkeys_tab(), "Hotkeys")
        tabs.addTab(self._upload_tab(), "Upload")
        tabs.addTab(self._advanced_tab(), "Advanced")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(tabs)
        box.addWidget(buttons)

    # -- tabs ---------------------------------------------------------------

    def _player_tab(self) -> QWidget:
        s = self._settings
        self.user_name = QLineEdit(s.user_name)
        self.org = QLineEdit(s.org)
        user_id = QLineEdit(s.user_id)
        user_id.setReadOnly(True)
        copy = QPushButton("Copy")
        copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(s.user_id))
        id_row = QHBoxLayout()
        id_row.addWidget(user_id)
        id_row.addWidget(copy)
        form = QFormLayout()
        form.addRow("Name", self.user_name)
        form.addRow("Organisation", self.org)
        form.addRow("ScanLake ID", id_row)
        hint = QLabel("Your scans are uploaded under this anonymous ID.")
        hint.setProperty("role", "hint")
        form.addRow(hint)
        return _page(form)

    def _capture_tab(self) -> QWidget:
        s = self._settings
        self.monitor = QComboBox()
        for m in self._monitors:
            self.monitor.addItem(m.label(), m.index)
        self.monitor.setCurrentIndex(max(0, self.monitor.findData(s.monitor)))
        self.region_mode = QComboBox()
        self.region_mode.addItem("Automatic (from the ship profile)", "auto")
        self.region_mode.addItem("Manual", "manual")
        self.region_mode.setCurrentIndex(0 if s.region_mode == "auto" else 1)
        pick = QPushButton("Select region on screen…")
        pick.clicked.connect(self._pick_region)
        self.region_label = QLabel(self._region_text())
        self.region_label.setProperty("role", "hint")
        self.fps = QSpinBox()
        self.fps.setRange(1, 30)
        self.fps.setValue(s.fps)
        self.game_overlay = QCheckBox("Show the readings over the game, next to the scan panel")
        self.game_overlay.setChecked(s.game_overlay)
        self.game_overlay.setToolTip(
            "Needs borderless window mode. Kept out of the screen capture, so it is also not "
            "visible in screenshots or streams."
        )
        form = QFormLayout()
        form.addRow("Monitor", self.monitor)
        form.addRow("Capture region", self.region_mode)
        form.addRow("", pick)
        form.addRow("", self.region_label)
        self.nav_compass = QCheckBox("Show the navigation compass over the game")
        self.nav_compass.setChecked(s.nav_compass)
        self.nav_compass.setToolTip(
            "While a cluster on the Overview tab is the target: a ring whose dot points at it."
        )
        self.nav_compass_x = QSpinBox()
        self.nav_compass_y = QSpinBox()
        for spin, value in ((self.nav_compass_x, s.nav_compass_x),
                            (self.nav_compass_y, s.nav_compass_y)):  # fmt: skip
            spin.setRange(0, 100)
            spin.setSuffix(" %")
            spin.setValue(round(value * 100))
        compass_at = QHBoxLayout()
        compass_at.addWidget(QLabel("across"))
        compass_at.addWidget(self.nav_compass_x)
        compass_at.addWidget(QLabel("down"))
        compass_at.addWidget(self.nav_compass_y)
        compass_at.addStretch(1)
        form.addRow("Frames per second", self.fps)
        form.addRow(self.game_overlay)
        form.addRow(self.nav_compass)
        form.addRow("Compass position", compass_at)
        return _page(form)

    def _game_tab(self, passphrase: str, status: str) -> QWidget:
        s = self._settings
        self.telemetry = QCheckBox("Use the game's telemetry (Game Telemetry)")
        self.telemetry.setChecked(s.telemetry)
        self.passphrase = QLineEdit(passphrase)
        self.passphrase.setEchoMode(QLineEdit.EchoMode.Password)
        self.passphrase.setPlaceholderText("the Game Telemetry Passphrase from the game")
        show = QPushButton("Show")
        show.setCheckable(True)
        show.toggled.connect(
            lambda on: self.passphrase.setEchoMode(
                QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password
            )
        )
        passphrase_row = QHBoxLayout()
        passphrase_row.addWidget(self.passphrase)
        passphrase_row.addWidget(show)
        self.telemetry_status = QLabel(status or "—")
        self.telemetry_status.setProperty("role", "hint")
        self.telemetry_status.setWordWrap(True)
        self.telemetry_follow = QCheckBox("Follow the game's ship, system and body in the top bar")
        self.telemetry_follow.setChecked(s.telemetry_follow)
        self.telemetry_follow.setToolTip(
            "When the game reports another ship or place. What you pick by hand stays until it"
            " reports something new."
        )
        self.telemetry_gate = QCheckBox("Read the scan panel only in mining mode")
        self.telemetry_gate.setChecked(s.telemetry_gate)
        self.telemetry_gate.setToolTip(
            "Saves the CPU the panel search takes while you fly, walk or sit in a menu."
        )
        hint = QLabel(
            "In Star Citizen: Options › Comms, FOIP, VR & Head Tracking › Game Telemetry = Yes,"
            " Local Services Access = Local Only. Copy the Game Telemetry Passphrase shown there."
            " ScanLake reads only the ship, location, operator mode and game state: never your"
            " aUEC, CrimeStat or handle, and it never controls the game. Without it everything"
            " works as before."
        )
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        form = QFormLayout()
        form.addRow(self.telemetry)
        form.addRow("Passphrase", passphrase_row)
        form.addRow("Now", self.telemetry_status)
        form.addRow(self.telemetry_follow)
        form.addRow(self.telemetry_gate)
        form.addRow(hint)
        return _page(form)

    def _recognition_tab(self, backends: list[BackendInfo], active: str) -> QWidget:
        s = self._settings
        self.backend = QComboBox()
        self.backend.addItem("Automatic (fastest)", AUTO)
        for b in backends:
            label = b.label if b.available else f"{b.label} — {b.reason}"
            self.backend.addItem(label, b.id)
            if not b.available:
                item = self.backend.model().item(self.backend.count() - 1)  # type: ignore[attr-defined]
                item.setEnabled(False)
        self.backend.setCurrentIndex(max(0, self.backend.findData(s.backend)))
        running = QLabel(f"Running: {active or '—'}")
        running.setProperty("role", "hint")
        bench = QPushButton("Benchmark again")
        bench.clicked.connect(self.benchmark_requested.emit)
        self.vote_window = QDoubleSpinBox()
        self.vote_window.setRange(0.3, 10.0)
        self.vote_window.setSingleStep(0.1)
        self.vote_window.setSuffix(" s")
        self.vote_window.setValue(s.vote_window_s)
        form = QFormLayout()
        form.addRow("Engine", self.backend)
        form.addRow("", running)
        form.addRow("", bench)
        form.addRow("Voting window", self.vote_window)
        hint = QLabel("PyTorch engines take effect after a restart.")
        hint.setProperty("role", "hint")
        form.addRow(hint)
        return _page(form)

    def _hotkeys_tab(self) -> QWidget:
        h = self._settings.hotkeys
        self.key_stage, self.key_save, self.key_cluster = (
            KeyEdit(h.stage), KeyEdit(h.save), KeyEdit(h.new_cluster),
        )  # fmt: skip
        form = QFormLayout()
        form.addRow("Stage the current scan", self.key_stage)
        form.addRow("Save", self.key_save)
        form.addRow("New rock (cluster)", self.key_cluster)
        hint = QLabel(
            "These work while the game has focus; the game still sees the key. Hold the stage key "
            "to discard what is staged."
        )
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        form.addRow(hint)
        return _page(form)

    def _upload_tab(self) -> QWidget:
        s = self._settings
        self.export_dir = QLineEdit(s.export_dir)
        self.export_dir.setPlaceholderText("(off)")
        browse = QPushButton("…")
        browse.setFixedWidth(30)
        browse.clicked.connect(self._browse_export)
        row = QHBoxLayout()
        row.addWidget(self.export_dir)
        row.addWidget(browse)
        hint = QLabel("A session's scans upload when you close it, or right away with Upload now.")
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        self.upload_positions = QCheckBox("Upload ship positions")
        self.upload_positions.setChecked(s.upload_positions)
        positions_hint = QLabel(
            "With the game's debug info on (r_DisplayInfo), each scan also records where the"
            " ship was: its position in the asteroid field, planet or station it is in (and in"
            " the sector of the planet), else in the solar system. It is always kept on this"
            " computer and in saved batches; tick this to also upload it. In a shared session the"
            " other members see where your clusters are either way."
        )
        positions_hint.setProperty("role", "hint")
        positions_hint.setWordWrap(True)
        form = QFormLayout()
        form.addRow(hint)
        form.addRow("Also save batches to", row)
        form.addRow(self.upload_positions)
        form.addRow(positions_hint)
        return _page(form)

    def _advanced_tab(self) -> QWidget:
        s = self._settings
        self.dev_mode = QCheckBox("Developer mode (profile editor, labelers, training)")
        self.dev_mode.setChecked(s.dev_mode)
        self.collect_crops = QCheckBox("Keep ROI crops of saved scans as training data")
        self.collect_crops.setChecked(s.collect_crops)
        self.collect_crops.setToolTip(
            "Dev mode: crops land in the data folder's training/inbox for the labeler"
        )
        self.beep = QCheckBox("Beep on stage / save / error")
        self.beep.setChecked(s.beep)
        reset_assets = QPushButton("Reset ship profiles and models to the installed ones")
        reset_assets.setToolTip("Removes downloaded asset updates (used from the next start)")
        reset_assets.clicked.connect(self._reset_assets)
        open_data = QPushButton("Open data folder")
        open_data.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.data_dir())))
        )
        form = QFormLayout()
        form.addRow(self.dev_mode)
        form.addRow(self.collect_crops)
        form.addRow(self.beep)
        form.addRow(reset_assets)
        form.addRow(open_data)
        return _page(form)

    # -- helpers ------------------------------------------------------------

    def _region_text(self) -> str:
        r = self._manual_region
        return f"Manual region: {r.w}x{r.h} at {r.x},{r.y}" if r else "No manual region yet"

    def _pick_region(self) -> None:
        index = self.monitor.currentData()
        monitor = next((m for m in self._monitors if m.index == index), None)
        if monitor is None:
            return
        # Keep a reference: a parentless widget is deleted with its last Python reference
        self._overlay = overlay = RegionOverlay(monitor)

        def chosen(x: int, y: int, w: int, h: int) -> None:
            self._manual_region = Region(x=x, y=y, w=w, h=h)
            self.region_mode.setCurrentIndex(1)
            self.region_label.setText(self._region_text())

        overlay.selected.connect(chosen)
        overlay.start()

    def _reset_assets(self) -> None:
        from scanlake_desktop import ship_updates, updates

        updates.reset(paths.updates_dir())
        ship_updates.reset(paths.ships_dir())
        QMessageBox.information(self, "Reset", "Restart ScanLake Desktop to use the installed set.")

    def _browse_export(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Save batches to", self.export_dir.text())
        if folder:
            self.export_dir.setText(folder)

    def result_settings(self) -> Settings:
        s = self._settings.model_copy(deep=True)
        s.user_name = self.user_name.text().strip()
        s.org = self.org.text().strip()
        s.monitor = int(self.monitor.currentData())
        s.region_mode = self.region_mode.currentData()
        s.manual_region = self._manual_region
        s.fps = self.fps.value()
        s.game_overlay = self.game_overlay.isChecked()
        s.nav_compass = self.nav_compass.isChecked()
        s.nav_compass_x = self.nav_compass_x.value() / 100
        s.nav_compass_y = self.nav_compass_y.value() / 100
        s.telemetry = self.telemetry.isChecked()
        s.telemetry_follow = self.telemetry_follow.isChecked()
        s.telemetry_gate = self.telemetry_gate.isChecked()
        backend = str(self.backend.currentData())
        if backend != s.backend:
            s.auto_backend = None if backend == AUTO else s.auto_backend
        s.backend = backend
        s.vote_window_s = self.vote_window.value()
        s.hotkeys = Hotkeys(
            stage=self.key_stage.key_name,
            save=self.key_save.key_name,
            new_cluster=self.key_cluster.key_name,
        )
        s.export_dir = self.export_dir.text().strip()
        s.upload_positions = self.upload_positions.isChecked()
        s.dev_mode = self.dev_mode.isChecked()
        s.beep = self.beep.isChecked()
        s.collect_crops = self.collect_crops.isChecked()
        return s

    def result_passphrase(self) -> str:
        """The Game Telemetry passphrase (kept in the credential store, not in the settings)."""
        return self.passphrase.text().strip()


def _page(form: QFormLayout) -> QWidget:
    page = QWidget()
    page.setLayout(form)
    return page
