"""Dev mode: publish assets for players.

Asset release: packages the current profiles, anchors and models (with your edits) and writes
`<out>/<version>/` with the files, `manifest.json` and `upload-commands.txt`. Nothing is
uploaded: run the listed wrangler commands yourself once you have checked the release. Players
get it from the Gateway on their next start.

Ship profile: publishes one ship's profile and anchors (as this app uses them, your edits
included) to the Gateway's ship index, with your ScanLake login: the Gateway lets only admins
publish. Players' apps pick it up within the hour, without a restart (scanlake_io.ships,
ship_updates.py).
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from scanlake_desktop.assets import AssetSet
from scanlake_desktop.tasks import run_in_background
from scanlake_io import ship_publish
from scanlake_io.manifest import Manifest, build_manifest, upload_commands


def prepare_release(
    assets: AssetSet, out_root: Path, version: str, min_app_version: str
) -> tuple[Path, Manifest, list[str]]:
    folder = out_root / version
    if folder.exists():
        shutil.rmtree(folder)
    for kind in ("profiles", "anchors"):
        shutil.copytree(assets.root / kind, folder / kind)
        if assets.overrides is not None and (assets.overrides / kind).exists():
            shutil.copytree(assets.overrides / kind, folder / kind, dirs_exist_ok=True)
    (folder / "models").mkdir(parents=True)
    for path in assets.models_dir.iterdir():  # the user's trained models when installed
        if path.suffix in (".onnx", ".data", ".json"):
            shutil.copyfile(path, folder / "models" / path.name)
    AssetSet(folder).ships()  # refuse to package a set the app cannot load
    manifest = build_manifest(folder, version, min_app_version)
    (folder / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    commands = upload_commands(manifest, folder)
    (folder / "upload-commands.txt").write_text(
        f"# Run from a folder with the Gateway's wrangler login, files first, manifest last:\n"
        f'cd "{folder}"\n' + "\n".join(commands) + "\n",
        encoding="utf-8",
    )
    return folder, manifest, commands


class ReleaseDialog(QDialog):
    def __init__(self, assets: AssetSet, out_root: Path, app_version: str, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("Prepare asset release")
        self.resize(760, 460)
        self.assets = assets
        self.out_root = out_root
        self.version = QLineEdit(time.strftime("%Y.%m.%d.%H%M"))
        self.min_app = QLineEdit("0.1.0" if app_version == "dev" else app_version)
        build = QPushButton("Build release")
        build.clicked.connect(self.build)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.copy_button = QPushButton("Copy commands")
        self.copy_button.setEnabled(False)
        self.open_button = QPushButton("Open folder")
        self.open_button.setEnabled(False)
        self.folder: Path | None = None
        self.copy_button.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.output.toPlainText())
        )
        self.open_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))
        )
        hint = QLabel(
            "Packages the profiles, anchors and models this app uses now, including your dev-mode "
            "edits and installed models. Nothing is uploaded: check the release, then run the "
            "commands (files first, manifest last)."
        )
        hint.setWordWrap(True)
        hint.setProperty("role", "hint")
        form = QFormLayout()
        form.addRow("Release version", self.version)
        form.addRow("Needs app version ≥", self.min_app)
        buttons = QHBoxLayout()
        for b in (build, self.copy_button, self.open_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        box = QVBoxLayout(self)
        box.addWidget(hint)
        box.addLayout(form)
        box.addLayout(buttons)
        box.addWidget(self.output, 1)

    def build(self) -> None:
        try:
            folder, manifest, commands = prepare_release(
                self.assets, self.out_root, self.version.text().strip(), self.min_app.text().strip()
            )
        except Exception as err:  # show any packaging problem instead of crashing
            self.output.setPlainText(f"Release not built: {err}")
            return
        self.folder = folder
        size = sum(f.size for f in manifest.files) / 1e6
        self.output.setPlainText(
            f"# {len(manifest.files)} files, {size:.1f} MB, in {folder}\n"
            f'cd "{folder}"\n' + "\n".join(commands)
        )
        self.copy_button.setEnabled(True)
        self.open_button.setEnabled(True)


def ship_source(assets: AssetSet, key: str, file: str) -> tuple[Path, list[Path]]:
    """Ship `key`'s profile and anchor folders, picked the way the app loads them."""
    return assets.profile_path(file, key), assets.anchor_dirs(key)


class PublishShipDialog(QDialog):
    """Publishes (or withdraws) one ship profile on the Gateway."""

    published = Signal(str)  # ship key; the app checks the Gateway again

    def __init__(
        self,
        assets: AssetSet,
        gateway: str,
        current: str,
        token: Callable[[], str | None],
        parent: QWidget | None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Publish ship profile")
        self.resize(720, 440)
        self.assets = assets
        self.gateway = gateway
        self.token = token  # the ScanLake login; the Gateway checks it is an admin's
        self.entries = assets.manifest()
        self.plan: ship_publish.ShipPlan | None = None
        self.ship = QComboBox()
        for e in self.entries:
            self.ship.addItem(e.label, e.key)
        self.ship.setCurrentIndex(max(0, self.ship.findData(current)))
        self.label = QLineEdit()
        self.min_app = QLineEdit()
        self.min_app.setPlaceholderText("as published (new ship: any)")
        self.source = QLineEdit()
        self.source.setReadOnly(True)
        hint = QLabel(
            "Uploads this ship's profile and anchors, as this app uses them (your edits "
            "included), with your ScanLake login: only admins may. Players get it within the "
            "hour, without an app update. Withdraw sends them back to the profile their app was "
            "installed with."
        )
        hint.setWordWrap(True)
        hint.setProperty("role", "hint")
        self.check_button = QPushButton("Check")
        self.publish_button = QPushButton("Publish")
        self.withdraw_button = QPushButton("Withdraw…")
        self.publish_button.setEnabled(False)
        self.check_button.clicked.connect(self.check)
        self.publish_button.clicked.connect(self.publish)
        self.withdraw_button.clicked.connect(self.withdraw)
        self.ship.currentIndexChanged.connect(self._ship_changed)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        form = QFormLayout()
        form.addRow("Ship", self.ship)
        form.addRow("Name in the ship list", self.label)
        form.addRow("Oldest app version", self.min_app)
        form.addRow("Profile", self.source)
        buttons = QHBoxLayout()
        for b in (self.check_button, self.publish_button, self.withdraw_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        box = QVBoxLayout(self)
        box.addWidget(hint)
        box.addLayout(form)
        box.addLayout(buttons)
        box.addWidget(self.output, 1)
        self._ship_changed()

    @property
    def key(self) -> str:
        return str(self.ship.currentData())

    def _source(self) -> tuple[Path, list[Path]]:
        entry = next(e for e in self.entries if e.key == self.key)
        return ship_source(self.assets, self.key, entry.file)

    def _ship_changed(self) -> None:
        entry = next(e for e in self.entries if e.key == self.key)
        self.label.setText(entry.label)
        profile, _ = self._source()
        self.source.setText(str(profile))
        self.source.setCursorPosition(0)
        self.plan = None
        self.publish_button.setEnabled(False)
        self.output.clear()

    def _busy(self, text: str) -> None:
        for b in (self.check_button, self.publish_button, self.withdraw_button):
            b.setEnabled(False)
        self.output.setPlainText(text)

    def _idle(self) -> None:
        self.check_button.setEnabled(True)
        self.withdraw_button.setEnabled(True)
        self.publish_button.setEnabled(
            self.plan is not None and self.plan.entry is not None and not self.plan.unchanged
        )

    def check(self) -> None:
        profile, anchors = self._source()
        key, label, min_app = self.key, self.label.text().strip(), self.min_app.text().strip()
        self._busy("Reading the published ships…")
        run_in_background(
            lambda: ship_publish.plan_publish(self.gateway, key, profile, anchors, label, min_app),
            self._planned,
        )

    def _planned(self, result: object) -> None:
        if isinstance(result, ship_publish.ShipPlan):
            self.plan = result
            self.output.setPlainText("\n".join(result.describe()))
        else:
            self.plan = None
            self.output.setPlainText(f"Cannot publish: {result}")
        self._idle()

    def publish(self) -> None:
        if self.plan is not None:
            self._upload(self.plan)

    def withdraw(self) -> None:
        key = self.key
        answer = QMessageBox.question(
            self, "Withdraw ship profile",
            f"Remove {self.ship.currentText()} from the published ships? Players go back to "
            "the profile their app was installed with (a ship that only came from the Gateway "
            "disappears from their list).",
        )  # fmt: skip
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._busy("Reading the published ships…")
        run_in_background(
            lambda: ship_publish.plan_withdraw(self.gateway, key), self._withdraw_planned
        )

    def _withdraw_planned(self, result: object) -> None:
        if not isinstance(result, ship_publish.ShipPlan):
            self.output.setPlainText(f"Cannot withdraw: {result}")
            self._idle()
        elif result.unchanged:
            self.output.setPlainText("\n".join(result.describe()))
            self._idle()
        else:
            self._upload(result)

    def _upload(self, plan: ship_publish.ShipPlan) -> None:
        lines: list[str] = plan.describe() + [""]
        self._busy("\n".join(lines) + "Uploading…")

        token = self.token()

        def run() -> list[str]:
            ship_publish.publish_via_gateway(plan, self.gateway, token, lines.append)
            return lines

        def done(result: object) -> None:
            if isinstance(result, list):
                self.output.setPlainText("\n".join(result))
                self.published.emit(plan.key)
            else:
                self.output.setPlainText("\n".join(lines) + f"\nFailed: {result}")
            self.plan = None
            self._idle()

        run_in_background(run, done)
