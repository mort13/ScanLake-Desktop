"""Feeds the Map tab: this PC's scans from SQLite, and for Analysts (admins included)
everyone's uploads, pulled when they log in and on Refresh, and the planet textures from the
Dashboard (services/map_data.py), each fetched off the GUI thread."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject
from PySide6.QtGui import QPixmap

from scanlake_desktop.db.database import Database
from scanlake_desktop.services.map_data import MapDataClient, MapDataError
from scanlake_desktop.tasks import run_in_background
from scanlake_desktop.ui.map_panel import MapPanel

log = logging.getLogger(__name__)

Runner = Callable[[Callable[[], Any], Callable[[Any], None]], None]


class MapController(QObject):
    def __init__(
        self,
        panel: MapPanel,
        db: Database,
        client: MapDataClient,
        token: Callable[[], str | None],
        run: Runner = run_in_background,
    ) -> None:
        super().__init__()
        self.panel = panel
        self.db = db
        self.client = client
        self.token = token
        self.run = run
        self.analyst = False
        self._loading_uploads = False
        self._loading_textures: set[str] = set()
        panel.shown.connect(self.reload_local)
        panel.refresh_clicked.connect(self.refresh)
        panel.everyone_toggled.connect(self._everyone)
        panel.texture_wanted.connect(self._texture)

    def set_analyst(self, analyst: bool) -> None:
        """The login changed. An Analyst (or admin) gets everyone's scans pulled at once, for
        the map and the old-scan list; losing the role drops them and the kept textures."""
        if analyst == self.analyst:
            return
        was = self.analyst
        self.analyst = analyst
        self.panel.set_notice(None)
        self.panel.set_access(analyst)
        if analyst:
            self.panel.show_everyone(True)  # -> _everyone(True) -> the download
        if was and not analyst:
            try:
                self.client.forget_textures()
            except OSError as err:
                log.warning("could not delete the map textures: %s", err)

    def reload_local(self) -> None:
        try:
            self.panel.set_local(self.db.map_scans())
        except Exception as err:  # a locked or damaged database must not break the tab
            log.exception("map: reading the local scans failed")
            self.panel.set_notice(f"Could not read this PC's scans: {err}", error=True)

    def refresh(self) -> None:
        self.reload_local()
        if self.panel.everyone:
            self._load_uploads()

    # -- everyone's uploads -----------------------------------------------------------------

    def _everyone(self, on: bool) -> None:
        if on and not self.panel.has_uploads:
            self._load_uploads()
        elif not on:
            self.panel.set_notice(None)

    def _load_uploads(self) -> None:
        token = self.token()
        if not self.analyst or not token:
            self.panel.set_notice(
                "Log in with Discord as an Analyst to see everyone's scans.", True
            )
            return
        if self._loading_uploads:
            return
        self._loading_uploads = True
        self.panel.set_notice("Loading everyone's uploaded scans…")
        self.run(lambda: self.client.uploaded_scans(token), self._uploads_loaded)

    def _uploads_loaded(self, result: Any) -> None:
        self._loading_uploads = False
        if not self.analyst:
            return  # logged out meanwhile
        if isinstance(result, MapDataError):
            self.panel.set_notice(f"Everyone's scans: {result}", error=True)
            return
        if isinstance(result, Exception):
            log.error("map: loading the uploads failed", exc_info=result)
            self.panel.set_notice(f"Everyone's scans: {type(result).__name__}", error=True)
            return
        self.panel.set_notice(None)
        self.panel.set_uploaded(result)

    # -- textures -------------------------------------------------------------------------

    def _texture(self, body: str) -> None:
        if not self.analyst or body in self._loading_textures or self.panel.has_texture(body):
            return
        cached = self.client.cached_texture(body)
        if cached is not None:
            self._show_texture(body, cached)
            return
        token = self.token()
        if not token:
            self.panel.set_texture(body, None, "log in with Discord")
            return
        self._loading_textures.add(body)
        self.run(lambda: self.client.texture(body, token), lambda r: self._texture_loaded(body, r))

    def _texture_loaded(self, body: str, result: Any) -> None:
        self._loading_textures.discard(body)
        if not self.analyst:
            return
        if isinstance(result, Exception):
            if not isinstance(result, MapDataError):
                log.error("map: loading the %s texture failed", body, exc_info=result)
            self.panel.set_texture(body, None, str(result) or type(result).__name__)
            return
        self._show_texture(body, result)

    def _show_texture(self, body: str, path: Path) -> None:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            path.unlink(missing_ok=True)  # a damaged download: fetch it again next time
            self.panel.set_texture(body, None, "the texture file could not be read")
            return
        self.panel.set_texture(body, pixmap)
