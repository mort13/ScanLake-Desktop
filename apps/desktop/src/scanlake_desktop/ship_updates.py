"""Ship profiles from the Gateway, one ship at a time (see scanlake_io.ships).

The app reads the ship index on start and every hour. A ship whose entry differs from the copy
in `<folder>/<key>/` is downloaded into a staging folder, checked (hashes, the profile parses,
every anchor decodes) and swapped in whole; a ship the index no longer lists is deleted, which
sends it back to the installed profile. `AssetSet(ships_dir=folder)` puts these ships on top of
the installed ones. A ship that fails stays as it was; the others still update.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx

from scanlake_core.profile.load import ProfileError, load_hud_profile
from scanlake_core.vision.anchors import load_template
from scanlake_io.manifest import FILES_PREFIX, sha256_file, version_tuple
from scanlake_io.ships import (
    SHIPS_KEY,
    ShipEntry,
    ShipIndex,
    ShipIndexError,
    anchor_files,
    parse_entry,
    parse_index,
)

log = logging.getLogger(__name__)

ENTRY_FILE = "ship.json"  # the index entry a downloaded ship folder was made from


@dataclass(frozen=True)
class ShipUpdateResult:
    status: str  # "current" | "updated" | "failed"
    changed: tuple[str, ...] = ()  # keys of ships downloaded or removed
    message: str = ""


def installed(folder: Path) -> dict[str, ShipEntry]:
    """The downloaded ships in `folder` (key -> entry), skipping folders that are not complete."""
    ships: dict[str, ShipEntry] = {}
    if not folder.is_dir():
        return ships
    for child in sorted(folder.iterdir()):
        try:
            entry = parse_entry(json.loads((child / ENTRY_FILE).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if entry.key == child.name:
            ships[entry.key] = entry
    return ships


def check_ship_folder(folder: Path, entry: ShipEntry) -> None:
    """Raises unless `folder` holds `entry`'s files and they load like the app loads them."""
    for f in entry.files:
        path = folder / f.path
        if not path.is_file() or path.stat().st_size != f.size or sha256_file(path) != f.sha256:
            raise ValueError(f"{f.path} does not match the index")
    profile = folder / "profiles" / entry.profile
    try:
        load_hud_profile(profile)
        anchors = anchor_files(json.loads(profile.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError, ProfileError) as err:
        raise ValueError(f"the {entry.key} profile does not load: {err}") from err
    for name in anchors:
        load_template(folder / "anchors" / name)  # FileNotFoundError if missing or not an image


class ShipUpdater:
    def __init__(
        self,
        gateway: str,
        folder: Path,
        bundled: Path,
        app_version: str,
        http: httpx.Client | None = None,
    ) -> None:
        self.gateway = gateway.rstrip("/")
        self.folder = folder
        self.bundled = bundled
        self.app_version = app_version
        self.http = http or httpx.Client(timeout=30.0, follow_redirects=True)

    def check(self) -> ShipUpdateResult:
        """Brings the downloaded ships in line with the Gateway's index (blocking)."""
        try:
            response = self.http.get(f"{self.gateway}/{SHIPS_KEY}", timeout=5.0)
            if response.status_code == 404:
                index = ShipIndex()  # nothing published (or withdrawn): installed profiles only
            else:
                response.raise_for_status()
                index = parse_index(response.json())
        except (httpx.HTTPError, ValueError, ShipIndexError) as err:
            return ShipUpdateResult("failed", message=f"cannot read the ship index: {err}")

        have = installed(self.folder)
        changed: list[str] = []
        problems: list[str] = []
        for entry in index.ships:
            if not self._usable(entry):
                continue  # needs a newer app; a copy this app already has stays
            if entry.same_content(have.get(entry.key)):
                continue
            try:
                self._install(entry)
                changed.append(entry.key)
            except (httpx.HTTPError, OSError, ValueError) as err:
                log.warning("ship %s not updated: %s", entry.key, err)
                problems.append(f"{entry.key}: {err}")
        listed = {s.key for s in index.ships}
        for key in have:
            if key not in listed:
                shutil.rmtree(self.folder / key, ignore_errors=True)
                changed.append(key)
        message = "; ".join(problems)
        if changed:
            return ShipUpdateResult("updated", tuple(changed), message)
        return ShipUpdateResult("failed" if problems else "current", (), message)

    def _usable(self, entry: ShipEntry) -> bool:
        if self.app_version == "dev":
            return True
        return version_tuple(self.app_version) >= version_tuple(entry.min_app_version)

    def _local_copies(self) -> dict[str, Path]:
        """sha256 -> a file already on disk (downloaded ships, then the installed set)."""
        known: dict[str, Path] = {}
        roots = [*(p for p in self.folder.glob("*") if p.is_dir()), self.bundled]
        for root in roots:
            for kind in ("profiles", "anchors"):
                for path in (root / kind).glob("*") if (root / kind).is_dir() else ():
                    if path.is_file():
                        known.setdefault(sha256_file(path), path)
        return known

    def _install(self, entry: ShipEntry) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        staging = self.folder / f".staging-{uuid.uuid4().hex[:8]}"
        try:
            local = self._local_copies()
            for f in entry.files:
                target = staging / f.path
                target.parent.mkdir(parents=True, exist_ok=True)
                if f.sha256 in local:
                    shutil.copyfile(local[f.sha256], target)
                else:
                    self._download(f"{self.gateway}/{FILES_PREFIX}{f.sha256}", target)
            check_ship_folder(staging, entry)
            (staging / ENTRY_FILE).write_text(json.dumps(entry.to_dict(), indent=2), "utf-8")
            self._activate(staging, self.folder / entry.key)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _download(self, url: str, target: Path) -> None:
        with self.http.stream("GET", url) as response:
            response.raise_for_status()
            with target.open("wb") as fh:
                for chunk in response.iter_bytes(1 << 20):
                    fh.write(chunk)

    def _activate(self, staging: Path, target: Path) -> None:
        old = self.folder / f".old-{uuid.uuid4().hex[:8]}"
        if target.exists():
            target.rename(old)  # Windows cannot rename over an existing folder
        staging.rename(target)
        shutil.rmtree(old, ignore_errors=True)


def reset(folder: Path) -> None:
    """Deletes the downloaded ships (the next check downloads them again)."""
    shutil.rmtree(folder, ignore_errors=True)
