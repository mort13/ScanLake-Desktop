"""Load the runtime assets: ship profiles, anchor templates, models, the upload format."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from scanlake_core.preprocess import Gray
from scanlake_core.profile.load import ProfileEntry, load_hud_profile, load_manifest
from scanlake_core.profile.model import HudProfile
from scanlake_core.vision.anchors import load_template
from scanlake_desktop.ship_updates import ENTRY_FILE, installed
from scanlake_io.ships import ShipEntry

log = logging.getLogger(__name__)

MODEL_NAMES = ("digit_crnn", "word_model2k")
NAME_MODEL = "name_crnn"  # reads names instead of word_model2k where a models folder has it


def _sha256(path: Path) -> str:
    return _sha256_cached(str(path), path.stat().st_mtime_ns)


@lru_cache(maxsize=16)
def _sha256_cached(path: str, _mtime: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Ship:
    key: str
    label: str
    hud: HudProfile
    templates: dict[str, Gray]


@dataclass(frozen=True)
class AssetSet:
    """The installed assets, with ship profiles from the Gateway and dev-mode edits on top.

    A profile or anchor file in `overrides/profiles` or `overrides/anchors` (dev-mode edits)
    replaces the file of the same name for every ship. Below that, a ship downloaded into
    `ships_dir/<key>/` (ship_updates.py) brings its own profile and anchors, which replace the
    installed ship of the same key or add a new ship. Everything else comes from `root`.
    """

    root: Path
    overrides: Path | None = None
    ships_dir: Path | None = None

    def profile_path(self, file: str, ship: str | None = None) -> Path:
        if ship is None:  # profile file names are unique: find the downloaded ship using it
            ship = next((k for k, e in self.downloaded().items() if e.profile == file), None)
        return self._pick("profiles", file, ship)

    def anchor_path(self, file: str, ship: str | None = None) -> Path:
        return self._pick("anchors", file, ship)

    def _pick(self, kind: str, file: str, ship: str | None = None) -> Path:
        if self.overrides is not None and (self.overrides / kind / file).exists():
            return self.overrides / kind / file
        if ship is not None and self.ships_dir is not None:
            own = self.ships_dir / ship / kind / file
            if (self.ships_dir / ship / ENTRY_FILE).exists() and own.exists():
                return own
        return self.root / kind / file

    def anchor_dirs(self, ship: str) -> list[Path]:
        """Where `ship`'s anchors are looked up, in order (to publish it as `_pick` loads it)."""
        dirs = [self.overrides / "anchors"] if self.overrides is not None else []
        if self.ships_dir is not None and (self.ships_dir / ship / ENTRY_FILE).exists():
            dirs.append(self.ships_dir / ship / "anchors")
        return [*dirs, self.root / "anchors"]

    def downloaded(self) -> dict[str, ShipEntry]:
        """The ships downloaded from the Gateway (key -> index entry)."""
        return installed(self.ships_dir) if self.ships_dir is not None else {}

    @property
    def models_dir(self) -> Path:
        """User-installed models (dev mode) when both are complete there, else the bundled ones."""
        if self.overrides is not None:
            user = self.overrides / "models"
            needed = [f"{n}{s}" for n in MODEL_NAMES for s in (".onnx", ".onnx.data", ".json")]
            if all((user / f).exists() for f in needed):
                return user
        return self.root / "models"

    def models_in_use(self) -> tuple[str, ...]:
        """The digit model and the model that reads names (see scanlake_inference.metadata)."""
        if (self.models_dir / f"{NAME_MODEL}.json").exists():
            return (MODEL_NAMES[0], NAME_MODEL)
        return MODEL_NAMES

    def model_stamp(self) -> str:
        """Changes when the model files change (so capture reloads its engine)."""
        d = self.models_dir
        return f"{d}:" + ",".join(
            str(int((d / f"{n}.onnx.data").stat().st_mtime_ns)) for n in self.models_in_use()
        )

    @property
    def bundled_format(self) -> Path:
        return self.root / "format" / "format.json"

    def manifest(self) -> list[ProfileEntry]:
        """The ships in list order: the installed ones (downloaded ones in place of the same
        key), then downloaded ships the installed set does not have."""
        entries = load_manifest(self.root / "profiles" / "manifest.json")
        downloaded = {k: ProfileEntry(k, e.label, e.profile) for k, e in self.downloaded().items()}
        out = [downloaded.pop(e.key, e) for e in entries]
        return out + list(downloaded.values())

    def ships(self) -> dict[str, Ship]:
        installed_ships = {
            e.key: e for e in load_manifest(self.root / "profiles" / "manifest.json")
        }
        downloaded = self.downloaded()
        ships: dict[str, Ship] = {}
        for entry in self.manifest():
            if entry.key in downloaded:
                try:
                    ships[entry.key] = self._load(entry, entry.key)
                    continue
                except (OSError, ValueError, KeyError) as err:  # fall back to the installed ship
                    log.warning("downloaded %s profile does not load: %s", entry.key, err)
                    if entry.key not in installed_ships:
                        continue
                    entry = installed_ships[entry.key]
            ships[entry.key] = self._load(entry, None)
        return ships

    def _load(self, entry: ProfileEntry, ship: str | None) -> Ship:
        hud = load_hud_profile(self._pick("profiles", entry.file, ship))
        capture = hud.main
        templates = {
            a.name: load_template(self._pick("anchors", a.template_path, ship))
            for a in (*capture.anchors, *capture.sub_anchors)
        }
        return Ship(entry.key, entry.label, hud, templates)

    def word_classes(self) -> tuple[str, ...]:
        meta = json.loads((self.models_dir / "word_model2k.json").read_text(encoding="utf-8"))
        return tuple(meta["wordClasses"])

    def model_versions(self) -> str:
        """Which model files read a capture (stored with it): name@sha256-prefix of the weights."""
        names = self.models_in_use()
        if self.models_dir != self.root / "models":
            return ",".join(
                f"{n}@{_sha256(self.models_dir / f'{n}.onnx.data')[:12]}" for n in names
            )
        try:
            lock = json.loads((self.root / "assets.lock.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        hashes = {a["path"]: a.get("sha256", "") for a in lock.get("assets", [])}
        return ",".join(f"{n}@{hashes.get(f'models/{n}.onnx.data', '')[:12]}" for n in names)
