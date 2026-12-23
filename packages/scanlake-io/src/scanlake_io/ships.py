"""Ship profiles published one ship at a time, so a fixed or new profile needs no app release.

The Gateway serves an index at `public/desktop/ships/manifest.json` (re-read on every check:
keys ending in manifest.json are served no-cache) that lists, per ship, its profile and the
anchor images that profile uses. The files sit content-addressed at
`public/desktop/files/<sha256>`, like the whole asset sets of scanlake_io.manifest, so a URL
never changes content.

Publishing one ship: `build_entry` from a profile and the folders its anchors are in, merge it
into the live index (`ShipIndex.with_ship`), upload the files, then the index
(`upload_commands`). Removing a ship from the index sends players back to their bundled profile.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scanlake_core.profile.load import ProfileError, parse_hud_profile
from scanlake_core.vision.anchors import load_template
from scanlake_io.manifest import FILES_PREFIX, sha256_file

SCHEMA = 1
SHIPS_KEY = "public/desktop/ships/manifest.json"
KINDS = ("profiles", "anchors")
_KEY = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class ShipIndexError(ValueError):
    pass


@dataclass(frozen=True)
class ShipFile:
    path: str  # "profiles/<file>" or "anchors/<file>"
    sha256: str
    size: int


@dataclass(frozen=True)
class ShipEntry:
    key: str
    label: str
    profile: str  # the profile's file name, e.g. "prospector_relative_anchors_crnn.json"
    files: tuple[ShipFile, ...]
    revision: str = ""  # when it was published (UTC, ISO 8601)
    min_app_version: str = "0"
    published_by: str = ""  # the admin who published it through the Gateway ("Name (discord id)")

    def same_content(self, other: ShipEntry | None) -> bool:
        """Same label and files (the revision and app version aside)."""
        if other is None:
            return False
        mine = (self.key, self.label, self.profile, sorted(self.files, key=lambda f: f.path))
        theirs = (other.key, other.label, other.profile, sorted(other.files, key=lambda f: f.path))
        return mine == theirs

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "profile": self.profile,
            "revision": self.revision,
            "min_app_version": self.min_app_version,
            **({"published_by": self.published_by} if self.published_by else {}),
            "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in self.files],
        }


@dataclass(frozen=True)
class ShipIndex:
    ships: tuple[ShipEntry, ...] = ()
    updated: str = ""

    def get(self, key: str) -> ShipEntry | None:
        return next((s for s in self.ships if s.key == key), None)

    def with_ship(self, entry: ShipEntry) -> ShipIndex:
        """This index with `entry` in place of the ship with its key (or added at the end)."""
        if self.get(entry.key) is None:
            ships = (*self.ships, entry)
        else:
            ships = tuple(entry if s.key == entry.key else s for s in self.ships)
        return ShipIndex(ships, _now())

    def without(self, key: str) -> ShipIndex:
        return ShipIndex(tuple(s for s in self.ships if s.key != key), _now())

    def to_json(self) -> str:
        data = {
            "schema": SCHEMA,
            "updated": self.updated,
            "ships": [s.to_dict() for s in self.ships],
        }
        return json.dumps(data, indent=2) + "\n"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _plain_name(name: str) -> bool:
    return bool(name) and not any(c in name for c in '/\\:*?"<>|') and name not in (".", "..")


def parse_entry(data: Any) -> ShipEntry:
    if not isinstance(data, dict):
        raise ShipIndexError("a ship entry must be an object")
    key = str(data.get("key", ""))
    if not _KEY.match(key):
        raise ShipIndexError(f"bad ship key {key!r}")
    profile = str(data.get("profile", ""))
    if not _plain_name(profile) or not profile.endswith(".json"):
        raise ShipIndexError(f"{key}: bad profile file name {profile!r}")
    files = []
    for item in data.get("files", []):
        path = str(item.get("path", ""))
        kind, _, name = path.partition("/")
        if kind not in KINDS or not _plain_name(name):
            raise ShipIndexError(f"{key}: unsafe path {path!r}")
        sha = str(item.get("sha256", "")).lower()
        if not _SHA.match(sha):
            raise ShipIndexError(f"{key}: bad sha256 for {path}")
        files.append(ShipFile(path, sha, int(item.get("size", -1))))
    if not any(f.path == f"profiles/{profile}" for f in files):
        raise ShipIndexError(f"{key}: the profile {profile} is not among its files")
    return ShipEntry(
        key=key,
        label=str(data.get("label") or key),
        profile=profile,
        files=tuple(files),
        revision=str(data.get("revision", "")),
        min_app_version=str(data.get("min_app_version", "0")),
        published_by=str(data.get("published_by") or ""),
    )


def parse_index(data: Any) -> ShipIndex:
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ShipIndexError("not a ScanLake ship index (schema 1)")
    ships = tuple(parse_entry(s) for s in data.get("ships", []))
    keys = [s.key for s in ships]
    if len(keys) != len(set(keys)):
        raise ShipIndexError("a ship key is listed twice")
    return ShipIndex(ships, str(data.get("updated", "")))


def anchor_files(profile: dict[str, Any]) -> list[str]:
    """The anchor image files a profile's captures use (anchors and sub-anchors), in order."""
    hud = parse_hud_profile(profile)
    names: list[str] = []
    for capture in hud.captures.values():
        for anchor in (*capture.anchors, *capture.sub_anchors):
            if anchor.template_path and anchor.template_path not in names:
                names.append(anchor.template_path)
    return names


def build_entry(
    key: str,
    label: str,
    profile: Path,
    anchor_dirs: Sequence[Path],
    min_app_version: str = "0",
) -> tuple[ShipEntry, dict[str, Path]]:
    """The entry for one ship, and where each of its files is on disk ("anchors/x.png" -> path).

    Each anchor is taken from the first of `anchor_dirs` that has it. Refuses a profile that
    does not parse or an anchor that is missing or not an image, so a broken ship never goes up.
    """
    if not _KEY.match(key):
        raise ShipIndexError(f"bad ship key {key!r}: lower-case letters, digits, - and _")
    if not _plain_name(profile.name) or profile.suffix != ".json":
        raise ShipIndexError(f"bad profile file name {profile.name!r}")
    try:
        data = json.loads(profile.read_text(encoding="utf-8"))
        names = anchor_files(data)
    except (OSError, ValueError, KeyError, ProfileError) as err:
        raise ShipIndexError(f"{profile} is not a usable profile: {err}") from err
    local: dict[str, Path] = {f"profiles/{profile.name}": profile}
    for name in names:
        if not _plain_name(name):
            raise ShipIndexError(f"anchor {name!r}: must be a plain file name")
        found = next((d / name for d in anchor_dirs if (d / name).is_file()), None)
        if found is None:
            raise ShipIndexError(f"anchor {name} is in none of: {', '.join(map(str, anchor_dirs))}")
        try:
            load_template(found)
        except (FileNotFoundError, OSError) as err:
            raise ShipIndexError(f"anchor {found} is not an image: {err}") from err
        local[f"anchors/{name}"] = found
    files = tuple(ShipFile(rel, sha256_file(p), p.stat().st_size) for rel, p in local.items())
    entry = ShipEntry(key, label, profile.name, files, _now(), min_app_version)
    return entry, local


def describe_change(new: ShipEntry, old: ShipEntry | None) -> list[str]:
    """What publishing `new` over `old` changes, one line per file (and label)."""
    if old is None:
        return [f"new ship {new.key} ({new.label})"] + [f"  + {f.path}" for f in new.files]
    lines = []
    if new.label != old.label:
        lines.append(f"  label {old.label!r} -> {new.label!r}")
    before = {f.path: f.sha256 for f in old.files}
    after = {f.path: f.sha256 for f in new.files}
    for path in after:
        if path not in before:
            lines.append(f"  + {path}")
        elif before[path] != after[path]:
            lines.append(f"  ~ {path}")
    lines += [f"  - {path}" for path in before if path not in after]
    return lines


def upload_commands(
    entry: ShipEntry | None,
    local: dict[str, Path],
    index_file: Path,
    bucket: str = "scanlake-data",
    skip: frozenset[str] = frozenset(),
) -> list[list[str]]:
    """wrangler argument lists: the entry's files (minus the hashes in `skip`), then the index."""
    commands = []
    seen: set[str] = set(skip)
    for f in entry.files if entry is not None else ():
        if f.sha256 in seen:
            continue
        seen.add(f.sha256)
        commands.append(
            ["r2", "object", "put", f"{bucket}/{FILES_PREFIX}{f.sha256}",
             "--file", str(local[f.path].resolve()), "--remote"]
        )  # fmt: skip
    commands.append(
        ["r2", "object", "put", f"{bucket}/{SHIPS_KEY}", "--file", str(index_file.resolve()),
         "--content-type", "application/json", "--remote"]
    )  # fmt: skip
    return commands
