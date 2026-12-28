"""Scan positions on planets and moons as latitude/longitude, for the Map tab.

A position in a planet's or moon's zone is in metres from the body's centre, in a frame that
turns with the body (a hovering ship's positions stay within metres). Latitude and longitude
follow VerseGuide's converter (checked 2026-12-04 on Bloom: +X = 0°/0°, +Y = 0°/90°E,
+Z = north pole), which is also how their equirectangular textures are laid out (north up,
longitude −180° at the left edge, 0° in the middle).

The same rules as the Dashboard's Map tab (src/lib/planetMap.js there): keep them in step.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

from scanlake_core.domain.position import is_system_zone

LatLon = tuple[float, float]

# Body id (the game's object container name) -> name, in system order
BODIES: dict[str, str] = {
    "stanton1": "Hurston", "stanton1a": "Arial", "stanton1b": "Aberdeen", "stanton1c": "Magda",
    "stanton1d": "Ita",
    "stanton2": "Crusader", "stanton2a": "Cellin", "stanton2b": "Daymar", "stanton2c": "Yela",
    "stanton3": "ArcCorp", "stanton3a": "Lyria", "stanton3b": "Wala",
    "stanton4": "microTech", "stanton4a": "Calliope", "stanton4b": "Clio", "stanton4c": "Euterpe",
    "pyro1": "Pyro I", "pyro2": "Monox", "pyro3": "Bloom", "pyro4": "Pyro IV", "pyro5": "Pyro V",
    "pyro5a": "Ignis", "pyro5b": "Vatra", "pyro5c": "Adir", "pyro5d": "Fairo", "pyro5e": "Fuego",
    "pyro5f": "Vuur",
    "pyro6": "Terminus",
    "nyx1": "Nyx I",
}  # fmt: skip

# Zone names as read from the debug text, lower-cased with '?' (unreadable) as '_'. Pyro zones
# are the container names ("pyro5e"); Stanton's are "OOC_Stanton_4a_Calliope", misread as
# Stabton/Stapton/Stagton or with 00C.
_ZONE_PATTERNS = (
    (re.compile(r"^pyro(\d[a-f]?)$"), "pyro"),
    (re.compile(r"^[o0]{2}c_sta.ton_(\d[a-d]?)(?:_|$)"), "stanton"),
    (re.compile(r"^(?:[o0]{2}c_)?nyx_?(\d)(?:_|$)"), "nyx"),
)

# A cluster further than this share off its body's median radius is dropped (misread digits)
RADIUS_TOLERANCE = 0.1


def body_of(zone: str | None) -> str | None:
    """Body id of a planet or moon zone, else None (asteroid fields, stations, system, ship)."""
    if not isinstance(zone, str):
        return None
    z = zone.strip().lower().replace("?", "_")
    for pattern, prefix in _ZONE_PATTERNS:
        m = pattern.match(z)
        if m:
            body = prefix + m.group(1)
            return body if body in BODIES else None
    return None


def lat_lon(x: float, y: float, z: float) -> tuple[float, float, float] | None:
    """Body-centred x/y/z (any unit) -> (latitude°, longitude°, radius in that unit)."""
    r = math.sqrt(x * x + y * y + z * z)
    if not r > 0:
        return None
    return math.degrees(math.asin(z / r)), math.degrees(math.atan2(y, x)), r


def where(zone: str, x: float, y: float, z: float) -> tuple[str, str | None, LatLon | None]:
    """Where a ship at x/y/z in `zone` (its local zone) is, said for a person:
    (text, body id, lat/lon); body and lat/lon only on a planet or moon."""
    body = body_of(zone)
    if body is not None:
        found = lat_lon(x, y, z)
        if found is not None:
            lat, lon, _ = found
            return f"{BODIES[body]} · {lat:.2f}°, {lon:.2f}°", body, (lat, lon)
    if is_system_zone(zone):
        return "in open space, not near a planet or moon", None, None
    return f"in {zone} (not a planet or moon)", None, None


MIN_MOVE_DEG = 0.005  # what counts as a move: 23 m on the smallest moons, 90 m on microTech


class Courses:
    """Which way each ship flies over its planet or moon, from where it was before: the map
    turns the ships that way. Works without the camera angles, so for crewmates too."""

    def __init__(self) -> None:
        # ship -> (body, where the last move ended, its course)
        self._ships: dict[str, tuple[str, LatLon, float | None]] = {}

    def update(self, ship: str, body: str | None, at: LatLon | None) -> float | None:
        """Takes a ship's position; its course on the map in degrees clockwise from up, or None
        until it moved. A ship that stopped keeps its last course."""
        if body is None or at is None:
            self._ships.pop(ship, None)
            return None
        known = self._ships.get(ship)
        if known is None or known[0] != body:
            self._ships[ship] = (body, at, None)
            return None
        _, before, course = known
        north = at[0] - before[0]
        east = (at[1] - before[1] + 180.0) % 360.0 - 180.0  # the short way over ±180°
        if math.hypot(north, east) < MIN_MOVE_DEG:
            return course
        course = math.degrees(math.atan2(east, north)) % 360.0
        self._ships[ship] = (body, at, course)
        return course

    def keep(self, ships: Iterable[str]) -> None:
        """Forgets every ship but these."""
        wanted = set(ships)
        self._ships = {ship: known for ship, known in self._ships.items() if ship in wanted}


@dataclass(frozen=True)
class ScanPosition:
    """One scan with a position in some zone (only planet and moon zones end up on the map)."""

    capture_id: str
    cluster_key: str  # the cluster, or the capture itself when it has none
    zone: str
    x: float  # metres from the zone's origin
    y: float
    z: float
    deposit: str | None = None
    gravity_well: str = ""
    region: str = ""
    own: bool = False  # taken on this PC
    zone_index: int = 0  # the Zone line's place in the debug text, innermost first
    timestamp: str = ""  # ISO 8601 UTC, when the scan was taken
    who: str = ""  # the uploader's ScanLake name; "" for a scan of this PC


@dataclass(frozen=True)
class MapPoint:
    """One cluster on a body: the mean position of its scans."""

    body: str
    cluster_key: str
    lat: float
    lon: float
    r: float  # metres
    rocks: int
    deposit: str | None
    gravity_well: str
    region: str
    own: bool  # at least one of its scans was taken on this PC


@dataclass
class _Sum:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rocks: int = 0
    deposits: Counter[str] = field(default_factory=Counter)
    gravity_well: str = ""
    region: str = ""
    own: bool = False


def cluster_points(
    rows: Iterable[ScanPosition], tolerance: float = RADIUS_TOLERANCE
) -> dict[str, list[MapPoint]]:
    """Scan positions -> one point per cluster and body, by body id.

    A cluster's position is the mean of its scans'; its deposit is the most common one (ties:
    alphabetical). Rows outside planet and moon zones are ignored.
    """
    sums: dict[tuple[str, str], _Sum] = {}
    for row in rows:
        body = body_of(row.zone)
        if body is None or not all(math.isfinite(v) for v in (row.x, row.y, row.z)):
            continue
        s = sums.get((body, row.cluster_key))
        if s is None:
            s = sums[(body, row.cluster_key)] = _Sum(
                gravity_well=row.gravity_well, region=row.region
            )
        s.x += row.x
        s.y += row.y
        s.z += row.z
        s.rocks += 1
        s.own = s.own or row.own
        if row.deposit:
            s.deposits[row.deposit] += 1

    by_body: dict[str, list[MapPoint]] = {}
    for (body, key), s in sums.items():
        ll = lat_lon(s.x / s.rocks, s.y / s.rocks, s.z / s.rocks)
        if ll is None:
            continue
        deposit = min(s.deposits.items(), key=lambda kv: (-kv[1], kv[0]))[0] if s.deposits else None
        by_body.setdefault(body, []).append(
            MapPoint(
                body, key, ll[0], ll[1], ll[2], s.rocks, deposit, s.gravity_well, s.region, s.own
            )
        )
    for body, points in by_body.items():
        r0 = statistics.median(p.r for p in points)
        by_body[body] = [p for p in points if abs(p.r - r0) <= tolerance * r0]
    return by_body


def merge_scans(
    local: Iterable[ScanPosition], uploaded: Iterable[ScanPosition]
) -> list[ScanPosition]:
    """This PC's scans plus the uploaded ones it does not have (same capture id = same scan).

    A capture can have several zone rows (one per Zone line); a scan is the capture, so the
    local copy wins as a whole.
    """
    rows = list(local)
    have = {r.capture_id for r in rows}
    rows.extend(r for r in uploaded if r.capture_id not in have)
    return rows


def body_choices(by_body: dict[str, list[MapPoint]]) -> list[tuple[str, str, int]]:
    """(id, name, clusters) of every body: those with points first (most first), then the rest
    in system order."""
    with_points = sorted(
        ((b, BODIES[b], len(p)) for b, p in by_body.items() if p and b in BODIES),
        key=lambda c: (-c[2], c[1]),
    )
    have = {c[0] for c in with_points}
    return with_points + [(b, name, 0) for b, name in BODIES.items() if b not in have]


def marker_size(rocks: int) -> float:
    """Marker diameter in px for a cluster of `rocks` scans."""
    return min(28.0, 7.0 + 3.0 * math.sqrt(max(1, rocks)))


_MARKER_KINDS = {"LandingZone": "landing zone", "Outpost": "outpost", "NavPoint": "nav point"}


@dataclass(frozen=True)
class QuantumMarker:
    """A POI on a planet or moon that the game offers as a quantum travel destination."""

    name: str
    type: str  # the game's starmap type: LandingZone, Outpost, NavPoint
    lat: float
    lon: float

    @property
    def kind(self) -> str:
        return _MARKER_KINDS.get(self.type, "point of interest")


@cache
def _quantum_data() -> tuple[str, dict[str, str], dict[str, tuple[QuantumMarker, ...]]]:
    """(the build, the bodies read from another build, the markers by body)."""
    raw = json.loads(
        resources.files("scanlake_core.domain").joinpath("data/planet_pois.json").read_text("utf-8")
    )
    bodies = {
        body: tuple(QuantumMarker(m["name"], m["type"], m["lat"], m["lon"]) for m in markers)
        for body, markers in raw["bodies"].items()
    }
    return raw["build"], raw.get("bodyBuilds", {}), bodies


def quantum_markers(body: str | None) -> list[QuantumMarker]:
    """A body's quantum markers, landing zones last (they draw on top).

    `data/planet_pois.json` is made from the game files by Terrain/pois/extract_pois.py (the
    same file as the Dashboard's src/lib/planetPois.json): the POIs' positions in the body's
    own frame, so the same latitude/longitude as the scans.
    """
    markers = _quantum_data()[2].get(body or "", ())
    return sorted(markers, key=lambda m: m.type == "LandingZone")


def quantum_markers_build(body: str | None = None) -> str:
    """The game version a body's quantum markers were read from: "4.10.201.48085", or e.g.
    "PTU 5.0.203.46557" for a body LIVE does not have yet (Nyx I)."""
    build, body_builds, _ = _quantum_data()
    return body_builds.get(body or "", build)
