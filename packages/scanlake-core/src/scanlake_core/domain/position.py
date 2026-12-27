"""Where the ship was when a scan was taken, from the game's debug text (r_DisplayInfo).

The game draws plain text in the top-right corner of the screen, e.g.

    CamDir: -155  45 -179 FOV: 60 Focal: 3.00 FStop: 64.0
    Zone: MISC_Prospector_915731471510 Pos: -0.01m 9.72m 0.41m
    Zone: ab_mine_pyro_regionb_sml_001 Pos: -18.8743km -3354.15m 12.6396km
    Zone: SolarSystem_906804811333 Pos: -14427194.5960km 7825291.9814km -14901.0881km
    Zone: Root Pos: -14427194.5960km 7825291.9814km -14901.0881km

One `Zone:` line per reference frame, innermost first; how many there are depends on where the
ship is. `parse_position` turns the recognised lines into a `Position` with every coordinate in
metres. Only CamDir and Zone lines are kept: the rest of the debug text (session, server, ...)
never leaves the reader.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

UNKNOWN_GLYPH = "?"  # what the text reader writes where it recognises no glyph

_NUM = r"[-+]?\d+(?:\.\d+)?"
_UNIT = r"(km|m)"
_CAM_DIR = re.compile(rf"(?:^|\s)CamDir:\s*({_NUM})\s+({_NUM})\s+({_NUM})(?=\s|$)")
# A Zone line even when its numbers are unreadable ("CamPos Planet Zone: ..." has no Pos:)
_ZONE_LINE = re.compile(r"(?:^|\s)Zone:\s+\S.*\sP[o?][s?]:")
_ZONE = re.compile(
    rf"(?:^|\s)Zone:\s+(\S(?:.*?\S)?)\s+Pos:\s*"
    rf"({_NUM}){_UNIT}\s+({_NUM}){_UNIT}\s+({_NUM}){_UNIT}(?=\s|$)"
)
_METRES = {"m": 1.0, "km": 1000.0}

# Zones that span the whole system: the zone just inside them is the "local" one (asteroid
# cluster, planet, station) that places a scan on a map.
_SYSTEM_ZONES = ("SolarSystem", "Root")

# An area of a planet's surface, inside the planet's own zone (sector_ht_desert_001 on Nyx1)
_SECTOR_ZONE = "sector"

# The only zone inside the solar system this close to its origin is the vehicle's own frame
# (the pilot sits ~10 m from the ship's origin); planets and asteroid fields are km across.
VEHICLE_FRAME_M = 1000.0


def is_system_zone(zone: str) -> bool:
    """A zone spanning the whole system (`SolarSystem_…`, `Root`)."""
    return zone.startswith(_SYSTEM_ZONES)


# Misreads the text reader is known to make in zone names, and what the game wrote
_ZONE_MISREADS = (
    (re.compile(r"^[o0]{2}c_"), "ooc_"),  # OOC_Stanton_4a_Calliope read as 00C_…
    (re.compile(r"sta.ton"), "stanton"),  # … and as Stabton, Stapton, Stagton
    (re.compile(r"^ab_mi.e_"), "ab_mine_"),  # ab_mine_… read as ab_mibe_, ab_mipe_
)


def zone_key(zone: str) -> str:
    """A zone name with the reader's known misreads undone, for comparing two reads of it.

    Lower case, an unreadable glyph ("?") as the underscore it usually is, and the misreads in
    `_ZONE_MISREADS`; a scan's zone can then be matched with the live one read another day.
    """
    key = zone.strip().lower().replace(UNKNOWN_GLYPH, "_")
    for pattern, fixed in _ZONE_MISREADS:
        key = pattern.sub(fixed, key)
    return key


@dataclass(frozen=True)
class ZonePosition:
    index: int  # 0-based position of the Zone line in the debug text, top first
    zone: str
    x: float  # metres
    y: float
    z: float
    confidence: float = 1.0  # lowest glyph match score of the line, 0..1

    def readable(self) -> str:
        """x / y / z in km, or in m when the position is within 10 km of the zone's origin."""
        values = (self.x, self.y, self.z)
        if all(abs(v) < 10_000 for v in values):
            return " / ".join(f"{v:.1f}" for v in values) + " m"
        return " / ".join(f"{v / 1000:.2f}" for v in values) + " km"


@dataclass(frozen=True)
class Position:
    zones: tuple[ZonePosition, ...]
    cam_dir: tuple[float, float, float] | None = None

    @property
    def confidence(self) -> float:
        return min((z.confidence for z in self.zones), default=0.0)

    @property
    def local_zone(self) -> ZonePosition:
        """The zone just inside the solar system (the asteroid cluster, planet or station);
        the innermost zone when there is none."""
        local = self.zones[0]
        for zone in self.zones:
            if is_system_zone(zone.zone):
                break
            local = zone
        return local

    @property
    def frames(self) -> tuple[ZonePosition, ...]:
        """The local zone and every zone outside it; the vehicle's own frame is never included.

        With a ship in open space the innermost line (the ship) is also the only one inside the
        solar system, so `local_zone` names it: it is dropped when it sits next to its origin.
        """
        local = self.local_zone
        frames = self.zones[self.zones.index(local) :]
        if (
            not is_system_zone(local.zone)
            and math.dist((local.x, local.y, local.z), (0.0, 0.0, 0.0)) < VEHICLE_FRAME_M
            and sum(not is_system_zone(z.zone) for z in self.zones) == 1
        ):
            frames = frames[1:]
        return frames

    @property
    def regional_zone(self) -> ZonePosition | None:
        """The one zone that places the scan on a map: the local zone (asteroid field, planet,
        station), else the solar system's (`SolarSystem_…`, else `Root`) when the ship is in
        none; None when only the vehicle's own frame was read."""
        frames = self.frames
        return frames[0] if frames else None

    @property
    def saved_zones(self) -> tuple[ZonePosition, ...]:
        """The zones written to the `positions` file, in the order of the debug text: the
        regional zone and any sector inside it. Empty without a regional zone."""
        regional = self.regional_zone
        if regional is None:
            return ()
        inside = self.zones[: self.zones.index(regional)]
        return (*(z for z in inside if z.zone.lower().startswith(_SECTOR_ZONE)), regional)

    def summary(self) -> str:
        local = self.local_zone
        return f"{local.zone}: {local.readable()}"

    def details(self) -> str:
        lines = []
        if self.cam_dir is not None:
            lines.append("CamDir: " + " ".join(f"{v:g}" for v in self.cam_dir))
        lines += [f"{z.zone}: {z.readable()}" for z in self.zones]
        return "\n".join(lines)


def parse_position(lines: Iterable[str | tuple[str, float]]) -> Position | None:
    """The CamDir and Zone values in recognised debug-text lines; None without a Zone line.

    `lines` are texts or (text, score) pairs, top first. A Zone line whose numbers cannot be
    read is dropped but still counts for the index of the lines below it, so an index always
    names the same line of the game's text. An unrecognised glyph in a zone name is kept.
    Zone names are engine identifiers without spaces, so a gap in one is an underscore the
    reader saw too faintly (a 1 px line under the text) and becomes "_" again.
    """
    cam_dir: tuple[float, float, float] | None = None
    zones: list[ZonePosition] = []
    zone_lines = 0
    for line in lines:
        text, score = (line, 1.0) if isinstance(line, str) else line
        if cam_dir is None and (found := _CAM_DIR.search(text)):
            values = tuple(float(v) for v in found.groups())
            if all(math.isfinite(v) for v in values):
                cam_dir = (values[0], values[1], values[2])
            continue
        if not _ZONE_LINE.search(text):
            continue
        index = zone_lines
        zone_lines += 1
        found = _ZONE.search(text)
        if found is None:
            continue
        name, *parts = found.groups()
        name = re.sub(r"\s", "_", name)
        # 4 places: the game shows km with 4 decimals (0.1 mm); rounding drops float noise
        coords = [round(float(parts[i]) * _METRES[parts[i + 1]], 4) for i in (0, 2, 4)]
        if not all(math.isfinite(v) for v in coords):
            continue
        zones.append(ZonePosition(index, name, *coords, confidence=round(float(score), 4)))
    if not zones:
        return None
    return Position(zones=tuple(zones), cam_dir=cam_dir)
