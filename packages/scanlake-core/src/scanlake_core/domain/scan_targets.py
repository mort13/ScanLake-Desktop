"""Old scans as navigation targets: the Map tab's list, for Analysts and admins.

Every scan with a position can be flown back to. Its cluster (a scan without one stands
alone) becomes a `ClusterSummary` like the Overview's: the mean position of its scans in every
frame from the local zone outward. `NavTracker` steers to it as to a cluster of the session, in
the innermost frame the live position shares with it:

- on a planet or moon, its own frame (it turns with the body), once the ship is in that zone;
- in an asteroid field, the field's frame;
- elsewhere, the solar system's: `Root` is the same on every server, `SolarSystem_<id>` is not.

Scans uploaded since 2026-11-21 keep only the local zone's line, so they can be found only from
inside that zone. Clusters on a planet or moon also get latitude and longitude for the map.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from scanlake_core.domain.navigation import ClusterSummary
from scanlake_core.domain.planet_map import BODIES, ScanPosition, body_of, lat_lon
from scanlake_core.domain.position import Position, ZonePosition, is_system_zone, zone_key


@dataclass(frozen=True)
class ScanTarget:
    """One cluster of old scans that can be navigated to."""

    summary: ClusterSummary  # cluster_id is the cluster (or lone scan) key; number is 0
    body: str | None  # planet or moon id of its local zone; None elsewhere
    lat: float | None  # degrees, on a planet or moon
    lon: float | None
    own: bool  # at least one of its scans was taken on this PC
    who: str  # the uploaders' names ("Alice, Bob"); "" when all were taken on this PC
    gravity_well: str = ""
    region: str = ""

    @property
    def key(self) -> str:
        return self.summary.cluster_id

    @property
    def place(self) -> str:
        """Where it is, for a list: the body's name, else the session's place, else the zone."""
        if self.body is not None:
            return BODIES[self.body]
        named = " · ".join(x for x in (self.gravity_well, self.region) if x)
        if named:
            return named
        zone = self.summary.local_zone
        return "open space" if is_system_zone(zone) else zone

    @property
    def date(self) -> str:
        """The day of its newest scan, YYYY-MM-DD."""
        return self.summary.last_scan[:10]


def target_label(target: ScanTarget) -> str:
    """ "Gold · 3 rocks · Pyro I", for the navigation's heading."""
    rocks = target.summary.rocks
    deposit = target.summary.deposit or "unknown deposit"
    return f"{deposit} · {rocks} rock{'' if rocks == 1 else 's'} · {target.place}"


def _frames(rows: list[ScanPosition]) -> tuple[ZonePosition, ...]:
    """One scan's frames from its local zone outward (`Position.frames`), from its Zone lines.

    `Position.frames` takes a lone line within 1 km of its zone's origin for the ship's own
    frame. Uploads since 2026-11-21 keep only the local zone's line, and an asteroid field's
    (or a planet's) never is the ship's, so such a line is kept.
    """
    zones = tuple(
        ZonePosition(r.zone_index, r.zone, r.x, r.y, r.z)
        for r in sorted(rows, key=lambda r: r.zone_index)
        if r.zone and all(math.isfinite(v) for v in (r.x, r.y, r.z))
    )
    if not zones:
        return ()
    frames = Position(zones).frames
    if not frames and len(zones) == 1:
        lone = zones[0]
        if body_of(lone.zone) is not None or zone_key(lone.zone).startswith("ab_"):
            return zones
    return frames


def scan_targets(rows: Iterable[ScanPosition]) -> list[ScanTarget]:
    """One target per cluster with a usable position, the most recently scanned first.

    `rows` are Zone lines (several per scan). A scan whose only line is the ship's own frame
    has nothing to navigate by and is left out.
    """
    by_capture: dict[str, list[ScanPosition]] = {}
    for row in rows:
        by_capture.setdefault(row.capture_id, []).append(row)

    clusters: dict[str, list[tuple[ScanPosition, tuple[ZonePosition, ...]]]] = {}
    for scan_rows in by_capture.values():
        frames = _frames(scan_rows)
        if frames:
            clusters.setdefault(scan_rows[0].cluster_key, []).append((scan_rows[0], frames))

    targets = []
    for key, scans in clusters.items():
        sums: dict[str, list[float]] = {}
        locals_: Counter[str] = Counter()
        for _, frames in scans:
            locals_[frames[0].zone] += 1
            for zone in frames:
                acc = sums.setdefault(zone.zone, [0.0, 0.0, 0.0, 0.0])
                acc[0] += zone.x
                acc[1] += zone.y
                acc[2] += zone.z
                acc[3] += 1
        centres = {name: (a[0] / a[3], a[1] / a[3], a[2] / a[3]) for name, a in sums.items()}
        local = locals_.most_common(1)[0][0]
        deposits = Counter(s.deposit for s, _ in scans if s.deposit)
        stamps = [s.timestamp for s, _ in scans if s.timestamp]
        summary = ClusterSummary(
            cluster_id=key,
            number=0,
            deposit=min(deposits.items(), key=lambda kv: (-kv[1], kv[0]))[0] if deposits else "",
            rocks=len(scans),
            total_scu=0.0,
            local_zone=local,
            centres=centres,
            first_scan=min(stamps, default=""),
            last_scan=max(stamps, default=""),
        )
        body = body_of(local)
        ll = lat_lon(*centres[local]) if body is not None else None
        first = scans[0][0]
        names = sorted({s.who for s, _ in scans if s.who and not s.own})
        targets.append(
            ScanTarget(
                summary=summary,
                body=body if ll is not None else None,
                lat=ll[0] if ll is not None else None,
                lon=ll[1] if ll is not None else None,
                own=any(s.own for s, _ in scans),
                who=", ".join(names),
                gravity_well=first.gravity_well,
                region=first.region,
            )
        )
    targets.sort(key=lambda t: (t.summary.last_scan, t.key), reverse=True)
    return targets


def matches(target: ScanTarget, query: str) -> bool:
    """Whether every word of `query` is found in its deposit, place, zone or uploaders."""
    haystack = " ".join(
        (
            target.summary.deposit,
            target.place,
            target.summary.local_zone,
            target.who,
            "this pc" if target.own else "",
            target.date,
        )
    ).lower()
    return all(word in haystack for word in query.lower().split())
