"""The rocks of a cluster: one per saved scan, with what the scan panel said about it.

A cluster's summary carries them, so the Overview can list them and a shared session can tell
when a member scans a rock another member already saved. No Qt, no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scanlake_core.domain.capture import Capture

# The room's limits (`rocksPerCluster`, `materialsPerRock` and `material` in ScanLake Crew's
# shared/protocol.ts)
ROCKS_MAX = 60
MATERIALS_MAX = 8
MATERIAL_NAME_MAX = 60

INERT = "inert materials"  # what is no ore: listed last


@dataclass(frozen=True)
class RockMaterial:
    name: str
    amount: float  # percent of the rock's volume
    quality: float | None = None

    @property
    def inert(self) -> bool:
        return self.name.lower() == INERT


@dataclass(frozen=True)
class Rock:
    mass: float | None
    volume: float | None  # SCU
    resistance: float | None = None  # percent
    instability: float | None = None
    materials: tuple[RockMaterial, ...] = ()
    scanned_at: str = ""  # ISO 8601 UTC


def _parse(text: str) -> float | None:
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def rock_of(capture: Capture) -> Rock:
    """What a scan says about its rock; empty material rows are left out."""
    materials = []
    for row in capture.rows:
        texts = {column: value.text for column, value in row.items()}
        name, amount = texts.get("type", "").strip(), _parse(texts.get("amount", ""))
        if name and amount is not None:
            materials.append(RockMaterial(name, amount, _parse(texts.get("quality", ""))))
    return Rock(
        mass=_parse(capture.value("mass")),
        volume=_parse(capture.value("volume")),
        resistance=_parse(capture.value("resistance")),
        instability=_parse(capture.value("instability")),
        materials=tuple(materials),
        scanned_at=capture.timestamp,
    )


def same_rock(a: Rock, b: Rock) -> bool:
    """Whether two scans, taken by different players, are of one rock: the same mass, volume
    and materials. Resistance and instability are not compared: they say how a ship's laser
    does on the rock as much as what the rock is, and a differing one must not hide a double."""
    if a.mass is None or a.volume is None or not a.materials:
        return False  # too little to tell

    def made_of(rock: Rock) -> list[tuple[str, float, float]]:
        return sorted(
            (m.name, m.amount, -1.0 if m.quality is None else m.quality) for m in rock.materials
        )

    return (a.mass, a.volume) == (b.mass, b.volume) and made_of(a) == made_of(b)


@dataclass(frozen=True)
class MaterialTotal:
    """One material over all rocks of a cluster."""

    name: str
    scu: float
    rocks: int  # how many of them have it
    quality: float | None  # mean, weighted by SCU


def material_totals(rocks: Iterable[Rock]) -> list[MaterialTotal]:
    """What the rocks hold together, most SCU first, inert material last."""
    scu: dict[str, float] = {}
    count: dict[str, int] = {}
    rated: dict[str, list[tuple[float, float]]] = {}  # (SCU, quality)
    for rock in rocks:
        for name in {m.name for m in rock.materials}:
            count[name] = count.get(name, 0) + 1
        for m in rock.materials:
            part = (rock.volume or 0.0) * m.amount / 100.0
            scu[m.name] = scu.get(m.name, 0.0) + part
            if m.quality is not None:
                rated.setdefault(m.name, []).append((part, m.quality))
    totals = []
    for name, total in scu.items():
        known = rated.get(name, [])
        weight = sum(part for part, _ in known)
        quality = sum(part * q for part, q in known) / weight if weight > 0 else None
        totals.append(MaterialTotal(name, total, count[name], quality))
    return sorted(totals, key=lambda t: (t.name.lower() == INERT, -t.scu, t.name))


# -- wire ---------------------------------------------------------------------------------


def rocks_to_wire(rocks: Sequence[Rock]) -> list[dict[str, Any]]:
    """The newest rocks the room takes, oldest first."""
    return [
        {
            "mass": rock.mass,
            "volume": rock.volume,
            "resistance": rock.resistance,
            "instability": rock.instability,
            "materials": [
                [m.name[:MATERIAL_NAME_MAX], m.amount, m.quality]
                for m in rock.materials[:MATERIALS_MAX]
            ],
            "at": rock.scanned_at,
        }
        for rock in rocks[-ROCKS_MAX:]
    ]


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def rocks_from_wire(raw: object) -> tuple[Rock, ...]:
    """Another member's rocks; () from an older app or room, which send none."""
    if not isinstance(raw, list):
        return ()
    rocks = []
    for wire in raw:
        if not isinstance(wire, Mapping):
            continue
        materials = []
        listed = wire.get("materials")
        for m in listed if isinstance(listed, list) else ():
            if isinstance(m, list) and len(m) == 3 and isinstance(m[0], str):
                amount = _number(m[1])
                if amount is not None:
                    materials.append(RockMaterial(m[0], amount, _number(m[2])))
        at = wire.get("at")
        rocks.append(
            Rock(
                mass=_number(wire.get("mass")),
                volume=_number(wire.get("volume")),
                resistance=_number(wire.get("resistance")),
                instability=_number(wire.get("instability")),
                materials=tuple(materials),
                scanned_at=at if isinstance(at, str) else "",
            )
        )
    return tuple(rocks)
