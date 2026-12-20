"""A telemetry frame as plain data, and what ScanLake makes of it.

No protobuf or gRPC here (see `decode`). Only what ScanLake uses is kept: the game's aUEC
balance, CrimeStat, player handle, vitals and contracts are never read.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

# Operator modes in which the scan panel is read (the player wants mining mode only)
HUD_MODES = frozenset({"MINING"})


@dataclass(frozen=True)
class Place:
    """A place in the game's star map: an engine id ("Nyx1") and the name shown ("Nyx I")."""

    id: str
    name: str


@dataclass(frozen=True)
class Vehicle:
    name: str  # "MISC Prospector"
    class_name: str  # "MISC_Prospector"
    manufacturer: str


@dataclass(frozen=True)
class TelemetryFrame:
    """One frame of the stream. Enum values are the game's names without their prefix
    ("MINING", "IN_GAME"); "" = unspecified, "#7" = a value this schema does not know."""

    game_state: str = ""  # IN_GAME | LOADING | FRONT_END
    menu_open: bool = False
    has_actor: bool = False  # False: no player (main menu, loading)
    operator_mode: str | None = None  # MINING, SCANNING, COMBAT, ...; None: not sent
    locomotion: str = ""  # SEATED | ON_FOOT | EVA
    crew_role: str = ""  # PILOT | GUNNER | CREW
    # Outermost first: system, star, planet, moon, local place. Only the system near a QT drop
    # point; the planet appears near the planet.
    location: tuple[Place, ...] = ()
    jurisdiction: Place | None = None
    vehicle: Vehicle | None = None  # the vehicle the player controls or sits in
    quantum: str = ""  # OFF | IDLE | ALIGNING | TRAVELING | COOLDOWN
    quantum_destination: Place | None = None
    shard: str = ""  # only with the game's Game Telemetry Debug Info on


def words(value: str) -> str:
    """ "QUANTUM_NAVIGATION" -> "quantum navigation"."""
    return value.replace("_", " ").lower()


def hud_idle_reason(frame: TelemetryFrame) -> str:
    """Why the scan panel cannot be on screen now; "" = it may be (read the screen).

    Unknown or missing values never stop the reading: only what the game clearly says does.
    """
    if frame.game_state == "LOADING":
        return "the game is loading"
    if frame.game_state == "FRONT_END":
        return "the game is in its main menu"
    if not frame.has_actor:
        return "no player in the game yet"
    if frame.menu_open:
        return "the game menu is open"
    mode = frame.operator_mode
    if mode is None or mode == "" or mode.startswith("#") or mode in HUD_MODES:
        return ""
    return f"{words(mode)} mode"


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _system_key(text: str) -> str:
    return _key(text).removesuffix("solarsystem").removesuffix("system")


def game_location(
    frame: TelemetryFrame, gravity_wells: Mapping[str, Sequence[str]]
) -> tuple[str, str] | None:
    """(system, gravity well) in ScanLake's names (`gravity_wells`: system -> its bodies).

    None: no system ScanLake knows. A gravity well of "" means none of the system's bodies is
    in the chain (deep space, a quantum drop point): the caller keeps what it has.
    """
    systems = {_system_key(name): name for name in gravity_wells}
    system = ""
    rest: tuple[Place, ...] = ()
    for i, place in enumerate(frame.location):
        found = systems.get(_system_key(place.name)) or systems.get(_system_key(place.id))
        if found:
            system, rest = found, frame.location[i + 1 :]
            break
    if not system:
        return None
    bodies = {_key(b): b for b in gravity_wells[system] if b != "Deep Space"}
    well = ""
    for place in rest:  # the innermost known body wins: a moon over its planet
        well = bodies.get(_key(place.name), well)
    return system, well


def ship_key(vehicle: Vehicle | None, ships: Iterable[tuple[str, str]]) -> str | None:
    """The ship profile (key, label pairs) the vehicle is, by a word of its class or name:
    MISC_Prospector -> prospector, ARGO_MOLE -> mole. None: no profile for it."""
    if vehicle is None:
        return None
    tokens = set(re.split(r"[^a-z0-9]+", f"{vehicle.class_name} {vehicle.name}".lower()))
    for key, label in ships:
        if key.lower() in tokens or label.lower() in tokens:
            return key
    return None


def describe(frame: TelemetryFrame) -> str:
    """A short line for the status bar: "MISC Prospector · Nyx I · mining"."""
    parts: list[str] = []
    if frame.game_state in ("LOADING", "FRONT_END"):
        return "loading" if frame.game_state == "LOADING" else "main menu"
    if frame.vehicle is not None:
        parts.append(frame.vehicle.name or frame.vehicle.class_name)
    if frame.location:
        parts.append(frame.location[-1].name or frame.location[-1].id)
    if frame.quantum in ("ALIGNING", "TRAVELING"):
        target = frame.quantum_destination
        parts.append(f"quantum to {target.name}" if target else "quantum travel")
    elif frame.operator_mode and not frame.operator_mode.startswith("#"):
        parts.append(words(frame.operator_mode))
    return " · ".join(parts) if parts else ("in game" if frame.has_actor else "no player")
