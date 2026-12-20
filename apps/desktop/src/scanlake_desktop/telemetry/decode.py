"""The game's telemetry messages (protobuf) -> `TelemetryFrame`.

The schema is the game's own (package sc.game.telemetry.v1), kept next to this module as a
FileDescriptorSet that `packaging/telemetry_schema.py` extracts from StarCitizen.exe; after a
patch, that script says whether anything changed. RSI promises no compatibility between game
releases: a field a later game drops reads as unset, and an enum value this schema does not know
comes out as "#<number>".
"""

from __future__ import annotations

import functools
import re
from importlib import resources
from typing import Any

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import Message

from scanlake_desktop.telemetry.model import Place, TelemetryFrame, Vehicle

PACKAGE = "sc.game.telemetry.v1"
SCHEMA_FILE = "sc_game_telemetry_v1.desc"
STREAM_METHOD = f"/{PACKAGE}.GameTelemetryService/TelemetryStream"


@functools.cache
def _pool() -> descriptor_pool.DescriptorPool:
    data = resources.files(__package__).joinpath(SCHEMA_FILE).read_bytes()
    files = list(descriptor_pb2.FileDescriptorSet.FromString(data).file)
    pool = descriptor_pool.DescriptorPool()  # its own pool: never clashes with other protos
    added: set[str] = set()
    while files:  # each file after the files it imports
        ready = [f for f in files if all(dep in added for dep in f.dependency)]
        if not ready:
            raise ValueError(f"telemetry schema: unresolved imports in {[f.name for f in files]}")
        for f in ready:
            pool.AddSerializedFile(f.SerializeToString())
            added.add(f.name)
            files.remove(f)
    return pool


@functools.cache
def message_class(name: str) -> type[Message]:
    """A message class of the schema, e.g. "TelemetryStreamResponse"."""
    descriptor = _pool().FindMessageTypeByName(f"{PACKAGE}.{name}")
    return message_factory.GetMessageClass(descriptor)


def _has(msg: Any, field: str) -> bool:
    try:
        return bool(msg.HasField(field))
    except ValueError:  # a field without presence (a schema change): treat as unset
        return False


def _upper_snake(camel: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", camel).upper()


def _enum(msg: Any, field: str) -> str:
    """The enum value's name without its type prefix: "ACTOR_OPERATOR_MODE_MINING" -> "MINING"."""
    descriptor = msg.DESCRIPTOR.fields_by_name[field]
    number = int(getattr(msg, field))
    value = descriptor.enum_type.values_by_number.get(number)
    if value is None:
        return f"#{number}"
    name = value.name.removeprefix(_upper_snake(descriptor.enum_type.name) + "_")
    return "" if name == "UNSPECIFIED" else name


def _place(msg: Any) -> Place:
    return Place(str(msg.id), str(msg.display_name))


def decode(msg: Any) -> TelemetryFrame:
    """A `TelemetryStreamResponse` as a `TelemetryFrame`."""
    game = msg.game
    shard = ""
    if _has(game, "debug") and _has(game.debug, "shard_id"):
        shard = str(game.debug.shard_id)

    has_actor = _has(msg, "actor")
    operator_mode: str | None = None
    location: tuple[Place, ...] = ()
    jurisdiction: Place | None = None
    locomotion = crew_role = ""
    if has_actor:
        state = msg.actor.state
        locomotion, crew_role = _enum(state, "locomotion"), _enum(state, "crew_role")
        if _has(state, "operator_mode"):
            operator_mode = _enum(state, "operator_mode")
        if _has(state, "location"):
            location = tuple(_place(p) for p in state.location.hierarchy)
            if _has(state.location, "jurisdiction"):
                jurisdiction = _place(state.location.jurisdiction)

    vehicle: Vehicle | None = None
    quantum = ""
    destination: Place | None = None
    if _has(msg, "vehicle") and _has(msg.vehicle, "state"):
        vs = msg.vehicle.state
        vehicle = Vehicle(str(vs.name), str(vs.class_name), str(vs.manufacturer))
        if _has(vs, "quantum_travel"):
            quantum = _enum(vs.quantum_travel, "state")
            if _has(vs.quantum_travel, "destination"):
                destination = _place(vs.quantum_travel.destination)

    return TelemetryFrame(
        game_state=_enum(game, "state"),
        menu_open=bool(game.menu_open),
        has_actor=has_actor,
        operator_mode=operator_mode,
        locomotion=locomotion,
        crew_role=crew_role,
        location=location,
        jurisdiction=jurisdiction,
        vehicle=vehicle,
        quantum=quantum,
        quantum_destination=destination,
        shard=shard,
    )
