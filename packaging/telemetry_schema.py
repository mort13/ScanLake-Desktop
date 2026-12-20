"""Checks the Game Telemetry schema in a StarCitizen.exe against the one Desktop ships.

    uv run python packaging/telemetry_schema.py "O:\\StarCitizen\\LIVE\\Bin64\\StarCitizen.exe"
    uv run python packaging/telemetry_schema.py EXE --write   # ...and ship the exe's schema

The game embeds its protobuf descriptors (sc/game/telemetry/v1/*.proto); this finds them in the
exe, prints every message, field, enum value and RPC added, removed or changed, and with --write
replaces apps/desktop/src/scanlake_desktop/telemetry/sc_game_telemetry_v1.desc. RSI publishes the
same .proto files with each game release (github.com/cig-oss/starcitizen-sdk); this needs no
download. Run it after every patch: RSI promises no compatibility between game releases.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from google.protobuf import descriptor_pb2 as d

SHIPPED = (
    Path(__file__).resolve().parent.parent
    / "apps/desktop/src/scanlake_desktop/telemetry/sc_game_telemetry_v1.desc"
)
# FileDescriptorProto fields: number -> wire type (None: either)
_FIELDS = {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: None, 11: None, 12: 2, 14: 0}
_LABEL = {1: "", 2: "required ", 3: "repeated "}


def _varint(b: bytes, i: int) -> tuple[int, int]:
    shift = value = 0
    while True:
        if i >= len(b) or shift > 63:
            raise ValueError
        c = b[i]
        i += 1
        value |= (c & 0x7F) << shift
        if not c & 0x80:
            return value, i
        shift += 7


def _end_of_descriptor(b: bytes, start: int) -> int:
    """Where the run of valid FileDescriptorProto fields from `start` ends."""
    i = end = start
    while i < len(b):
        try:
            tag, j = _varint(b, i)
            field, wire = tag >> 3, tag & 7
            if field not in _FIELDS or _FIELDS[field] not in (None, wire):
                break
            if wire == 2:
                length, j = _varint(b, j)
                j += length
            elif wire == 0:
                _, j = _varint(b, j)
            else:
                break
        except ValueError:
            break
        if j > len(b):
            break
        i = end = j
    return end


def extract(exe: bytes) -> d.FileDescriptorSet:
    found: dict[str, d.FileDescriptorProto] = {}
    for m in re.finditer(rb"sc/game/telemetry/[\w/]+\.proto", exe):
        start = m.start() - 2
        if start < 0 or exe[start] != 0x0A or exe[start + 1] != len(m.group(0)):
            continue
        fd = d.FileDescriptorProto()
        try:
            fd.ParseFromString(exe[start : _end_of_descriptor(exe, start)])
        except Exception:
            continue
        if fd.message_type or fd.service or fd.enum_type:
            if fd.name not in found or fd.ByteSize() > found[fd.name].ByteSize():
                found[fd.name] = fd
    # Imported files first, as protoc writes them
    return d.FileDescriptorSet(
        file=sorted(found.values(), key=lambda f: (bool(f.dependency), f.name))
    )


def _type(f: d.FieldDescriptorProto) -> str:
    if f.type_name:
        return f.type_name.lstrip(".")
    return d.FieldDescriptorProto.Type.Name(f.type).removeprefix("TYPE_").lower()


def members(fset: d.FileDescriptorSet) -> dict[str, list[str]]:
    """Every message, enum and service by full name -> its fields / values / RPCs."""
    out: dict[str, list[str]] = {}

    def message(m: d.DescriptorProto, prefix: str) -> None:
        name = f"{prefix}.{m.name}"
        out[name] = [
            ("optional " if f.proto3_optional else _LABEL[f.label])
            + f"{_type(f)} {f.name} = {f.number}"
            for f in m.field
        ]
        for e in m.enum_type:
            out[f"{name}.{e.name}"] = [f"{v.name} = {v.number}" for v in e.value]
        for n in m.nested_type:
            message(n, name)

    for fd in fset.file:
        for e in fd.enum_type:
            out[f"{fd.package}.{e.name}"] = [f"{v.name} = {v.number}" for v in e.value]
        for m in fd.message_type:
            message(m, fd.package)
        for s in fd.service:
            out[f"{fd.package}.{s.name}"] = [
                f"rpc {r.name}({r.input_type.lstrip('.')}) returns "
                f"({'stream ' if r.server_streaming else ''}{r.output_type.lstrip('.')})"
                for r in s.method
            ]
    return out


def diff(old: d.FileDescriptorSet, new: d.FileDescriptorSet) -> list[str]:
    a, b = members(old), members(new)
    lines: list[str] = []
    for name in sorted(set(a) | set(b)):
        if name not in a:
            lines.append(f"+ {name}")
            lines += [f"    + {x}" for x in b[name]]
        elif name not in b:
            lines.append(f"- {name}")
        elif a[name] != b[name]:
            lines.append(f"~ {name}")
            lines += [f"    - {x}" for x in a[name] if x not in b[name]]
            lines += [f"    + {x}" for x in b[name] if x not in a[name]]
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("exe", type=Path, help="StarCitizen.exe (LIVE or PTU Bin64)")
    parser.add_argument("--write", action="store_true", help="ship the exe's schema")
    args = parser.parse_args()

    new = extract(args.exe.read_bytes())
    if not new.file:
        print("no telemetry schema found in", args.exe)
        return 2
    old = d.FileDescriptorSet.FromString(SHIPPED.read_bytes())
    same = new.SerializeToString(deterministic=True) == old.SerializeToString(deterministic=True)
    print(f"{args.exe}: {', '.join(f.name for f in new.file)}")
    if same:
        print("identical to the shipped schema")
        return 0
    changes = diff(old, new)
    print("\n".join(changes) if changes else "same members, different bytes (options or order)")
    if args.write:
        SHIPPED.write_bytes(new.SerializeToString(deterministic=True))
        print("written to", SHIPPED)
    else:
        print("run again with --write to ship it, then check decode.py and the tests")
    return 1


if __name__ == "__main__":
    sys.exit(main())
