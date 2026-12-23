"""`scanlake-data`: check Parquet files and profiles against the upload format.

    scanlake-data verify-parquet FILE --kind scans     # would the Store accept this file?
    scanlake-data coverage PROFILE.json                # can this profile fill every column?
    scanlake-data publish-ship KEY --assets DIR [--upload]   # one ship profile to the Gateway
    scanlake-data withdraw-ship KEY [--upload]               # players use the installed one again

`--format` takes a URL or a local format.json (default: the Gateway's /api/format).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

from scanlake_core.format import Source, coverage, parse_format, validate_columns
from scanlake_core.profile.load import load_hud_profile
from scanlake_core.schema_map import slot_layout
from scanlake_io.format_source import fetch_format
from scanlake_io.parquet import column_types

DEFAULT_GATEWAY = "https://gateway.scanlake.rocks"


def default_format_url() -> str:
    explicit = os.environ.get("SCANLAKE_FORMAT_URL")
    if explicit:
        return explicit
    return os.environ.get("SCANLAKE_GATEWAY_URL", DEFAULT_GATEWAY).rstrip("/") + "/api/format"


def _verify(args: argparse.Namespace) -> int:
    fmt = parse_format(fetch_format(args.format))
    spec = fmt.file(args.kind)
    if spec is None:
        print(f"format v{fmt.version} has no {args.kind!r} file; it is not checked")
        return 0
    types = column_types(Path(args.file).read_bytes())
    violations = validate_columns(types, spec)
    for line in violations:
        print(f"  {line}")
    print(f"{args.kind}: {'does not match' if violations else 'matches'} format v{fmt.version}")
    return 1 if violations else 0


def _coverage(args: argparse.Namespace) -> int:
    fmt = parse_format(fetch_format(args.format))
    cov = coverage(fmt, slot_layout(load_hud_profile(Path(args.profile))))
    for b in cov.bindings:
        detail = ", ".join(b.rois) if b.rois else ""
        flag = (
            ""
            if b.source is not Source.UNBOUND
            else ("  MISSING" if b.required else "  (left out)")
        )
        print(f"  {b.kind:13} {b.column:18} {b.source.value:8} {detail}{flag}")
    if cov.complete:
        print(f"complete: this profile can fill format v{fmt.version}")
        return 0
    print(f"incomplete: nothing fills {cov.describe_missing()}")
    return 1


def _manifest(args: argparse.Namespace) -> int:
    from scanlake_io.manifest import build_manifest, upload_commands

    source = Path(args.source)
    manifest = build_manifest(source, args.version, args.min_app)
    out = Path(args.out) if args.out else source / "manifest.json"
    out.write_text(manifest.to_json(), encoding="utf-8")
    print(f"wrote {out}: {len(manifest.files)} files, version {manifest.version}")
    print("Upload (files first, manifest last):")
    for command in upload_commands(manifest, source):
        print(" ", command)
    return 0


def _gateway() -> str:
    return os.environ.get("SCANLAKE_GATEWAY_URL", DEFAULT_GATEWAY).rstrip("/")


def _profile_for(key: str, dirs: list[Path], live_file: str) -> tuple[Path, str]:
    """The profile file of ship `key` in the first folder that has it, and its manifest label."""
    from scanlake_core.profile.load import load_manifest

    file, label = live_file, ""
    for d in dirs:
        manifest = d / "profiles" / "manifest.json"
        entry = (
            next((e for e in load_manifest(manifest) if e.key == key), None)
            if manifest.exists()
            else None
        )
        if entry is not None:
            file = file or entry.file
            label = label or entry.label
    if not file:
        raise SystemExit(f"{key}: no manifest lists it and it is not published; pass --profile")
    for d in dirs:
        if (d / "profiles" / file).is_file():
            return d / "profiles" / file, label
    raise SystemExit(f"{file} is in none of: {', '.join(str(d / 'profiles') for d in dirs)}")


def _ship(args: argparse.Namespace) -> int:
    from scanlake_io import ship_publish
    from scanlake_io.ships import ShipIndexError

    gateway = args.gateway or _gateway()
    try:
        if args.command == "withdraw-ship":
            plan = ship_publish.plan_withdraw(gateway, args.key)
        else:
            dirs = [Path(d) for d in args.assets]
            live = ship_publish.fetch_index(gateway).get(args.key)
            if args.profile:
                profile, label = Path(args.profile), ""
            else:
                profile, label = _profile_for(args.key, dirs, live.profile if live else "")
            plan = ship_publish.plan_publish(
                gateway, args.key, profile, [d / "anchors" for d in dirs],
                label=args.label or (live.label if live else label), min_app_version=args.min_app,
            )  # fmt: skip
            print(f"profile: {profile}")
    except (ShipIndexError, httpx.HTTPError) as err:
        print(f"error: {err}")
        return 1
    for line in plan.describe():
        print(line)
    if plan.unchanged:
        return 0
    if not args.upload:
        print("dry run: add --upload to publish")
        return 0
    try:
        wrangler_dir = (
            Path(args.wrangler_dir) if args.wrangler_dir else ship_publish.gateway_checkout()
        )
        ship_publish.upload(plan, gateway, wrangler_dir)
    except (ship_publish.PublishError, httpx.HTTPError, ShipIndexError) as err:
        print(f"error: {err}")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # wrangler's output has emoji; cp1252 consoles don't
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    parser = argparse.ArgumentParser(
        prog="scanlake-data",
        description="Check Parquet files and profiles against the upload format.",
    )
    parser.add_argument("--format", default=default_format_url(), help="format URL or file")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify-parquet", help="check a Parquet file against the format")
    verify.add_argument("file")
    verify.add_argument("--kind", required=True, choices=["scans", "compositions", "confidences"])
    verify.set_defaults(run=_verify)
    cov = sub.add_parser("coverage", help="which source fills each format column")
    cov.add_argument("profile")
    cov.set_defaults(run=_coverage)
    man = sub.add_parser("manifest", help="build the desktop asset manifest of a folder")
    man.add_argument("source", help="folder with profiles/, anchors/, models/")
    man.add_argument("--version", required=True)
    man.add_argument("--min-app", default="0.1.0")
    man.add_argument("--out", help="default: <source>/manifest.json")
    man.set_defaults(run=_manifest)
    pub = sub.add_parser("publish-ship", help="publish one ship profile (and its anchors)")
    pub.add_argument("key", help="ship key, e.g. prospector")
    pub.add_argument(
        "--assets", action="append", required=True, metavar="DIR",
        help="folder laid out like assets/ (profiles/, anchors/); repeat, the first one wins",
    )  # fmt: skip
    pub.add_argument("--profile", help="profile file (default: by the manifests' file name)")
    pub.add_argument("--label", help="name in the ship list (needed for a new ship)")
    pub.add_argument("--min-app", default="", help="oldest app version that may use it")
    withdraw = sub.add_parser("withdraw-ship", help="remove one ship from the published index")
    withdraw.add_argument("key")
    for p in (pub, withdraw):
        p.add_argument("--upload", action="store_true", help="upload (default: show the plan)")
        p.add_argument("--gateway", help="default: $SCANLAKE_GATEWAY_URL or the live Gateway")
        p.add_argument(
            "--wrangler-dir",
            help="checkout whose wrangler to use (default: the ScanLake Gateway checkout next to "
            "this repo, else npx)",
        )
        p.set_defaults(run=_ship)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
