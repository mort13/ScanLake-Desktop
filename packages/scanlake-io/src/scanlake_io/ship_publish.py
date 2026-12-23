"""Publish or withdraw one ship profile on the Gateway (see scanlake_io.ships).

Reads the live ship index and works out what changes (`plan_publish`, `plan_withdraw`), then
uploads it one of two ways:

- `publish_via_gateway`: the Gateway's /api/ships/<key> with a ScanLake login; the Gateway asks
  ScanLake Auth whether that login is an admin, checks the files and writes the bucket. This is
  what the desktop app's dev mode uses.
- `upload`: wrangler with Cloudflare credentials, straight into the bucket (the files first, the
  index last). The `scanlake-data publish-ship` fallback for whoever runs the Cloudflare account.

Both read the index back afterwards.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from scanlake_io.manifest import FILES_PREFIX
from scanlake_io.ships import (
    SHIPS_KEY,
    ShipEntry,
    ShipIndex,
    ShipIndexError,
    build_entry,
    describe_change,
    parse_index,
    upload_commands,
)

DEFAULT_GATEWAY = "https://gateway.scanlake.rocks"


class PublishError(RuntimeError):
    pass


@dataclass(frozen=True)
class ShipPlan:
    key: str
    entry: ShipEntry | None  # None: withdraw the ship
    old: ShipEntry | None  # what the live index has now
    index: ShipIndex  # the index to upload
    local: dict[str, Path] = field(default_factory=dict)

    @property
    def unchanged(self) -> bool:
        if self.entry is None:
            return self.old is None
        return self.entry.same_content(self.old)

    def describe(self) -> list[str]:
        if self.entry is None:
            if self.old is None:
                return [f"{self.key} is not published: nothing to withdraw"]
            return [f"withdraw {self.key}: players use their installed profile again"]
        if self.unchanged:
            return [f"{self.key} is already published with these files"]
        lines = describe_change(self.entry, self.old)
        return lines if self.old is None else [f"update {self.key}"] + lines


def _client(http: httpx.Client | None) -> httpx.Client:
    return http or httpx.Client(timeout=20.0, follow_redirects=True)


def fetch_index(gateway: str, http: httpx.Client | None = None) -> ShipIndex:
    """The live ship index (empty when none is published)."""
    client = _client(http)
    response = client.get(
        f"{gateway.rstrip('/')}/{SHIPS_KEY}", headers={"Cache-Control": "no-cache"}
    )
    if response.status_code == 404:
        return ShipIndex()
    response.raise_for_status()
    return parse_index(response.json())


def plan_publish(
    gateway: str,
    key: str,
    profile: Path,
    anchor_dirs: Sequence[Path],
    label: str = "",
    min_app_version: str = "",
    http: httpx.Client | None = None,
) -> ShipPlan:
    """Publish `profile` as ship `key`; the label and app version default to the live entry's."""
    live = fetch_index(gateway, http)
    old = live.get(key)
    label = label or (old.label if old else "")
    if not label:
        raise ShipIndexError(f"{key} is a new ship: give it a label")
    min_app = min_app_version or (old.min_app_version if old else "0")
    entry, local = build_entry(key, label, profile, anchor_dirs, min_app)
    return ShipPlan(key, entry, old, live.with_ship(entry), local)


def plan_withdraw(gateway: str, key: str, http: httpx.Client | None = None) -> ShipPlan:
    live = fetch_index(gateway, http)
    return ShipPlan(key, None, live.get(key), live.without(key))


def gateway_checkout() -> Path | None:
    """The ScanLake Gateway checkout next to this repo (its wrangler is pinned there), if any."""
    try:
        path = Path(__file__).resolve().parents[4].parent / "ScanLake Gateway"
    except IndexError:  # a frozen app: no repo around it
        return None
    return path if (path / "wrangler.toml").is_file() else None


def wrangler(wrangler_dir: Path | None) -> list[str]:
    """How to run wrangler: the checkout's own (Gateway repo), else npx."""
    if wrangler_dir is not None:
        for name in ("wrangler.cmd", "wrangler"):
            local = wrangler_dir / "node_modules" / ".bin" / name
            if local.exists():
                return [str(local)]
    npx = shutil.which("npx")
    if npx is None:
        raise PublishError("wrangler needs Node.js: npx is not on PATH")
    return [npx, "--yes", "wrangler"]


def _on_gateway(gateway: str, sha: str, client: httpx.Client) -> bool:
    try:
        return client.head(f"{gateway.rstrip('/')}/{FILES_PREFIX}{sha}").status_code == 200
    except httpx.HTTPError:
        return False


def upload(
    plan: ShipPlan,
    gateway: str,
    wrangler_dir: Path | None,
    echo: Callable[[str], None] = print,
    http: httpx.Client | None = None,
    bucket: str = "scanlake-data",
) -> None:
    """Uploads the plan's files and index with wrangler, then checks the Gateway serves it."""
    client = _client(http)
    have = frozenset(
        f.sha256
        for f in (plan.entry.files if plan.entry else ())
        if _on_gateway(gateway, f.sha256, client)
    )
    runner = wrangler(wrangler_dir)
    env = {**os.environ, "WRANGLER_SEND_METRICS": "false", "NO_COLOR": "1", "FORCE_COLOR": "0"}
    with tempfile.TemporaryDirectory(prefix="scanlake-ships-") as tmp:
        index_file = Path(tmp) / "manifest.json"
        index_file.write_text(plan.index.to_json(), encoding="utf-8", newline="\n")
        for args in upload_commands(plan.entry, plan.local, index_file, bucket, have):
            echo("> wrangler " + " ".join(args[:4]))
            process = subprocess.run(
                [*runner, *args], cwd=wrangler_dir, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )  # fmt: skip
            output = (process.stdout + process.stderr).strip()
            if process.returncode != 0:
                raise PublishError(f"wrangler failed ({process.returncode}):\n{output}")
    _check_live(plan, gateway, client)
    skipped = len(have)
    echo(f"done: the Gateway serves the new index ({skipped} file(s) were already there)")


class NotAllowed(PublishError):
    """The Gateway refused the login: not logged in, expired, or not an admin."""


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _gateway_error(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error") or response.reason_phrase)
    except ValueError:
        return response.reason_phrase or str(response.status_code)


def publish_via_gateway(
    plan: ShipPlan,
    gateway: str,
    token: str | None,
    echo: Callable[[str], None] = print,
    http: httpx.Client | None = None,
) -> None:
    """Publishes (or withdraws) the plan through the Gateway with a ScanLake admin's login."""
    if not token:
        raise NotAllowed("Log in to ScanLake (with Discord) as an admin first")
    client = _client(http)
    url = f"{gateway.rstrip('/')}/api/ships/{plan.key}"
    headers = {"Authorization": f"Bearer {token}"}
    if plan.entry is None:
        echo(f"> DELETE /api/ships/{plan.key}")
        response = client.delete(url, headers=headers)
    else:
        entry = plan.entry
        body = {
            "label": entry.label,
            "min_app_version": entry.min_app_version,
            "profile": {
                "name": entry.profile,
                "data": _b64(plan.local[f"profiles/{entry.profile}"]),
            },
            "anchors": [
                {"name": f.path.split("/", 1)[1], "data": _b64(plan.local[f.path])}
                for f in entry.files
                if f.path.startswith("anchors/")
            ],
        }
        echo(f"> PUT /api/ships/{plan.key} ({len(entry.files)} files)")
        response = client.put(url, json=body, headers=headers)
    if response.status_code == 401:
        raise NotAllowed(f"{_gateway_error(response)} (log in with Discord under Account)")
    if response.status_code == 403:
        raise NotAllowed("Only ScanLake admins can publish ship profiles")
    if response.status_code >= 400:
        raise PublishError(
            f"the Gateway refused it ({response.status_code}): {_gateway_error(response)}"
        )
    _check_live(plan, gateway, client)
    echo("done: the Gateway serves the new index")


def _check_live(plan: ShipPlan, gateway: str, client: httpx.Client) -> None:
    now = fetch_index(gateway, client).get(plan.key)
    if plan.entry is None and now is not None:
        raise PublishError(f"the Gateway still lists {plan.key}")
    if plan.entry is not None and not plan.entry.same_content(now):
        raise PublishError(f"the Gateway does not serve the new {plan.key} entry yet")
