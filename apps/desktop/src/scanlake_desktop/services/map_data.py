"""Where the Map tab's scans and planet textures come from.

Everyone sees the scans of this PC (SQLite). Analysts (and admins) also get everyone's uploaded
ship positions, loaded when they log in, and the planet textures from the Dashboard's proxy,
with the Discord login's bearer token; the proxy asks ScanLake Auth whether the account is an
Analyst on every request:

GET {dashboard}/api/derived/consolidated/positions.parquet   Analysts only (401/403 otherwise)
GET {dashboard}/api/derived/consolidated/scans.parquet       public: deposit, cluster, location
GET {dashboard}/maps/<body>.jpg                              Analysts only

The positions stay in memory; the textures (VerseGuide's) are kept in the data folder.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import httpx

from scanlake_core.domain.capture import utc_timestamp
from scanlake_core.domain.planet_map import BODIES, ScanPosition

POSITIONS = "/api/derived/consolidated/positions.parquet"
SCANS = "/api/derived/consolidated/scans.parquet"


def _iso(microseconds: int | None) -> str:
    """Microseconds since 1970 (UTC) as the app writes timestamps; "" for none."""
    if microseconds is None:
        return ""
    return utc_timestamp(datetime.fromtimestamp(microseconds / 1e6, UTC))


class MapDataError(Exception):
    """The Dashboard refused or failed a request; the message is for the user."""


class MapDataClient:
    def __init__(
        self, base_url: str, texture_dir: Path, *, user_agent: str = "ScanLakeDesktop",
        http: httpx.Client | None = None,
    ) -> None:  # fmt: skip
        self.base_url = base_url.rstrip("/")
        self.texture_dir = texture_dir
        self.http = http or httpx.Client(timeout=60.0, headers={"User-Agent": user_agent})

    # -- everyone's uploads -------------------------------------------------------------

    def uploaded_scans(self, token: str) -> list[ScanPosition]:
        """Every Zone line of every uploaded scan with a position (blocking).

        All zones, not only planets and moons: the Map tab draws the planet ones, and any of
        them can be navigated to (scan_targets.py).
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        positions = pq.read_table(
            pa.BufferReader(self._get(POSITIONS, token)),
            columns=["capture_id", "zone_index", "zone", "pos_x", "pos_y", "pos_z"],
        ).to_pylist()
        if not positions:
            return []
        table = pq.read_table(
            pa.BufferReader(self._get(SCANS, None)),
            columns=[
                "capture_id", "cluster_id", "timestamp", "user_name", "deposit", "gravity_well",
                "region",
            ],
        )  # fmt: skip
        # As microseconds: turning a UTC timestamp into Python's would need the tz database
        stamps = table.column("timestamp").cast(pa.int64()).to_pylist()
        scans = table.drop_columns(["timestamp"]).to_pylist()
        by_capture = {s["capture_id"]: (s, us) for s, us in zip(scans, stamps, strict=True)}

        out: list[ScanPosition] = []
        for p in positions:
            found = by_capture.get(p["capture_id"])
            if found is None or None in (p["pos_x"], p["pos_y"], p["pos_z"]):
                continue  # a position whose scan was deleted, or unreadable numbers
            scan, us = found
            out.append(
                ScanPosition(
                    capture_id=p["capture_id"],
                    cluster_key=scan["cluster_id"] or p["capture_id"],
                    zone=p["zone"],
                    x=float(p["pos_x"]),
                    y=float(p["pos_y"]),
                    z=float(p["pos_z"]),
                    deposit=scan["deposit"] or None,
                    gravity_well=scan["gravity_well"] or "",
                    region=scan["region"] or "",
                    zone_index=int(p["zone_index"] or 0),
                    timestamp=_iso(us),
                    who=scan["user_name"] or "",
                )
            )
        return out

    # -- textures -----------------------------------------------------------------------

    def cached_texture(self, body: str) -> Path | None:
        path = self._texture_path(body)
        return path if path is not None and path.is_file() else None

    def texture(self, body: str, token: str) -> Path:
        """The body's texture, downloaded once and then kept (blocking)."""
        path = self._texture_path(body)
        if path is None:
            raise MapDataError(f"No texture for {body}")
        if path.is_file():
            return path
        content = self._get(f"/maps/{body}.jpg", token)
        if not content.startswith(b"\xff\xd8"):
            raise MapDataError("The texture is not a JPEG")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(content)
        os.replace(part, path)
        return path

    def forget_textures(self) -> None:
        """Deletes the kept textures (the account is no longer an Analyst)."""
        for body in BODIES:
            path = self._texture_path(body)
            if path is not None:
                path.unlink(missing_ok=True)

    def _texture_path(self, body: str) -> Path | None:
        return self.texture_dir / f"{body}.jpg" if body in BODIES else None

    # -- HTTP ---------------------------------------------------------------------------

    def _get(self, path: str, token: str | None) -> bytes:
        if not self.base_url:
            raise MapDataError("No Dashboard address configured")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            response = self.http.get(self.base_url + path, headers=headers)
        except httpx.HTTPError as err:
            raise MapDataError(f"The Dashboard is unreachable ({type(err).__name__})") from err
        if response.status_code == 401:
            raise MapDataError("Log in with Discord again")
        if response.status_code == 403:
            raise MapDataError("For Analysts only: ask an admin for the role")
        if response.status_code != 200:
            raise MapDataError(f"The Dashboard answered HTTP {response.status_code}")
        return response.content
