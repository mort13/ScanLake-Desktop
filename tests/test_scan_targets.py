"""Old scans as navigation targets (scan_targets.py) and matching misread zone names."""

from __future__ import annotations

import pytest

from scanlake_core.domain.navigation import NavTracker, nav_frame
from scanlake_core.domain.planet_map import ScanPosition
from scanlake_core.domain.position import zone_key
from scanlake_core.domain.scan_targets import matches, scan_targets, target_label
from tests.test_navigation import FIELD, SHIP, SYSTEM, _position

R_PYRO1 = 411_900.0


def _row(
    capture: str,
    cluster: str,
    index: int,
    zone: str,
    xyz: tuple[float, float, float],
    *,
    deposit: str | None = "Gold",
    stamp: str = "2026-11-24T10:00:00.000Z",
    own: bool = False,
    who: str = "",
) -> ScanPosition:
    return ScanPosition(
        capture, cluster, zone, *xyz, deposit, "Pyro I", "", own, index, stamp, who
    )  # fmt: skip


@pytest.mark.parametrize(
    ("read", "game"),
    [
        ("00C_Stabton_4a_Calliope", "OOC_Stanton_4a_Calliope"),
        ("OOC?Stapton_4a_Calliope", "OOC_Stanton_4a_Calliope"),
        ("ab_mibe_pyro_regionc_med_015", "ab_mine_pyro_regionc_med_015"),
        ("ab_mipe_stapton4_med_003", "ab_mine_stanton4_med_003"),
        ("pyro1", "pyro1"),
    ],
)
def test_zone_key_undoes_known_misreads(read: str, game: str) -> None:
    assert zone_key(read) == zone_key(game)


def test_zone_key_keeps_different_zones_apart() -> None:
    assert zone_key("ab_mine_pyro_regionc_med_015") != zone_key("ab_mine_pyro_regionc_med_016")
    assert zone_key("pyro1") != zone_key("pyro5")


def test_a_misread_zone_still_shares_the_frame() -> None:
    rows = [_row("c", "k", 1, "ab_mibe_pyro_regionb_sml_001", (100.0, 0.0, 0.0))]
    (target,) = scan_targets(rows)
    live = _position((SHIP, 0, 9.7, 0.4), (FIELD, 400.0, 0.0, 0.0))
    frame = nav_frame(live, target.summary)
    assert frame is not None and frame.zone == FIELD and frame.distance == pytest.approx(300.0)


def test_targets_group_clusters_and_keep_every_frame_but_the_ship() -> None:
    rows = [
        # Two scans of one cluster in the field, with the ship's frame and the system's
        _row("a1", "k1", 0, SHIP, (0.0, 9.7, 0.4)),
        _row("a1", "k1", 1, FIELD, (100.0, 0.0, 0.0)),
        _row("a1", "k1", 2, SYSTEM, (1e9 + 100, 2e9, 0.0)),
        _row("a2", "k1", 0, SHIP, (0.0, 9.7, 0.4), deposit="Iron"),
        _row("a2", "k1", 1, FIELD, (300.0, 0.0, 0.0), deposit="Iron"),
        _row("a2", "k1", 2, SYSTEM, (1e9 + 300, 2e9, 0.0), deposit="Iron"),
        _row("a3", "k1", 1, FIELD, (200.0, 0.0, 0.0), stamp="2026-11-25T08:00:00.000Z"),
        # A scan uploaded since 2026-11-21: only the planet's line, and another uploader
        _row("p1", "k2", 1, "pyro1", (0.0, 0.0, R_PYRO1), deposit="Shale",
             stamp="2026-12-01T09:00:00.000Z", who="DocBanzai99"),
        # Only the ship's own frame: nothing to navigate by
        _row("s1", "k3", 0, SHIP, (0.0, 9.7, 0.4)),
    ]  # fmt: skip
    field, planet = sorted(scan_targets(rows), key=lambda t: t.key)
    assert [t.key for t in scan_targets(rows)] == ["k2", "k1"]  # newest first

    summary = field.summary
    assert (summary.rocks, summary.deposit, summary.local_zone) == (3, "Gold", FIELD)
    assert summary.centres[FIELD] == pytest.approx((200.0, 0.0, 0.0))
    assert summary.centres[SYSTEM] == pytest.approx((1e9 + 200, 2e9, 0.0))  # two scans had it
    assert SHIP not in summary.centres
    assert (summary.first_scan, summary.last_scan) == (
        "2026-11-24T10:00:00.000Z",
        "2026-11-25T08:00:00.000Z",
    )
    assert (field.body, field.lat, field.place, field.date) == (None, None, "Pyro I", "2026-11-25")

    assert (planet.body, planet.place, planet.who, planet.own) == (
        "pyro1", "Pyro I", "DocBanzai99", False,
    )  # fmt: skip
    assert planet.lat == pytest.approx(90.0)
    assert target_label(planet) == "Shale · 1 rock · Pyro I"


def test_a_target_is_navigated_to_like_a_cluster() -> None:
    (target,) = scan_targets([_row("p1", "k", 1, "pyro1", (R_PYRO1, 0.0, 0.0))])
    tracker = NavTracker(target.summary)
    live = _position((SHIP, 0, 9.7, 0.4), ("pyro1", R_PYRO1, 3000.0, 4000.0))
    fix = tracker.update(live, 10.0, 10.2)
    assert fix.frame is not None and fix.frame.zone == "pyro1"
    assert fix.distance == pytest.approx(5000.0)
    # From open space (another server's solar system), nothing in common with a planet line
    away = _position((SHIP, 0, 9.7, 0.4), ("SolarSystem_1", 5e9, 0, 0), ("Root", 5e9, 0, 0))
    assert NavTracker(target.summary).update(away, 11.0, 11.1).frame is None


def test_place_names_a_zone_without_a_body_or_a_session_place() -> None:
    rows = [
        ScanPosition("a", "k", FIELD, 1.0, 2.0, 3.0, "Gold", zone_index=1),
        ScanPosition("b", "k2", SYSTEM, 1e9, 2e9, 3.0, "Gold", zone_index=1),
    ]
    places = {t.key: t.place for t in scan_targets(rows)}
    assert places == {"k": FIELD, "k2": "open space"}


def test_filter_matches_every_word() -> None:
    rows = [
        _row("p1", "k2", 1, "pyro1", (0.0, 0.0, R_PYRO1), deposit="Shale", who="DocBanzai99"),
        _row("a1", "k1", 1, FIELD, (1.0, 0.0, 0.0), own=True),
    ]
    targets = {t.key: t for t in scan_targets(rows)}
    assert matches(targets["k2"], "shale pyro")
    assert matches(targets["k2"], "doc")
    assert not matches(targets["k2"], "shale gold")
    assert matches(targets["k1"], "this pc regionb")
    assert matches(targets["k1"], "")
