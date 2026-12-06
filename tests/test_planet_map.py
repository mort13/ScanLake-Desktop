"""Planet map: zone -> body, latitude/longitude, clusters; the same cases as the Dashboard's."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scanlake_core.domain.planet_map import (
    BODIES,
    ScanPosition,
    body_choices,
    body_of,
    cluster_points,
    lat_lon,
    marker_size,
    merge_scans,
    quantum_markers,
    quantum_markers_build,
)

DATA = Path(__file__).resolve().parents[1] / "packages/scanlake-core/src/scanlake_core/domain"
DASHBOARD_COPY = (
    Path(__file__).resolve().parents[2] / "ScanLake Dashboard" / "src/lib/planetPois.json"
)


@pytest.mark.parametrize(
    ("zone", "body"),
    [
        ("pyro1", "pyro1"),
        ("pyro5e", "pyro5e"),
        (" pyro3 ", "pyro3"),
        ("OOC_Stanton_4a_Calliope", "stanton4a"),
        ("OOC_Stabton_4a_Calliope", "stanton4a"),
        ("OOC_Stapton_4a_Calliope", "stanton4a"),
        ("OOC_Stanton_4a?Calliope", "stanton4a"),
        ("00C_Stanton_2a_Cellin", "stanton2a"),
        ("OOC_Stanton_1_Hurston", "stanton1"),
        ("OOC_Stanton_2b", "stanton2b"),
        ("OOC_Nyx_1", "nyx1"),
        ("nyx1", "nyx1"),
    ],
)
def test_body_of(zone: str, body: str) -> None:
    assert body_of(zone) == body


@pytest.mark.parametrize(
    "zone",
    [
        "ab_mine_pyro_regionc_med_015",
        "SolarSystem_906804011331",
        "Root",
        "MISC_Prospector_915731471510",
        "social_001_keeper_segment_rckcrk_102",
        "pyro7",
        "",
        None,
    ],
)
def test_not_a_body(zone: str | None) -> None:
    assert body_of(zone) is None


def _lat_lon(x: float, y: float, z: float) -> tuple[float, float, float]:
    found = lat_lon(x, y, z)
    assert found is not None
    return found


def test_lat_lon_axes_as_verseguide() -> None:
    # Checked against VerseGuide's converter on Bloom (km in, degrees out)
    assert _lat_lon(413.9, 0, 0)[:2] == pytest.approx((0, 0))
    assert _lat_lon(0, 413.9, 0)[:2] == pytest.approx((0, 90))
    assert _lat_lon(0, 0, 413.9)[0] == pytest.approx(90)
    assert lat_lon(-207, -300, 180) == pytest.approx((26.282, -124.606, 406.5083), abs=1e-3)
    assert lat_lon(0, 0, 0) is None


R = 411_900.0


def _at(
    key: str, zone: str, x: float, y: float, z: float, deposit: str = "Granite", **kw: object
) -> ScanPosition:
    capture = str(kw.pop("capture", f"{key}-{x}-{y}-{z}-{deposit}"))
    return ScanPosition(capture, key, zone, x, y, z, deposit, "Pyro I", "", **kw)  # type: ignore[arg-type]


def test_cluster_points_mean_position_and_most_common_deposit() -> None:
    by_body = cluster_points(
        [
            _at("c1", "pyro1", R, 0, 0, "Granite"),
            _at("c1", "pyro1", R, 100, 0, "Shale"),
            _at("c1", "pyro1", R, 200, 0, "Shale"),
            _at("c2", "pyro1", 0, R, 0),
            _at("c3", "ab_mine_pyro_regionc_med_015", 1, 2, 3),
        ]
    )
    assert list(by_body) == ["pyro1"]
    c1, c2 = by_body["pyro1"]
    assert (c1.cluster_key, c1.rocks, c1.deposit) == ("c1", 3, "Shale")
    assert c1.lon == pytest.approx(math.degrees(100 / R))
    assert c2.lon == pytest.approx(90)


def test_misread_spellings_of_one_zone_stay_one_cluster() -> None:
    by_body = cluster_points(
        [
            _at("c1", "OOC_Stanton_4a_Calliope", 240_000, 0, 0),
            _at("c1", "OOC_Stabton_4a_Calliope", 240_000, 0, 0),
        ]
    )
    assert [p.rocks for p in by_body["stanton4a"]] == [2]


def test_radius_outliers_are_dropped_and_bad_numbers_ignored() -> None:
    by_body = cluster_points(
        [
            _at("c1", "pyro1", R, 0, 0),
            _at("c2", "pyro1", 0, R, 0),
            _at("c3", "pyro1", 0, 0, R),
            _at("bad", "pyro1", 10 * R, 0, 0),
            _at("nan", "pyro1", math.nan, 0, 0),
            _at("zero", "pyro1", 0, 0, 0),
        ]
    )
    assert sorted(p.cluster_key for p in by_body["pyro1"]) == ["c1", "c2", "c3"]


def test_a_cluster_is_own_when_any_of_its_scans_is() -> None:
    by_body = cluster_points(
        [
            _at("c1", "pyro1", R, 0, 0, own=True),
            _at("c1", "pyro1", R, 0, 0),
            _at("c2", "pyro1", 0, R, 0),
        ]
    )
    assert {p.cluster_key: p.own for p in by_body["pyro1"]} == {"c1": True, "c2": False}


def test_merge_scans_keeps_the_local_copy_of_a_capture() -> None:
    local = [_at("c1", "pyro1", R, 0, 0, capture="a", own=True)]
    uploaded = [
        _at("c1", "pyro1", R + 5, 0, 0, capture="a"),  # the same scan, uploaded
        _at("c1", "SolarSystem_1", 9, 9, 9, capture="a"),  # another Zone line of it
        _at("c9", "pyro1", 0, R, 0, capture="b"),
    ]
    merged = merge_scans(local, uploaded)
    assert [(r.capture_id, r.own, r.x) for r in merged] == [("a", True, R), ("b", False, 0)]


def test_body_choices() -> None:
    by_body = cluster_points(
        [_at("c1", "pyro1", R, 0, 0), _at("c2", "pyro1", 0, R, 0), _at("c3", "pyro3", R, 0, 0)]
    )
    choices = body_choices(by_body)
    assert choices[:3] == [
        ("pyro1", "Pyro I", 2),
        ("pyro3", "Bloom", 1),
        ("stanton1", "Hurston", 0),
    ]
    assert len(choices) == len(BODIES)


def test_marker_size_grows_and_is_capped() -> None:
    assert marker_size(1) < marker_size(9)
    assert marker_size(10_000) == 28


def test_quantum_markers_of_a_body_landing_zones_last() -> None:
    markers = quantum_markers("stanton1")
    assert markers[-1].name == "Lorville" and markers[-1].kind == "landing zone"
    assert all(m.type != "LandingZone" for m in markers[:-1])
    kudre = next(m for m in quantum_markers("stanton2b") if m.name == "Kudre Ore")
    assert kudre.kind == "outpost"
    assert kudre.lat == pytest.approx(-38.8, abs=0.1)
    assert kudre.lon == pytest.approx(-50.38, abs=0.1)
    assert quantum_markers("pyro5") == []  # a gas giant: nothing on its surface
    assert quantum_markers(None) == []


def test_quantum_marker_data_fits_the_map() -> None:
    assert quantum_markers_build().count(".") == 3
    assert quantum_markers_build("stanton1") == quantum_markers_build()
    for body in BODIES:
        for m in quantum_markers(body):
            assert m.name and not m.name.startswith("@"), (body, m)
            assert -90 <= m.lat <= 90 and -180 <= m.lon <= 180, (body, m)


def test_nyx_i_comes_from_the_ptu_build_until_live_has_it() -> None:
    assert quantum_markers_build("nyx1").startswith("PTU ")
    hubs = quantum_markers("nyx1")  # the location generator's hubs; its other sites are hidden
    assert len(hubs) == 25 and all(m.kind == "outpost" for m in hubs)
    assert any(m.name == "Shubin Hub EBN-082" for m in hubs)


@pytest.mark.skipif(
    not DASHBOARD_COPY.exists(), reason="ScanLake Dashboard checkout not next to this one"
)
def test_quantum_markers_match_the_dashboard() -> None:
    ours = json.loads((DATA / "data/planet_pois.json").read_text("utf-8"))
    assert ours == json.loads(DASHBOARD_COPY.read_text("utf-8"))
