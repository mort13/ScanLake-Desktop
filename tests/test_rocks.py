"""A cluster's rocks: read from scans, compared between players, summed, sent to the room."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from scanlake_core.domain import crew, rocks
from scanlake_core.domain.capture import Capture, FieldValue, Row
from scanlake_core.domain.navigation import ClusterSummary, summarize_clusters
from scanlake_core.domain.planet_map import Courses
from scanlake_core.domain.rocks import (
    Rock,
    RockMaterial,
    material_totals,
    rock_of,
    rocks_from_wire,
    rocks_to_wire,
    same_rock,
)

GOLD = RockMaterial("Gold", 40.0, 500.0)
INERT = RockMaterial("Inert Materials", 60.0, 0.0)
ROCK = Rock(11826.0, 25.5, 12.0, 0.42, (GOLD, INERT), "2026-11-10T10:00:00.000Z")


def _row(name: str, amount: str, quality: str) -> Row:
    return {
        "type": FieldValue(name),
        "amount": FieldValue(amount),
        "quality": FieldValue(quality),
    }


def _capture(at: str = "2026-11-10T10:00:00.000Z", mass: str = "11826") -> Capture:
    scan = {"deposit": "Gold", "mass": mass, "volume": "25.5", "resistance": "12",
            "instability": "0.42"}  # fmt: skip
    return Capture(
        at, "s", "a", at,
        scan={k: FieldValue(v) for k, v in scan.items()},
        rows=[_row("Gold", "40.00", "500"), _row("Inert Materials", "60.00", "0"),
              _row("", "", "")],
    )  # fmt: skip


def test_a_scan_becomes_a_rock_of_its_cluster() -> None:
    assert rock_of(_capture()) == ROCK
    assert rock_of(_capture(mass="")).mass is None
    later = _capture("2026-11-10T11:00:00.000Z", "900")
    (summary,) = summarize_clusters([later, _capture()], ["a"])
    assert [r.mass for r in summary.details] == [11826.0, 900.0]  # oldest first


def test_same_rock_for_two_players() -> None:
    assert same_rock(ROCK, replace(ROCK, scanned_at="later", materials=(INERT, GOLD)))
    assert same_rock(ROCK, replace(ROCK, resistance=30.0, instability=9.0))  # another laser
    assert not same_rock(ROCK, replace(ROCK, mass=11827.0))
    assert not same_rock(ROCK, replace(ROCK, volume=25.51))
    assert not same_rock(ROCK, replace(ROCK, materials=(INERT, replace(GOLD, quality=501.0))))
    blank = replace(ROCK, mass=None)
    assert not same_rock(blank, blank)  # too little to tell


def test_material_totals() -> None:
    small = Rock(100.0, 10.0, materials=(RockMaterial("Gold", 50.0, 200.0),))
    unrated = Rock(100.0, 1.0, materials=(RockMaterial("Tin", 100.0),))
    gold, tin, inert = material_totals([ROCK, small, unrated])
    assert (inert.name, inert.rocks) == ("Inert Materials", 1)
    assert inert.scu == pytest.approx(15.3)
    assert (gold.name, gold.rocks, tin.name, tin.quality) == ("Gold", 2, "Tin", None)
    assert gold.scu == pytest.approx(15.2)
    assert gold.quality == pytest.approx((10.2 * 500 + 5 * 200) / 15.2)


def test_rocks_over_the_wire() -> None:
    wire = rocks_to_wire([ROCK, replace(ROCK, volume=None)])
    # JavaScript writes 11826.0 as 11826: the copy that comes back still compares equal
    assert json.loads(json.dumps(wire).replace("11826.0", "11826")) == wire
    assert rocks_from_wire(wire) == (ROCK, replace(ROCK, volume=None))
    assert len(rocks_to_wire([ROCK] * 99)) == rocks.ROCKS_MAX
    assert rocks_from_wire(None) == ()  # an older app or room
    junk = [5, {"mass": True, "materials": [["Gold"], [1, 2, 3], ["Tin", "x", 1]], "at": 7}]
    assert rocks_from_wire(junk) == (Rock(None, None),)

    summary = ClusterSummary("r", 4, "Gold", 1, 25.5, "", owner="Bob", details=(ROCK,))
    back = crew.summary_from_wire(json.loads(json.dumps(crew.cluster_to_wire(summary))), "Bob")
    assert back == summary
    assert crew.scanned_already(replace(ROCK, scanned_at="now"), [back]) is back
    assert crew.scanned_already(replace(ROCK, mass=1.0), [back]) is None


def test_clusters_go_in_messages_the_room_takes() -> None:
    full = ClusterSummary("r", 4, "Gold", 60, 1.0, "", details=(ROCK,) * 60)
    wires = [crew.cluster_to_wire(full)] * 12 + [crew.cluster_to_wire(replace(full, details=()))]
    batches = list(crew.cluster_batches(wires))
    assert sum(batches, []) == wires and 1 < len(batches) < 12
    assert all(len(json.dumps(b)) < 65_000 for b in batches)
    small = crew.cluster_to_wire(replace(full, details=()))
    assert [len(b) for b in crew.cluster_batches([small] * 90)] == [40, 40, 10]
    assert list(crew.cluster_batches([])) == []


def test_courses_follow_the_way_flown() -> None:
    courses = Courses()
    assert courses.update("a", "pyro3", (10.0, 179.99)) is None  # just appeared
    assert courses.update("a", "pyro3", (10.0, 179.991)) is None  # hardly moved
    assert courses.update("a", "pyro3", (10.0, -179.99)) == pytest.approx(90)  # east, over 180°
    assert courses.update("a", "pyro3", (9.9, -179.99)) == pytest.approx(180)
    assert courses.update("a", "pyro3", (9.9, -179.99)) == pytest.approx(180)  # stopped: kept
    assert courses.update("a", "pyro4", (0.0, 0.0)) is None  # another body
    courses.update("b", "pyro4", (0.0, 0.0))
    courses.keep(["b"])
    assert courses.update("a", "pyro4", (5.0, 0.0)) is None  # forgotten
    assert courses.update("b", "pyro4", (0.0, -1.0)) == pytest.approx(270)
