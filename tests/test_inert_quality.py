"""Inert material (always the last row) gets quality 0 instead of reading its faint digits."""

from __future__ import annotations

import pytest

from scanlake_core.geometry import Rect
from scanlake_core.profile.model import DIGIT_CRNN, HudProfile
from scanlake_core.recognition import FrameRecognizer, RoiReading
from tests.test_deposit_materials import _reading, _WordsOnly


def _digits(roi: str, text: str | None, confidence: float) -> RoiReading:
    return RoiReading(roi, DIGIT_CRNN, Rect(0, 0, 1, 1), text, confidence, raw_text=text or "")


def _read(profile: HudProfile, readings: dict[str, RoiReading]) -> dict[str, RoiReading]:
    recognizer = FrameRecognizer(profile, {}, _WordsOnly())  # type: ignore[arg-type]
    recognizer._apply_inert(readings)
    return readings


@pytest.mark.parametrize(
    "quality",
    [
        _digits("qual2", "", 1.0),  # too faint: the contrast guard blanked it
        _digits("qual2", None, 0.0),  # read as something that is not a quality
        _digits("qual2", "4", 0.55),  # misread
    ],
)
def test_last_row_inert_gets_quality_zero(
    profiles: dict[str, HudProfile], quality: RoiReading
) -> None:
    readings = _read(
        profiles["mole"],
        {
            "material1": _reading("material1", "Quartz", 0.97),
            "qual1": _digits("qual1", "512", 0.99),
            "material2": _reading("material2", "Inert Materials", 0.93),
            "qual2": quality,
            "material3": _reading("material3", "", 1.0),
            "qual3": _digits("qual3", "", 1.0),
        },
    )
    assert readings["qual2"].text == "0"
    assert readings["qual2"].confidence == pytest.approx(0.93)  # as sure as the material read
    assert readings["qual2"].raw_text == quality.raw_text  # what the digits said stays visible
    assert readings["qual1"].text == "512"
    assert readings["qual3"].text == ""


def test_inert_above_another_material_is_read_as_usual(profiles: dict[str, HudProfile]) -> None:
    """Inert is always last, so an inert read above another material is a misread: no 0."""
    readings = _read(
        profiles["mole"],
        {
            "material1": _reading("material1", "Inert Materials", 0.6),
            "qual1": _digits("qual1", "512", 0.99),
            "material2": _reading("material2", "Quartz", 0.9),
            "qual2": _digits("qual2", "487", 0.98),
        },
    )
    assert (readings["qual1"].text, readings["qual2"].text) == ("512", "487")


def test_no_inert_leaves_quality_alone(profiles: dict[str, HudProfile]) -> None:
    readings = _read(
        profiles["mole"],
        {
            "material1": _reading("material1", "Iron", 0.97),
            "qual1": _digits("qual1", "", 1.0),
            "material2": _reading("material2", None, 0.0),  # type: ignore[arg-type]
            "qual2": _digits("qual2", "7", 0.4),
        },
    )
    assert (readings["qual1"].text, readings["qual2"].text) == ("", "7")


def test_every_ship_profile_pairs_rows_with_quality(profiles: dict[str, HudProfile]) -> None:
    """Each ship's last material row has a quality ROI to set."""
    for key, profile in profiles.items():
        recognizer = FrameRecognizer(profile, {}, _WordsOnly())  # type: ignore[arg-type]
        rows = set(recognizer._rows.values())
        assert rows and rows <= set(recognizer._quality), key
