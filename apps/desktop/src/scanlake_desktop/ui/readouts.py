"""Distances, speeds and times as the Overview, the maps and the compass show them."""

from __future__ import annotations

STALE_S = 3.0  # a position older than this no longer counts as live
TURN_ON = "turn on the game's debug info (r_DisplayInfo)"


def format_distance(metres: float) -> str:
    if metres < 1000:
        return f"{metres:.0f} m"
    km = metres / 1000
    if km < 10:
        return f"{km:.2f} km"
    if km < 1000:
        return f"{km:.1f} km"
    return f"{km:,.0f} km"


def format_speed(closing: float | None) -> str:
    if closing is None:
        return "—"
    if abs(closing) < 0.5:
        return "holding"
    arrow = "▼" if closing > 0 else "▲"
    word = "closing" if closing > 0 else "opening"
    return f"{arrow} {abs(closing):,.0f} m/s {word}"


def format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    s = round(seconds)
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60:02d} min"
    return f"{s // 60}:{s % 60:02d}"
