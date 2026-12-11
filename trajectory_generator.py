"""Génération de trajectoires cartésiennes à interpolation quintique."""

from __future__ import annotations

import math
from typing import Any, Iterator

DISK_RADIUS_MM = 22.5
ROBOT_WORK_RADIUS_MM = 250.0
MAX_DISK_CENTER_REACH_MM = ROBOT_WORK_RADIUS_MM - DISK_RADIUS_MM


def is_disk_reachable(x: float, y: float) -> bool:
    # Un disque doit rester entièrement dans le cercle de travail pour être saisissable.
    return math.hypot(x, y) <= MAX_DISK_CENTER_REACH_MM + 1e-6


def interpolate_quintic(
    start: dict[str, float],
    end: dict[str, float],
    duration_s: float,
    sample_period_s: float = 0.05,
) -> Iterator[tuple[float, dict[str, float]]]:
    """Échantillonne une trajectoire à vitesse et accélération nulles aux bords."""
    if duration_s <= 0 or sample_period_s <= 0:
        raise ValueError("La durée et la période d'échantillonnage doivent être positives")

    sample_count = max(1, math.ceil(duration_s / sample_period_s))
    for sample in range(sample_count + 1):
        fraction = sample / sample_count
        blend = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
        position = {
            axis: start[axis] + (end[axis] - start[axis]) * blend
            for axis in ("x", "y", "z")
        }
        yield fraction * duration_s, position


def select_nearest_disk(
    disks: list[dict[str, Any]],
    tested_ids: set[str],
    position: dict[str, float],
) -> dict[str, Any] | None:
    """Choisit le disque non testé atteignable le plus proche."""
    candidates = [
        disk
        for disk in disks
        if disk["id"] not in tested_ids and disk.get("reachable", True)
    ]
    if not candidates:
        return None

    return min(
        candidates,
        key=lambda disk: math.hypot(
            disk["position"]["x"] - position["x"],
            disk["position"]["y"] - position["y"],
        ),
    )


def position_changed(
    previous: dict[str, float],
    current: dict[str, float],
    tolerance_mm: float = 5.0,
) -> bool:
    """Indique si un déplacement impose de recalculer la trajectoire."""
    return math.hypot(current["x"] - previous["x"], current["y"] - previous["y"]) > tolerance_mm
