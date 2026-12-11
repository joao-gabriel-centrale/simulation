"""Exécution non bloquante des trajectoires et commandes de prise."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import requests

from motor_controller import IdealMotorController
from trajectory_generator import interpolate_quintic


def _orthogonal_waypoints(
    start: dict[str, float],
    target: dict[str, float],
    clearance_height_mm: float,
) -> list[dict[str, float]]:
    waypoints: list[dict[str, float]] = []
    current = dict(start)
    xy_changed = any(abs(start[axis] - target[axis]) > 1e-6 for axis in ("x", "y"))

    if xy_changed:
        travel_z = max(clearance_height_mm, start["z"], target["z"])
        vertical = {"x": start["x"], "y": start["y"], "z": travel_z}
        if abs(current["z"] - travel_z) > 1e-6:
            waypoints.append(vertical)
            current = vertical
        horizontal = {"x": target["x"], "y": target["y"], "z": travel_z}
        if any(abs(current[axis] - horizontal[axis]) > 1e-6 for axis in ("x", "y")):
            waypoints.append(horizontal)
            current = horizontal

    if any(abs(current[axis] - target[axis]) > 1e-6 for axis in ("x", "y", "z")):
        waypoints.append(dict(target))
    if not waypoints:
        waypoints.append(dict(target))
    return waypoints


def _sample_orthogonal_path(
    start: dict[str, float],
    target: dict[str, float],
    duration_s: float,
    sample_period_s: float,
    clearance_height_mm: float,
) -> list[tuple[float, dict[str, float]]]:
    waypoints = _orthogonal_waypoints(start, target, clearance_height_mm)
    segments = list(zip([start, *waypoints[:-1]], waypoints))
    lengths = [
        math.sqrt(sum((end[axis] - begin[axis]) ** 2 for axis in ("x", "y", "z")))
        for begin, end in segments
    ]
    total_length = sum(lengths)
    if total_length <= 1e-6:
        return list(interpolate_quintic(start, target, duration_s, sample_period_s))

    # Chaque interpolation s'arrête au point de passage pour ne jamais combiner Z et XY.
    samples: list[tuple[float, dict[str, float]]] = []
    elapsed_offset = 0.0
    for index, ((begin, end), length) in enumerate(zip(segments, lengths)):
        segment_duration = duration_s * length / total_length
        segment_samples = list(
            interpolate_quintic(begin, end, segment_duration, sample_period_s)
        )
        if index:
            segment_samples = segment_samples[1:]
        samples.extend(
            (elapsed_offset + elapsed, position)
            for elapsed, position in segment_samples
        )
        elapsed_offset += segment_duration
    return samples


class RobotController:
    """Suit une trajectoire en arrière-plan pour garder l'arrêt d'urgence réactif."""

    def __init__(self, base_url: str, motors: IdealMotorController) -> None:
        self.base_url = base_url.rstrip("/")
        self.motors = motors
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    @property
    def moving(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _post_command(self, command: str, **payload: Any) -> dict[str, Any]:
        response = requests.post(
            f"{self.base_url}/api/simulation/command",
            json={"command": command, **payload},
            timeout=2,
        )
        response.raise_for_status()
        return response.json()

    def start_move(
        self,
        start: dict[str, float],
        target: dict[str, float],
        duration_s: float = 5.0,
        clearance_height_mm: float = 100.0,
    ) -> None:
        if self.moving:
            return
        self.error = None
        self._cancel.clear()
        self._thread = threading.Thread(
            target=self._follow,
            args=(dict(start), dict(target), duration_s, clearance_height_mm),
            name="robot-trajectory",
            daemon=True,
        )
        self._thread.start()

    def _follow(
        self,
        start: dict[str, float],
        target: dict[str, float],
        duration_s: float,
        clearance_height_mm: float = 100.0,
    ) -> None:
        started = time.monotonic()
        try:
            sample_period_s = 1.0 / 30.0
            samples = _sample_orthogonal_path(
                start,
                target,
                duration_s,
                sample_period_s,
                clearance_height_mm,
            )
            points = [position for _, position in samples]
            for _, position in samples:
                self.motors.command(position)
            # La vision reçoit le plan complet avant de suivre sa progression.
            self._post_command("trajectory", points=points, completed=0)
            completed = 0
            for index, (elapsed, position) in enumerate(samples):
                if self._cancel.is_set():
                    break
                self.motors.command(position)
                self._post_command("move", position=position)
                completed = index
                self._post_command("trajectory", completed=completed)
                remaining = started + elapsed + sample_period_s - time.monotonic()
                if remaining > 0 and self._cancel.wait(remaining):
                    break
            if self._cancel.is_set():
                points = points[: completed + 1]
                self._post_command(
                    "trajectory",
                    points=points,
                    completed=min(completed, len(points) - 1),
                )
        except (requests.RequestException, ValueError, KeyError) as error:
            self.error = str(error)

    def cancel(self, timeout_s: float = 3.0) -> None:
        self._cancel.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("Le contrôleur de mouvement ne s'est pas arrêté")
            self._thread = None

    def command(self, command: str, **payload: Any) -> dict[str, Any]:
        return self._post_command(command, **payload)
