"""Inverse kinematics and geometry for a three-axis Delta robot."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


MOTOR_ANGLES_DEG = (0.0, 120.0, 240.0)
THETA_MIN_DEG = -35.0
THETA_MAX_DEG = 85.0


def validate_robot_geometry(R: float, r: float, L: float, l: float, H: float) -> None:
    """Valide les dimensions usuelles et les rapports d'un robot Delta."""
    ranges = {
        "R": (100.0, 200.0),
        "r": (30.0, 80.0),
        "L": (150.0, 300.0),
        "l": (300.0, 600.0),
        "H": (300.0, 600.0),
    }
    values = {"R": R, "r": r, "L": L, "l": l, "H": H}
    for name, value in values.items():
        if not ranges[name][0] <= value <= ranges[name][1]:
            minimum, maximum = ranges[name]
            raise ValueError(f"{name} must be between {minimum:.0f} and {maximum:.0f} mm")

    if not 0.2 * R <= r <= 0.5 * R:
        raise ValueError("The platform radius r must be between 0.2R and 0.5R")
    if not 1.8 * L <= l <= 2.2 * L:
        raise ValueError("The forearm length l must be between 1.8L and 2.2L")
    if not L <= H <= 2.0 * l:
        raise ValueError("The base height H must be between L and 2l")


def _point(values: np.ndarray) -> list[float]:
    return [float(value) for value in values]


def inverse_kinematics(
    x: float,
    y: float,
    z: float,
    R: float,
    r: float,
    L: float,
    l: float,
    base_height: float = 500.0,
) -> dict[str, Any]:
    """Solve the elbow-out inverse kinematics and return the robot geometry.

    Coordinates and lengths are in millimeters. The base is in the Z=0 plane
    and the operational workspace is below it.
    """
    values = {
        "X": x,
        "Y": y,
        "Z": z,
        "R": R,
        "r": r,
        "L": L,
        "l": l,
        "H": base_height,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    validate_robot_geometry(R, r, L, l, base_height)

    phis = np.deg2rad(MOTOR_ANGLES_DEG)
    angles: list[float | None] = []
    elbows: list[np.ndarray | None] = []
    motors: list[np.ndarray | None] = []
    platform_points: list[np.ndarray | None] = []
    unreachable_arms: list[int] = []
    limited_arms: list[int] = []

    for arm_index, phi in enumerate(phis):
        cos_phi = math.cos(float(phi))
        sin_phi = math.sin(float(phi))
        x_local = x * cos_phi + y * sin_phi
        y_local = -x * sin_phi + y * cos_phi
        a = x_local + r - R
        e_coef = 2.0 * L * z
        f_coef = -2.0 * L * a
        g_coef = a * a + y_local * y_local + z * z + L * L - l * l
        discriminant = e_coef * e_coef + f_coef * f_coef - g_coef * g_coef

        if discriminant < 0:
            unreachable_arms.append(arm_index)
            angles.append(None)
            motors.append(None)
            elbows.append(None)
            platform_points.append(None)
            continue

        denominator = g_coef - f_coef
        numerator = -e_coef - math.sqrt(discriminant)
        if denominator == 0.0:
            theta_deg = 180.0
        else:
            theta_deg = math.degrees(2.0 * math.atan(numerator / denominator))
        angles.append(theta_deg)

        if not THETA_MIN_DEG <= theta_deg <= THETA_MAX_DEG:
            limited_arms.append(arm_index)

        theta = math.radians(theta_deg)
        motor = np.array([R * cos_phi, R * sin_phi, base_height], dtype=float)
        elbow = np.array(
            [
                (R + L * math.cos(theta)) * cos_phi,
                (R + L * math.cos(theta)) * sin_phi,
                base_height - L * math.sin(theta),
            ],
            dtype=float,
        )
        platform = np.array(
            [x + r * cos_phi, y + r * sin_phi, base_height + z],
            dtype=float,
        )
        motors.append(motor)
        elbows.append(elbow)
        platform_points.append(platform)

    circle_angles = np.linspace(0.0, 2.0 * math.pi, 121)
    base_ring = [
        [float(R * math.cos(t)), float(R * math.sin(t)), float(base_height)]
        for t in circle_angles
    ]
    platform_ring = [
        [
            float(x + r * math.cos(t)),
            float(y + r * math.sin(t)),
            float(base_height + z),
        ]
        for t in circle_angles
    ]

    end_effector_touches_ground = base_height + z <= 0.0
    ground_contact_arms = [
        arm_index
        for arm_index in range(3)
        if elbows[arm_index] is not None
        and platform_points[arm_index] is not None
        and min(elbows[arm_index][2], platform_points[arm_index][2]) <= 0.0
    ]
    if end_effector_touches_ground or ground_contact_arms:
        contact_parts = []
        if end_effector_touches_ground:
            contact_parts.append("end-effector")
        if ground_contact_arms:
            arm_numbers = ", ".join(str(index + 1) for index in ground_contact_arms)
            label = "arm" if len(ground_contact_arms) == 1 else "arms"
            contact_parts.append(f"{label} {arm_numbers}")
        result = {
            "valid": False,
            "collision": True,
            "reason": f"Ground plane contact at Z=0 ({' and '.join(contact_parts)})",
            "arm_indices": ground_contact_arms,
            "theta_deg": angles,
        }
        if not unreachable_arms:
            result["geometry"] = {
                "base_ring": base_ring,
                "platform_ring": platform_ring,
                "motor_points": [_point(point) for point in motors],
                "elbow_points": [_point(point) for point in elbows],
                "platform_points": [_point(point) for point in platform_points],
                "target": _point(
                    np.array([x, y, base_height + z], dtype=float)
                ),
            }
        return result

    blocked_arms = sorted(set(unreachable_arms + limited_arms))
    if unreachable_arms or limited_arms:
        reasons = []
        if unreachable_arms:
            arm_numbers = ", ".join(str(index + 1) for index in unreachable_arms)
            label = "arm" if len(unreachable_arms) == 1 else "arms"
            reasons.append(f"Out of geometric reach ({label} {arm_numbers})")
        if limited_arms:
            limits = ", ".join(
                f"arm {index + 1}: {angles[index]:.2f}°" for index in limited_arms
            )
            reasons.append(
                f"Motor angular limit reached ({limits}; allowed "
                f"{THETA_MIN_DEG:.0f}° to {THETA_MAX_DEG:.0f}°)"
            )
        return {
            "valid": False,
            "reason": "; ".join(reasons),
            "arm_index": blocked_arms[0],
            "arm_indices": blocked_arms,
            "theta_deg": angles,
        }

    return {
        "valid": True,
        "theta_deg": angles,
        "geometry": {
            "base_ring": base_ring,
            "platform_ring": platform_ring,
            "motor_points": [_point(point) for point in motors if point is not None],
            "elbow_points": [_point(point) for point in elbows if point is not None],
            "platform_points": [
                _point(point) for point in platform_points if point is not None
            ],
            "target": _point(
                np.array([x, y, base_height + z])
            ),
        },
    }
