"""Contrôleur d'actionneurs idéaux et vérification des références IK."""

from __future__ import annotations

from typing import Any

from kinematics import inverse_kinematics


class IdealMotorController:
    """Convertit une pose globale en angles moteurs, sans modèle dynamique PID."""

    def __init__(self) -> None:
        self.geometry = {"R": 150.0, "r": 50.0, "L": 200.0, "l": 400.0, "H": 400.0}

    def update_geometry(self, geometry: dict[str, float]) -> None:
        self.geometry.update(geometry)

    def inverse_kinematics(self, position: dict[str, float]) -> dict[str, Any]:
        height = self.geometry["H"]
        return inverse_kinematics(
            position["x"],
            position["y"],
            position["z"] - height,
            self.geometry["R"],
            self.geometry["r"],
            self.geometry["L"],
            self.geometry["l"],
            base_height=height,
        )

    def command(self, position: dict[str, float]) -> dict[str, Any]:
        result = self.inverse_kinematics(position)
        if not result["valid"]:
            raise ValueError(result["reason"])
        return {"position": dict(position), "theta_deg": result["theta_deg"]}
