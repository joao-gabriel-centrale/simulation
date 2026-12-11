"""État de l'environnement simulé et retours de capteurs."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

from kinematics import validate_robot_geometry
from trajectory_generator import DISK_RADIUS_MM


class SimulationState:
    """Stocke les objets et flags sans exposer les masses aux contrôleurs."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.geometry = {"R": 150.0, "r": 50.0, "L": 200.0, "l": 400.0, "H": 400.0}
        self.floor_area_m2 = 1.0
        self.disks: dict[str, dict[str, Any]] = {}
        self.robot_pose = {"x": 0.0, "y": 0.0, "z": 100.0}
        self.flags: dict[str, Any] = {
            "catch": False,
            "grasped": False,
            "held_disk_id": None,
            "emergency_stop": False,
            "lighting": "off",
            "state": "IDLE",
        }
        self.grasp_started_at: float | None = None
        self.falling: dict[str, tuple[float, float]] = {}
        self.target_mass_g: float | None = None
        self.target_confirmed = False
        self.hand_available = False
        self.vision: dict[str, Any] = {"disks": [], "hand": None, "updated_at": 0.0}
        self.vision["hand_source"] = None
        self.trajectory: dict[str, Any] = {"points": [], "completed": 0}
        self.events: list[dict[str, Any]] = []

    def _inside_floor_square(self, x: float, y: float, area_m2: float | None = None) -> bool:
        floor_area = self.floor_area_m2 if area_m2 is None else area_m2
        half_side_mm = math.sqrt(floor_area) * 500
        max_center = half_side_mm - DISK_RADIUS_MM
        return abs(x) <= max_center + 1e-6 and abs(y) <= max_center + 1e-6

    def _update_falling(self) -> None:
        now = time.monotonic()
        for disk_id, (initial_z, started_at) in list(self.falling.items()):
            disk = self.disks.get(disk_id)
            if disk is None:
                del self.falling[disk_id]
                continue
            elapsed = now - started_at
            disk["position"]["z"] = max(0.0, initial_z - 0.5 * 9810.0 * elapsed**2)
            if disk["position"]["z"] <= 0.0:
                disk["support"] = "floor"
                del self.falling[disk_id]

    def replace_disks(self, entries: Any) -> None:
        if not isinstance(entries, list) or len(entries) > 5:
            raise ValueError("Il faut fournir une liste de zéro à cinq disques")

        updated: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Chaque disque doit être un objet JSON")
            disk_id = str(entry.get("id", ""))
            position = entry.get("position")
            mass = entry.get("mass_g")
            if not disk_id or not isinstance(position, dict):
                raise ValueError("Chaque disque doit avoir un id et une position")
            if disk_id in updated:
                raise ValueError(f"Identifiant de disque dupliqué : {disk_id}")
            if isinstance(mass, bool) or not isinstance(mass, (int, float)):
                raise ValueError("La masse doit être numérique")
            if not math.isfinite(mass) or mass <= 0:
                raise ValueError("La masse doit être finie et strictement positive")
            coordinates = {}
            for axis in ("x", "y", "z"):
                value = position.get(axis)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"La coordonnée {axis} doit être numérique")
                if not math.isfinite(value):
                    raise ValueError(f"La coordonnée {axis} doit être finie")
                coordinates[axis] = float(value)
            # La limite de placement est le carré du plancher, pas le cercle de portée du robot.
            if not self._inside_floor_square(coordinates["x"], coordinates["y"]):
                raise ValueError("Le disque doit rester entièrement dans le carré du plancher")
            support = entry.get("support", "floor")
            if support not in {"floor", "robot", "hand"}:
                raise ValueError("Le support du disque est inconnu")
            if support == "floor" and coordinates["z"] != 0:
                raise ValueError("Un disque posé au sol doit avoir z=0")
            updated[disk_id] = {
                "id": disk_id,
                "position": coordinates,
                "mass_g": float(mass),
                "support": support,
            }

        with self.lock:
            held_id = self.flags["held_disk_id"]
            if held_id and held_id not in updated:
                self.events.append({"type": "held_disk_removed", "disk_id": held_id})
                self.flags.update(catch=False, grasped=False, held_disk_id=None)
                self.flags["state"] = "FAULT"
                self.grasp_started_at = None
            for disk_id, disk in updated.items():
                previous = self.disks.get(disk_id)
                if previous and self.flags["held_disk_id"] != disk_id:
                    disk["support"] = previous.get("support", "floor")
                    if disk["support"] != "floor":
                        disk["position"] = dict(previous["position"])
                elif disk_id == held_id:
                    disk["position"] = dict(previous["position"])
                    disk["support"] = previous.get("support", "robot")
                else:
                    disk["support"] = "floor"
                if disk_id not in self.falling:
                    self.falling.pop(disk_id, None)
            self.disks = updated

    def set_geometry(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("La géométrie doit être un objet JSON")
        candidate = dict(self.geometry)
        for name in ("R", "r", "L", "l", "H"):
            if name in payload:
                candidate[name] = payload[name]
        for name, value in candidate.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} doit être numérique")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} doit être fini et strictement positif")
        validate_robot_geometry(
            candidate["R"],
            candidate["r"],
            candidate["L"],
            candidate["l"],
            candidate["H"],
        )
        area = payload.get("A", self.floor_area_m2)
        if isinstance(area, bool) or not isinstance(area, (int, float)):
            raise ValueError("La surface du plancher doit être numérique")
        if not math.isfinite(area) or not 0.5 <= area <= 2:
            raise ValueError("La surface du plancher doit être comprise entre 0,5 et 2 m²")
        with self.lock:
            self.geometry = {key: float(value) for key, value in candidate.items()}
            self.floor_area_m2 = float(area)
            half_side_mm = math.sqrt(self.floor_area_m2) * 500
            max_center = half_side_mm - DISK_RADIUS_MM
            # Réduire le plancher recadre les disques posés pour les garder entièrement dessus.
            for disk in self.disks.values():
                if disk["support"] != "floor":
                    continue
                disk["position"]["x"] = max(
                    -max_center, min(max_center, disk["position"]["x"])
                )
                disk["position"]["y"] = max(
                    -max_center, min(max_center, disk["position"]["y"])
                )

    def set_target(self, mass_g: Any) -> None:
        if isinstance(mass_g, bool) or not isinstance(mass_g, (int, float)):
            raise ValueError("La masse cible doit être numérique")
        if not math.isfinite(mass_g) or mass_g <= 0:
            raise ValueError("La masse cible doit être finie et strictement positive")
        with self.lock:
            if self.flags["emergency_stop"]:
                raise ValueError("Réinitialisez l'arrêt d'urgence avant de démarrer")
            self.target_mass_g = float(mass_g)
            self.target_confirmed = True
            self.flags["state"] = "SEEKING"

    def set_pose(self, position: Any, angles: list[float]) -> None:
        if not isinstance(position, dict):
            raise ValueError("La position doit être un objet JSON")
        pose = {}
        for axis in ("x", "y", "z"):
            value = position.get(axis)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"La coordonnée {axis} doit être numérique")
            if not math.isfinite(value):
                raise ValueError(f"La coordonnée {axis} doit être finie")
            pose[axis] = float(value)
        with self.lock:
            if self.flags["emergency_stop"] and self.flags["state"] != "ESTOP_RETURN":
                raise ValueError("Mouvement bloqué par l'arrêt d'urgence")
            self.robot_pose = pose
            self.flags["motor_angles_deg"] = list(angles)
            held_id = self.flags["held_disk_id"]
            if held_id and held_id in self.disks:
                disk = self.disks[held_id]
                disk["position"] = {
                    "x": pose["x"],
                    "y": pose["y"],
                    "z": max(0.0, pose["z"] - 7.5),
                }
                disk["support"] = "robot"

    def grasp(self, disk_id: str) -> None:
        with self.lock:
            if self.flags["emergency_stop"]:
                raise ValueError("Prise bloquée par l'arrêt d'urgence")
            if self.flags["grasped"]:
                raise ValueError("Un disque est déjà tenu")
            disk = self.disks.get(disk_id)
            if disk is None:
                raise ValueError("Disque introuvable")
            if disk["support"] != "floor" or disk["position"]["z"] != 0:
                raise ValueError("Seul un disque posé au sol peut être saisi")
            distance = math.hypot(
                self.robot_pose["x"] - disk["position"]["x"],
                self.robot_pose["y"] - disk["position"]["y"],
            )
            if distance > 10 or abs(self.robot_pose["z"] - 7.5) > 2:
                raise ValueError("L'effecteur doit être au point de prise du disque")
            self.flags.update(catch=True, grasped=True, held_disk_id=disk_id)
            self.grasp_started_at = time.monotonic()
            disk["support"] = "robot"
            self.events.append({"type": "grasped", "disk_id": disk_id})

    def release(self, support: str = "floor") -> None:
        with self.lock:
            disk_id = self.flags["held_disk_id"]
            if not disk_id or disk_id not in self.disks:
                self.flags.update(catch=False, grasped=False, held_disk_id=None)
                self.grasp_started_at = None
                return
            if support not in {"floor", "hand"}:
                raise ValueError("Le support doit être floor ou hand")
            if support == "hand":
                hand = self.vision.get("hand")
                if not self.hand_available or not hand or not hand.get("reachable", False):
                    raise ValueError("Aucune main atteignable n'a été détectée")
                if (
                    math.hypot(float(hand["x"]), float(hand["y"])) > 227.5
                    or not 0 <= float(hand["z"]) + 7.5 <= 150.0
                ):
                    raise ValueError("La main est en dehors de la zone de transfert")
            disk = self.disks[disk_id]
            self.flags.update(catch=False, grasped=False, held_disk_id=None)
            self.grasp_started_at = None
            if support == "hand" and self.hand_available:
                hand = self.vision.get("hand")
                disk["position"] = {
                    "x": float(hand["x"]),
                    "y": float(hand["y"]),
                    "z": float(hand["z"]),
                }
                disk["support"] = "hand"
            else:
                disk["position"] = {
                    "x": self.robot_pose["x"],
                    "y": self.robot_pose["y"],
                    "z": max(0.0, self.robot_pose["z"] - 7.5),
                }
                disk["support"] = "floor"
                if disk["position"]["z"] > 0:
                    self.falling[disk_id] = (
                        disk["position"]["z"],
                        time.monotonic(),
                    )
            self.events.append({"type": "released", "disk_id": disk_id})

    def public_state(self) -> dict[str, Any]:
        with self.lock:
            self._update_falling()
            return {
                "geometry": dict(self.geometry),
                "floor_area_m2": self.floor_area_m2,
                "disks": [
                    {
                        "id": disk["id"],
                        "position": dict(disk["position"]),
                        "support": disk["support"],
                    }
                    for disk in self.disks.values()
                ],
                "robot_pose": dict(self.robot_pose),
                "flags": dict(self.flags),
                "target_mass_g": self.target_mass_g,
                "target_confirmed": self.target_confirmed,
                "hand_available": self.hand_available,
                "vision": {
                    "disks": list(self.vision["disks"]),
                    "hand": self.vision["hand"],
                    "hand_source": self.vision["hand_source"],
                    "updated_at": self.vision["updated_at"],
                },
                "trajectory": dict(self.trajectory),
                "events": list(self.events[-20:]),
            }

    def mass_sensor(self, disk_id: str) -> dict[str, Any]:
        with self.lock:
            if not self.flags["grasped"] or self.flags["held_disk_id"] != disk_id:
                raise ValueError("Le disque demandé n'est pas confirmé comme tenu")
            if self.grasp_started_at is None:
                raise ValueError("Le capteur n'a pas démarré la mesure")
            elapsed = time.monotonic() - self.grasp_started_at
            if elapsed < 2.0:
                return {"ready": False, "remaining_s": 2.0 - elapsed}
            disk = self.disks.get(disk_id)
            if disk is None:
                raise ValueError("Le disque tenu a disparu de la simulation")
            return {"ready": True, "mass_g": disk["mass_g"]}
