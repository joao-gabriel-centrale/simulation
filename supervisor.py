"""Superviseur de la recherche autonome de disques."""

from __future__ import annotations

import argparse
import logging
import math
import threading
import time
from typing import Any

import requests

from motor_controller import IdealMotorController
from robot_controller import RobotController
from trajectory_generator import is_disk_reachable, position_changed, select_nearest_disk

logger = logging.getLogger("delta-supervisor")
MASS_TOLERANCE_G = 5.0
MISMATCH_RED_DURATION_S = 2.0
H_WORK_MM = 100.0
H_TEST_MM = 50.0
H_CATCH_MM = 7.5
VISION_STALE_S = 0.5
HAND_REPLAN_TOLERANCE_MM = 5.0
HAND_RELEASE_TOLERANCE_MM = 15.0
HAND_TRACK_DURATION_S = 0.5
HAND_FILTER_TIME_CONSTANT_S = 0.1


class Supervisor:
    """FSM de haut niveau, exécutable dans Flask ou comme processus autonome."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.motors = IdealMotorController()
        self.robot = RobotController(self.base_url, self.motors)
        self.tested_ids: set[str] = set()
        self.current_id: str | None = None
        self.original_position: dict[str, float] | None = None
        self.move_target: dict[str, float] | None = None
        self.move_kind: str | None = None
        self.tracked_hand_target: dict[str, float] | None = None
        self.hand_observation_at: float | None = None
        self.state = "IDLE"
        self.state_entered = time.monotonic()
        self.emergency_handled = False
        self.red_light_until: float | None = None

    def _get_state(self) -> dict[str, Any]:
        response = requests.get(f"{self.base_url}/api/simulation/state", timeout=2)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        response = requests.post(
            f"{self.base_url}{path}", json=payload or {}, timeout=2
        )
        response.raise_for_status()
        return response.json()

    def _enter(self, state: str, light: str | None = None) -> None:
        self.state = state
        self.state_entered = time.monotonic()
        self._post(
            "/api/simulation/command",
            {"command": "state", "value": state},
        )
        if light is not None:
            self._post(
                "/api/simulation/command",
                {"command": "lighting", "color": light},
            )
        logger.info("État du superviseur : %s", state)

    def _start_move(
        self,
        state: dict[str, Any],
        target: dict[str, float],
        kind: str,
        duration_s: float = 5.0,
        clearance_height_mm: float = 100.0,
    ) -> None:
        self.motors.update_geometry(state["geometry"])
        self.robot.start_move(
            state["robot_pose"],
            target,
            duration_s=duration_s,
            clearance_height_mm=clearance_height_mm,
        )
        self.move_target = target
        self.move_kind = kind

    def _track_hand_target(
        self,
        hand: dict[str, Any],
        observation_at: float,
    ) -> dict[str, float]:
        target = {
            "x": float(hand["x"]),
            "y": float(hand["y"]),
            "z": float(hand["z"]) + 7.5,
        }
        if self.tracked_hand_target is None or self.hand_observation_at is None:
            self.tracked_hand_target = target
        elif observation_at > self.hand_observation_at:
            elapsed = observation_at - self.hand_observation_at
            smoothing = 1.0 - math.exp(-elapsed / HAND_FILTER_TIME_CONSTANT_S)
            self.tracked_hand_target = {
                axis: self.tracked_hand_target[axis]
                + smoothing * (target[axis] - self.tracked_hand_target[axis])
                for axis in ("x", "y", "z")
            }
        self.hand_observation_at = max(
            observation_at,
            self.hand_observation_at or observation_at,
        )
        return dict(self.tracked_hand_target)

    def _reset_hand_tracking(self) -> None:
        self.tracked_hand_target = None
        self.hand_observation_at = None

    @staticmethod
    def _position_distance(first: dict[str, float], second: dict[str, float]) -> float:
        return math.sqrt(
            sum((first[axis] - second[axis]) ** 2 for axis in ("x", "y", "z"))
        )

    def _move_finished(self) -> bool:
        if self.robot.error:
            raise RuntimeError(f"Échec du déplacement : {self.robot.error}")
        return not self.robot.moving

    def _available_disks(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        visible = {
            disk["id"]: {
                **disk,
                "position": {"x": disk["x"], "y": disk["y"], "z": 0.0},
                "reachable": is_disk_reachable(disk["x"], disk["y"]),
            }
            for disk in state["vision"]["disks"]
            if disk.get("confidence", 0) >= 0.35
        }
        floor_ids = {
            disk["id"]
            for disk in state["disks"]
            if disk.get("support") == "floor"
        }
        return [
            disk
            for disk_id, disk in visible.items()
            if disk_id in floor_ids
        ]

    def _active_disk(self, state: dict[str, Any]) -> dict[str, Any] | None:
        if self.current_id is None:
            return None
        return next(
            (
                disk
                for disk in self._available_disks(state)
                if disk["id"] == self.current_id
            ),
            None,
        )

    def tick(self) -> None:
        state = self._get_state()
        flags = state["flags"]
        self.motors.update_geometry(state["geometry"])

        if flags.get("emergency_stop"):
            self._handle_emergency(state)
            return
        if flags.get("reset_requested"):
            if self.state != "ESTOP_RETURN":
                self.robot.cancel()
                self._enter("ESTOP_RETURN")
                self._start_move(
                    state,
                    {"x": 0.0, "y": 0.0, "z": H_WORK_MM},
                    "estop_home",
                )
            elif self._move_finished():
                self._finish_reset()
            return
        if flags.get("state") == "FAULT":
            self.robot.cancel()
            if self.state != "FAULT":
                self._enter("FAULT", "off")
            return

        # Après deux secondes, le rouge du refus redevient jaune tant que le disque est tenu.
        if self.red_light_until is not None and time.monotonic() >= self.red_light_until:
            self.red_light_until = None
            if flags.get("lighting") == "red":
                self._post(
                    "/api/simulation/command",
                    {
                        "command": "lighting",
                        "color": "yellow" if flags.get("grasped") else "off",
                    },
                )

        if not state["target_confirmed"]:
            if self.state != "IDLE":
                self._enter("IDLE", "off")
            return

        if state["target_mass_g"] is None:
            raise RuntimeError("La cible doit être confirmée avec une masse")

        if self.state in {"IDLE", "SEEKING", "WAIT_DISK"}:
            self._seek_disk(state)
        elif self.state == "MOVE_ABOVE":
            self._move_above(state)
        elif self.state == "DESCEND":
            self._descend(state)
        elif self.state == "GRASP":
            self._grasp(state)
        elif self.state == "LIFT_TEST":
            self._lift_test()
        elif self.state == "MEASURE":
            self._measure(state)
        elif self.state == "RETURN_DISK":
            self._return_disk()
        elif self.state == "WAIT_HAND":
            self._wait_hand(state)
        elif self.state == "TRANSFER_HAND":
            self._transfer_hand(state)
        elif self.state == "RELEASE_HAND":
            self._release_hand()
        elif self.state == "ESTOP_RETURN":
            if self._move_finished():
                self._post("/api/simulation/reset")
                self.emergency_handled = False
                self.tested_ids.clear()
                self.current_id = None
                self._enter("IDLE", "off")

    def _seek_disk(self, state: dict[str, Any]) -> None:
        if self.current_id is not None:
            return
        disks = self._available_disks(state)
        choice = select_nearest_disk(
            disks,
            self.tested_ids,
            state["robot_pose"],
        )
        if choice is None:
            has_unseen = any(
                disk["id"] not in self.tested_ids for disk in state["disks"]
            )
            # Un disque invisible mais non testé empêche de signaler la fin de la série.
            all_disks_tested = bool(state["disks"]) and all(
                disk["id"] in self.tested_ids for disk in state["disks"]
            )
            light = "red_blink" if all_disks_tested else "off"
            if self.state != "WAIT_DISK" or state["flags"].get("lighting") != light:
                self._enter("WAIT_DISK", light)
            # Après le dernier essai, revenir au point home sans interrompre le clignotement.
            if all_disks_tested and not self.robot.moving:
                home = {"x": 0.0, "y": 0.0, "z": H_WORK_MM}
                if any(
                    abs(state["robot_pose"][axis] - home[axis]) > 1.0
                    for axis in ("x", "y", "z")
                ):
                    self._start_move(state, home, "search_complete_home")
            if has_unseen:
                logger.info("Disques présents mais non détectés dans la caméra")
            return
        self.current_id = choice["id"]
        self.original_position = {
            "x": choice["position"]["x"],
            "y": choice["position"]["y"],
            "z": 0.0,
        }
        self.move_target = None
        self._enter("MOVE_ABOVE", "off")
        self._start_move(
            state,
            {
                "x": choice["position"]["x"],
                "y": choice["position"]["y"],
                "z": H_WORK_MM,
            },
            "above_disk",
        )

    def _move_above(self, state: dict[str, Any]) -> None:
        disk = self._active_disk(state)
        if disk is None:
            self.robot.cancel()
            self.current_id = None
            self._enter("SEEKING", "off")
            return
        latest = {"x": disk["position"]["x"], "y": disk["position"]["y"], "z": H_WORK_MM}
        if self.move_target and position_changed(self.move_target, latest):
            self.robot.cancel()
            self.move_target = None
            self._start_move(self._get_state(), latest, "above_disk")
            return
        if self._move_finished():
            self._enter("DESCEND", "off")
            self._start_move(
                state,
                {
                    "x": disk["position"]["x"],
                    "y": disk["position"]["y"],
                    "z": H_CATCH_MM,
                },
                "catch",
            )

    def _descend(self, state: dict[str, Any]) -> None:
        disk = self._active_disk(state)
        if disk is None:
            self.robot.cancel()
            self.current_id = None
            self.original_position = None
            self._enter("SEEKING", "off")
            return
        latest = {
            "x": disk["position"]["x"],
            "y": disk["position"]["y"],
            "z": H_CATCH_MM,
        }
        if self.original_position and position_changed(self.original_position, latest):
            self.robot.cancel()
            self.original_position = {
                "x": latest["x"],
                "y": latest["y"],
                "z": 0.0,
            }
            self._enter("MOVE_ABOVE", "off")
            self._start_move(
                self._get_state(),
                {"x": latest["x"], "y": latest["y"], "z": H_WORK_MM},
                "above_disk",
            )
            return
        if self._move_finished():
            self._enter("GRASP", "off")

    def _grasp(self, state: dict[str, Any]) -> None:
        disk = self._active_disk(state)
        if disk is None:
            self.current_id = None
            self.original_position = None
            self._enter("SEEKING", "off")
            return
        latest_xy = {
            "x": disk["position"]["x"],
            "y": disk["position"]["y"],
            "z": 0.0,
        }
        if self.original_position and position_changed(self.original_position, latest_xy):
            self.robot.cancel()
            self.original_position = latest_xy
            self._enter("MOVE_ABOVE", "off")
            self._start_move(
                self._get_state(),
                {"x": latest_xy["x"], "y": latest_xy["y"], "z": H_WORK_MM},
                "above_disk",
            )
            return
        if not state["flags"]["grasped"]:
            self._post(
                "/api/simulation/command",
                {"command": "grasp", "disk_id": self.current_id},
            )
        updated = self._get_state()
        if updated["flags"]["grasped"] and updated["flags"]["held_disk_id"] == self.current_id:
            self._enter("LIFT_TEST", "yellow")
            self._start_move(
                updated,
                {
                    "x": updated["robot_pose"]["x"],
                    "y": updated["robot_pose"]["y"],
                    "z": H_TEST_MM,
                },
                "measurement_height",
            )

    def _lift_test(self) -> None:
        if self._move_finished():
            self._enter("MEASURE", "yellow")

    def _measure(self, state: dict[str, Any]) -> None:
        response = requests.get(
            f"{self.base_url}/api/simulation/mass",
            params={"disk_id": self.current_id},
            timeout=2,
        )
        if response.status_code == 425:
            return
        response.raise_for_status()
        measured = response.json()["mass_g"]
        target = state["target_mass_g"]
        logger.info("Masse mesurée : %.2f g", measured)
        if abs(measured - target) <= MASS_TOLERANCE_G:
            self.red_light_until = None
            self._enter("WAIT_HAND", "green")
            self._start_move(
                state,
                {
                    "x": state["robot_pose"]["x"],
                    "y": state["robot_pose"]["y"],
                    "z": H_WORK_MM,
                },
                "lift_for_hand",
            )
        else:
            self.red_light_until = time.monotonic() + MISMATCH_RED_DURATION_S
            self._enter("RETURN_DISK", "red")
            self._start_move(
                state,
                {
                    "x": self.original_position["x"],
                    "y": self.original_position["y"],
                    "z": H_CATCH_MM,
                },
                "return_disk",
            )

    def _return_disk(self) -> None:
        if self._move_finished():
            self._post(
                "/api/simulation/command",
                {"command": "release", "support": "floor"},
            )
            if self.current_id:
                self.tested_ids.add(self.current_id)
            self.current_id = None
            self.original_position = None
            self._enter("SEEKING", "off")

    def _wait_hand(self, state: dict[str, Any]) -> None:
        if self.robot.moving:
            self._move_finished()
            return
        hand = state["vision"].get("hand")
        updated_at = state["vision"].get("updated_at", 0)
        if not hand or time.monotonic() - updated_at > VISION_STALE_S or not hand.get("reachable"):
            return
        raw_target = {
            "x": float(hand["x"]),
            "y": float(hand["y"]),
            "z": float(hand["z"]) + 7.5,
        }
        if raw_target["z"] > H_WORK_MM:
            self._reset_hand_tracking()
            return
        target = self._track_hand_target(hand, float(updated_at))
        if target["z"] > H_WORK_MM:
            self._reset_hand_tracking()
            return
        try:
            self.motors.command(target)
        except ValueError:
            self._reset_hand_tracking()
            return
        self._enter("TRANSFER_HAND", "green")
        self._start_move(
            state,
            target,
            "hand_transfer",
            duration_s=HAND_TRACK_DURATION_S,
            clearance_height_mm=0.0,
        )

    def _transfer_hand(self, state: dict[str, Any]) -> None:
        hand = state["vision"].get("hand")
        updated_at = state["vision"].get("updated_at", 0)
        if not hand or time.monotonic() - updated_at > VISION_STALE_S or not hand.get("reachable"):
            self.robot.cancel()
            self._reset_hand_tracking()
            self._enter("WAIT_HAND", "green")
            return
        raw_target = {
            "x": float(hand["x"]),
            "y": float(hand["y"]),
            "z": float(hand["z"]) + 7.5,
        }
        if raw_target["z"] > H_WORK_MM:
            self.robot.cancel()
            self._reset_hand_tracking()
            self._enter("WAIT_HAND", "green")
            return
        target = self._track_hand_target(hand, float(updated_at))
        if target["z"] > H_WORK_MM:
            self.robot.cancel()
            self._reset_hand_tracking()
            self._enter("WAIT_HAND", "green")
            return
        try:
            self.motors.command(target)
        except ValueError:
            self.robot.cancel()
            self._reset_hand_tracking()
            self._enter("WAIT_HAND", "green")
            return
        if self.robot.moving:
            if (
                self.move_target
                and self._position_distance(target, self.move_target)
                > HAND_REPLAN_TOLERANCE_MM
            ):
                self.robot.cancel()
                self._start_move(
                    self._get_state(),
                    target,
                    "hand_transfer",
                    duration_s=HAND_TRACK_DURATION_S,
                    clearance_height_mm=0.0,
                )
            else:
                self._move_finished()
            return
        self._move_finished()
        if (
            self._position_distance(state["robot_pose"], raw_target)
            <= HAND_RELEASE_TOLERANCE_MM
        ):
            self._enter("RELEASE_HAND", "green")
        else:
            self._start_move(
                state,
                target,
                "hand_transfer",
                duration_s=HAND_TRACK_DURATION_S,
                clearance_height_mm=0.0,
            )

    def _release_hand(self) -> None:
        self._post(
            "/api/simulation/command",
            {"command": "release", "support": "hand"},
        )
        self._post(
            "/api/simulation/command",
            {"command": "lighting", "color": "off"},
        )
        if self.current_id:
            self.tested_ids.add(self.current_id)
        self.current_id = None
        self.original_position = None
        self._reset_hand_tracking()
        self._enter("COMPLETE", "off")

    def _handle_emergency(self, state: dict[str, Any]) -> None:
        if not self.emergency_handled:
            self.red_light_until = None
            self.robot.cancel()
            if state["flags"]["grasped"]:
                self._post(
                    "/api/simulation/command",
                    {"command": "release", "support": "floor"},
                )
            self._enter("ESTOP_RETURN", "off")
            fresh_state = self._get_state()
            self._start_move(
                fresh_state,
                {"x": 0.0, "y": 0.0, "z": H_WORK_MM},
                "estop_home",
            )
            self.emergency_handled = True
        elif not self.robot.moving:
            if state["flags"].get("reset_requested"):
                self._finish_reset()
            elif self.robot.error:
                logger.error("Retour home après arrêt impossible : %s", self.robot.error)
            elif state["flags"].get("state") != "ESTOP":
                self._post(
                    "/api/simulation/command",
                    {"command": "state", "value": "ESTOP"},
                )

    def _finish_reset(self) -> None:
        self._post("/api/simulation/reset")
        self.emergency_handled = False
        self.red_light_until = None
        self.tested_ids.clear()
        self.current_id = None
        self.original_position = None
        self._reset_hand_tracking()
        self._enter("IDLE", "off")

    def run(self, stop_event: threading.Event | None = None) -> None:
        stop_event = stop_event or threading.Event()
        while not stop_event.is_set():
            started = time.monotonic()
            try:
                self.tick()
            except (requests.RequestException, RuntimeError, ValueError, KeyError, TimeoutError):
                logger.exception("Erreur du superviseur")
                try:
                    self.robot.cancel()
                except TimeoutError:
                    logger.exception("Le contrôleur de mouvement ne s'est pas arrêté")
                try:
                    self._enter("FAULT", "off")
                except requests.RequestException:
                    logger.exception("Impossible de signaler l'état FAULT")
            stop_event.wait(max(0.0, 0.05 - (time.monotonic() - started)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Superviseur du robot Delta simulé")
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Supervisor(args.url).run()


if __name__ == "__main__":
    main()
