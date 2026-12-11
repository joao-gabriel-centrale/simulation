import math
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import app as flask_app
import cv2
import numpy as np
from kinematics import inverse_kinematics
from motor_controller import IdealMotorController
from robot_controller import RobotController, _sample_orthogonal_path
from supervisor import Supervisor
from simulation_state import SimulationState
from trajectory_generator import select_nearest_disk
from vision_node import (
    LatestFrameReader,
    LatestObservationPublisher,
    TrajectoryHistory,
    _detect_mediapipe_hand,
    _detect_synthetic_hand,
    _draw_trajectory,
    _format_hand_status,
)


class SimulationStateTests(unittest.TestCase):
    def setUp(self):
        self.state = SimulationState()

    def disk(self, disk_id="disk-1", x=0.0, y=0.0, mass_g=125.0):
        return {
            "id": disk_id,
            "position": {"x": x, "y": y, "z": 0.0},
            "mass_g": mass_g,
            "support": "floor",
        }

    def test_public_state_hides_mass_until_the_sensor_measurement(self):
        self.state.replace_disks([self.disk()])
        public_disk = self.state.public_state()["disks"][0]
        self.assertNotIn("mass_g", public_disk)

        with self.assertRaises(ValueError):
            self.state.mass_sensor("disk-1")

        self.state.robot_pose = {"x": 0.0, "y": 0.0, "z": 7.5}
        self.state.grasp("disk-1")
        self.state.grasp_started_at = time.monotonic() - 2.1
        self.assertEqual(self.state.mass_sensor("disk-1"), {"ready": True, "mass_g": 125.0})

    def test_disk_may_be_outside_robot_reach_but_must_stay_inside_floor_square(self):
        outside_reach = self.disk(x=300.0, y=300.0)
        self.state.replace_disks([outside_reach])
        self.assertEqual(self.state.public_state()["disks"][0]["position"]["x"], 300.0)

        with self.assertRaisesRegex(ValueError, "carré du plancher"):
            self.state.replace_disks([self.disk(x=480.0)])

        with self.assertRaisesRegex(ValueError, "z=0"):
            self.state.replace_disks([
                {
                    **self.disk(),
                    "position": {"x": 0.0, "y": 0.0, "z": 1.0},
                }
            ])

    def test_shrinking_floor_clamps_floor_supported_disks_to_the_square(self):
        self.state.replace_disks([self.disk(x=450.0, y=-450.0)])
        self.state.set_geometry({"A": 0.5})
        position = self.state.public_state()["disks"][0]["position"]
        self.assertLessEqual(abs(position["x"]), math.sqrt(0.5) * 500 - 22.5)
        self.assertLessEqual(abs(position["y"]), math.sqrt(0.5) * 500 - 22.5)

    def test_geometry_enforces_realistic_arm_and_platform_ratios(self):
        with self.assertRaisesRegex(ValueError, "between 1.8L and 2.2L"):
            self.state.set_geometry({"l": 450})
        with self.assertRaisesRegex(ValueError, "between 0.2R and 0.5R"):
            self.state.set_geometry({"r": 80})

        self.state.set_geometry({"R": 150, "r": 50, "L": 200, "l": 400, "H": 400})
        self.assertEqual(self.state.public_state()["geometry"], {
            "R": 150.0,
            "r": 50.0,
            "L": 200.0,
            "l": 400.0,
            "H": 400.0,
        })

    def test_removing_held_disk_sets_fault_and_event(self):
        self.state.replace_disks([self.disk()])
        self.state.robot_pose = {"x": 0.0, "y": 0.0, "z": 7.5}
        self.state.grasp("disk-1")
        self.state.replace_disks([])

        state = self.state.public_state()
        self.assertEqual(state["flags"]["state"], "FAULT")
        self.assertFalse(state["flags"]["grasped"])
        self.assertEqual(state["events"][-1], {"type": "held_disk_removed", "disk_id": "disk-1"})


class SimulationApiTests(unittest.TestCase):
    def setUp(self):
        flask_app.simulation = SimulationState()
        self.client = flask_app.app.test_client()

    def test_target_requires_positive_finite_mass(self):
        response = self.client.post("/api/simulation/target", json={"mass_g": 0})
        self.assertEqual(response.status_code, 400)
        self.assertIn("strictement positive", response.json["error"])

    @patch("app._ensure_supervisor_running")
    def test_confirming_target_starts_supervisor(self, start_supervisor):
        response = self.client.post("/api/simulation/target", json={"mass_g": 125})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["confirmed"])
        start_supervisor.assert_called_once_with()

    def test_supervisor_thread_is_started_only_once(self):
        previous_thread = flask_app._supervisor_thread
        try:
            with patch("app.Supervisor") as supervisor_class, patch("app.threading.Thread") as thread_class:
                thread = thread_class.return_value
                thread.is_alive.return_value = False
                flask_app._supervisor_thread = None

                flask_app._ensure_supervisor_running()

                thread_class.assert_called_once_with(
                    target=supervisor_class.return_value.run,
                    name="delta-supervisor",
                    daemon=True,
                )
                thread.start.assert_called_once_with()
                thread.is_alive.return_value = True
                flask_app._ensure_supervisor_running()
                thread_class.assert_called_once()
        finally:
            flask_app._supervisor_thread = previous_thread

    def test_inverse_kinematics_api_rejects_unrealistic_dimensions(self):
        response = self.client.post(
            "/api/ik",
            json={"X": 0, "Y": 0, "Z": -300, "R": 150, "r": 80, "L": 200, "l": 400, "H": 400},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("0.2R and 0.5R", response.json["reason"])

    def test_vision_observations_reject_non_finite_coordinates(self):
        response = self.client.post(
            "/api/vision/observations",
            json={
                "disks": [
                    {"id": "disk-1", "x": math.inf, "y": 0, "confidence": 0.9}
                ],
                "hand": None,
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_state_endpoint_does_not_expose_disk_mass(self):
        flask_app.simulation.replace_disks([
            {
                "id": "disk-1",
                "position": {"x": 0, "y": 0, "z": 0},
                "mass_g": 125,
            }
        ])
        response = self.client.get("/api/simulation/state")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("mass_g", response.json["disks"][0])

    def test_virtual_hand_heartbeat_preserves_vision_pose(self):
        flask_app.simulation.vision.update(
            hand={"x": 35.0, "y": -20.0, "z": 40.0, "reachable": True},
            hand_source="vision",
        )
        response = self.client.post(
            "/api/simulation/hand",
            json={"available": True, "heartbeat": True},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(flask_app.simulation.vision["hand"]["x"], 35.0)
        self.assertEqual(flask_app.simulation.vision["hand_source"], "vision")

    def test_trajectory_progress_can_update_without_replacing_the_plan(self):
        points = [
            {"x": 0.0, "y": 0.0, "z": 100.0},
            {"x": 10.0, "y": 0.0, "z": 100.0},
            {"x": 20.0, "y": 0.0, "z": 100.0},
        ]
        planned = self.client.post(
            "/api/simulation/command",
            json={"command": "trajectory", "points": points, "completed": 0},
        )
        progressed = self.client.post(
            "/api/simulation/command",
            json={"command": "trajectory", "completed": 1},
        )

        self.assertEqual(planned.status_code, 200)
        self.assertEqual(progressed.status_code, 200)
        self.assertEqual(progressed.json["state"]["trajectory"], {
            "points": points,
            "completed": 1,
        })

    def test_emergency_stop_keeps_scene_background_off(self):
        response = self.client.post(
            "/api/simulation/command",
            json={"command": "emergency"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["state"]["flags"]["emergency_stop"])
        self.assertEqual(response.json["state"]["flags"]["lighting"], "off")


class KinematicsCoverageTests(unittest.TestCase):
    def test_realistic_geometry_reaches_work_circle_at_pick_and_hover_heights(self):
        for index in range(24):
            angle = 2 * math.pi * index / 24
            x = 227.5 * math.cos(angle)
            y = 227.5 * math.sin(angle)
            for world_z in (7.5, 50.0, 100.0):
                result = inverse_kinematics(
                    x,
                    y,
                    world_z - 400,
                    150,
                    50,
                    200,
                    400,
                    base_height=400,
                )
                self.assertTrue(result["valid"], result.get("reason"))


class TrajectorySelectionTests(unittest.TestCase):
    def test_selects_nearest_untested_visible_disk(self):
        disks = [
            {"id": "far", "position": {"x": 100, "y": 0, "z": 0}},
            {"id": "near", "position": {"x": 10, "y": 0, "z": 0}},
        ]
        result = select_nearest_disk(disks, {"near"}, {"x": 0, "y": 0})
        self.assertEqual(result["id"], "far")

    def test_out_of_reach_disk_is_not_selected_by_the_supervisor(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        state = {
            "disks": [{"id": "outside", "support": "floor"}],
            "vision": {
                "disks": [
                    {"id": "outside", "x": 300.0, "y": 300.0, "confidence": 0.99}
                ]
            },
        }

        available = supervisor._available_disks(state)

        self.assertEqual(len(available), 1)
        self.assertFalse(available[0]["reachable"])
        self.assertIsNone(select_nearest_disk(available, set(), {"x": 0.0, "y": 0.0}))

    def test_robot_controller_publishes_full_plan_before_progress_updates(self):
        start = {"x": 0.0, "y": 0.0, "z": 100.0}
        target = {"x": 10.0, "y": 0.0, "z": 100.0}
        controller = RobotController(
            "http://127.0.0.1:5000",
            IdealMotorController(),
        )
        commands = []

        def capture_command(command, **payload):
            commands.append((command, payload))
            return {}

        with patch.object(controller, "_post_command", side_effect=capture_command):
            controller._follow(start, target, duration_s=0.01)

        trajectory_calls = [payload for command, payload in commands if command == "trajectory"]
        self.assertEqual(len(trajectory_calls[0]["points"]), 2)
        self.assertEqual(trajectory_calls[0]["completed"], 0)
        self.assertNotIn("points", trajectory_calls[1])
        self.assertEqual(trajectory_calls[-1]["completed"], 1)

    def test_robot_path_never_changes_height_and_xy_in_the_same_segment(self):
        samples = _sample_orthogonal_path(
            {"x": 0.0, "y": 0.0, "z": 7.5},
            {"x": 100.0, "y": 80.0, "z": 7.5},
            duration_s=1.0,
            sample_period_s=1 / 30,
            clearance_height_mm=100.0,
        )
        positions = [position for _, position in samples]

        for start, end in zip(positions, positions[1:]):
            xy_changed = start["x"] != end["x"] or start["y"] != end["y"]
            z_changed = start["z"] != end["z"]
            self.assertFalse(xy_changed and z_changed)

        first_horizontal_move = next(
            index
            for index, (start, end) in enumerate(zip(positions, positions[1:]))
            if start["x"] != end["x"] or start["y"] != end["y"]
        )
        self.assertEqual(positions[first_horizontal_move]["z"], 100.0)
        self.assertEqual(positions[-1], {"x": 100.0, "y": 80.0, "z": 7.5})

    def test_default_motor_trajectory_duration_is_slowed(self):
        controller = RobotController(
            "http://127.0.0.1:5000",
            IdealMotorController(),
        )
        with patch.object(controller, "_follow") as follow:
            controller.start_move(
                {"x": 0.0, "y": 0.0, "z": 100.0},
                {"x": 10.0, "y": 0.0, "z": 100.0},
            )
            controller._thread.join(timeout=1)

        self.assertEqual(follow.call_args.args[2], 5.0)


class SupervisorLightingTests(unittest.TestCase):
    def test_red_blink_is_reserved_for_when_every_disk_was_tested(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        supervisor.state = "WAIT_DISK"
        state = {
            "disks": [{"id": "disk-1"}, {"id": "disk-2"}],
            "vision": {"disks": []},
            "robot_pose": {"x": 0.0, "y": 0.0, "z": 100.0},
            "flags": {"lighting": "red_blink"},
        }

        supervisor.tested_ids = {"disk-1"}
        with patch.object(supervisor, "_enter") as enter:
            supervisor._seek_disk(state)
        enter.assert_called_once_with("WAIT_DISK", "off")

        supervisor.tested_ids = {"disk-1", "disk-2"}
        state["flags"]["lighting"] = "off"
        with patch.object(supervisor, "_enter") as enter:
            supervisor._seek_disk(state)
        enter.assert_called_once_with("WAIT_DISK", "red_blink")

    def test_correct_mass_sets_green_light(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        supervisor.current_id = "disk-1"
        response = SimpleNamespace(
            status_code=200,
            json=lambda: {"mass_g": 100.0},
            raise_for_status=lambda: None,
        )
        state = {
            "target_mass_g": 100.0,
            "robot_pose": {"x": 0.0, "y": 0.0, "z": 50.0},
        }

        with patch("supervisor.requests.get", return_value=response), patch.object(
            supervisor, "_enter"
        ) as enter, patch.object(supervisor, "_start_move"):
            supervisor._measure(state)

        enter.assert_called_once_with("WAIT_HAND", "green")

    def test_hand_target_tracking_smooths_new_observations(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        first = supervisor._track_hand_target(
            {"x": 0.0, "y": 0.0, "z": 40.0},
            observation_at=1.0,
        )
        moved = supervisor._track_hand_target(
            {"x": 100.0, "y": 0.0, "z": 40.0},
            observation_at=1.1,
        )

        self.assertEqual(first["x"], 0.0)
        self.assertGreater(moved["x"], 0.0)
        self.assertLess(moved["x"], 100.0)
        self.assertEqual(moved["z"], 47.5)

    def test_transfer_replans_toward_the_latest_hand_pose(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        supervisor.state = "TRANSFER_HAND"
        supervisor.tracked_hand_target = {"x": 0.0, "y": 0.0, "z": 47.5}
        supervisor.hand_observation_at = 1.0
        supervisor.move_target = dict(supervisor.tracked_hand_target)
        state = {
            "geometry": {"R": 150.0, "r": 50.0, "L": 200.0, "l": 400.0, "H": 400.0},
            "robot_pose": {"x": 0.0, "y": 0.0, "z": 47.5},
            "vision": {
                "hand": {"x": 20.0, "y": 0.0, "z": 40.0, "reachable": True},
                "updated_at": 1.1,
            },
        }

        with patch("supervisor.time.monotonic", return_value=1.2), patch.object(
            supervisor, "_start_move"
        ) as start_move:
            supervisor._transfer_hand(state)

        self.assertEqual(start_move.call_args.args[0], state)
        self.assertEqual(start_move.call_args.args[2], "hand_transfer")
        self.assertEqual(start_move.call_args.kwargs["duration_s"], 0.5)
        self.assertEqual(start_move.call_args.kwargs["clearance_height_mm"], 0.0)

    def test_wrong_mass_sets_red_for_two_seconds_then_yellow_while_held(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        supervisor.current_id = "disk-1"
        supervisor.original_position = {"x": 0.0, "y": 0.0, "z": 0.0}
        response = SimpleNamespace(
            status_code=200,
            json=lambda: {"mass_g": 80.0},
            raise_for_status=lambda: None,
        )
        state = {
            "target_mass_g": 100.0,
            "robot_pose": {"x": 0.0, "y": 0.0, "z": 50.0},
        }

        with patch("supervisor.time.monotonic", return_value=10.0), patch(
            "supervisor.requests.get", return_value=response
        ), patch.object(supervisor, "_enter") as enter, patch.object(
            supervisor, "_start_move"
        ):
            supervisor._measure(state)

        enter.assert_called_once_with("RETURN_DISK", "red")
        self.assertEqual(supervisor.red_light_until, 12.0)

        tick_state = {
            "geometry": {"R": 150.0, "r": 50.0, "L": 200.0, "l": 400.0, "H": 400.0},
            "flags": {
                "emergency_stop": False,
                "reset_requested": False,
                "state": "RETURN_DISK",
                "lighting": "red",
                "grasped": True,
            },
            "target_confirmed": True,
            "target_mass_g": 100.0,
        }
        supervisor.state = "RETURN_DISK"
        with patch("supervisor.time.monotonic", return_value=12.0), patch.object(
            supervisor, "_get_state", return_value=tick_state
        ), patch.object(supervisor, "_post") as post, patch.object(
            supervisor, "_return_disk"
        ):
            supervisor.tick()

        self.assertIsNone(supervisor.red_light_until)
        post.assert_called_once_with(
            "/api/simulation/command",
            {"command": "lighting", "color": "yellow"},
        )

    def test_return_home_after_all_disks_are_tested(self):
        supervisor = Supervisor("http://127.0.0.1:5000")
        supervisor.state = "SEEKING"
        supervisor.tested_ids = {"disk-1"}
        state = {
            "disks": [{"id": "disk-1"}],
            "vision": {"disks": []},
            "robot_pose": {"x": 25.0, "y": -10.0, "z": 7.5},
            "flags": {"lighting": "off"},
        }

        with patch.object(supervisor, "_enter") as enter, patch.object(
            supervisor, "_start_move"
        ) as start_move:
            supervisor._seek_disk(state)

        enter.assert_called_once_with("WAIT_DISK", "red_blink")
        start_move.assert_called_once_with(
            state,
            {"x": 0.0, "y": 0.0, "z": 100.0},
            "search_complete_home",
        )


class VisionTests(unittest.TestCase):
    def test_frame_reader_keeps_the_latest_frame_instead_of_building_a_backlog(self):
        class FakeCapture:
            def __init__(self):
                self.sequence = 0
                self.released = False

            def read(self):
                time.sleep(0.001)
                if self.released:
                    return False, None
                self.sequence += 1
                return True, np.array([[self.sequence]], dtype=np.int32)

            def release(self):
                self.released = True

        reader = LatestFrameReader(FakeCapture())
        try:
            first = reader.read_latest(0, timeout=1.0)
            self.assertIsNotNone(first)
            time.sleep(0.02)
            latest = reader.read_latest(first[0], timeout=1.0)
        finally:
            reader.close()

        self.assertIsNotNone(latest)
        self.assertGreater(latest[0], first[0] + 1)
        self.assertEqual(int(latest[1][0, 0]), latest[0])

    def test_observation_publisher_coalesces_pending_observations(self):
        sent = []
        first_started = threading.Event()
        release_first = threading.Event()

        class FakeResponse:
            def raise_for_status(self):
                pass

        def fake_post(url, json, timeout):
            sent.append(json)
            if len(sent) == 1:
                first_started.set()
                release_first.wait(timeout=1.0)
            return FakeResponse()

        fake_session = SimpleNamespace(post=fake_post, close=lambda: None)
        with patch("vision_node.requests.Session", return_value=fake_session):
            publisher = LatestObservationPublisher("http://localhost")
            try:
                publisher.publish({"sequence": 1})
                self.assertTrue(first_started.wait(timeout=1.0))
                publisher.publish({"sequence": 2})
                publisher.publish({"sequence": 3})
            finally:
                release_first.set()
                publisher.close()

        self.assertEqual(sent, [{"sequence": 1}, {"sequence": 3}])

    def test_video_trajectory_separates_completed_and_future_segments(self):
        frame = np.zeros((720, 960, 3), dtype=np.uint8)
        history = TrajectoryHistory()
        state = {
            "geometry": {"H": 400.0},
            "trajectory": {
                "points": [
                    {"x": 0.0, "y": 0.0, "z": 100.0},
                    {"x": 10.0, "y": 0.0, "z": 100.0},
                    {"x": 20.0, "y": 0.0, "z": 100.0},
                    {"x": 30.0, "y": 0.0, "z": 100.0},
                ],
                "completed": 1,
            },
        }

        with patch("vision_node.cv2.line") as draw_line:
            _draw_trajectory(frame, state, history)

        self.assertEqual(
            [call.args[3] for call in draw_line.call_args_list],
            [(150, 150, 150), (0, 255, 255), (0, 255, 255)],
        )

        state["trajectory"] = {
            "points": [
                {"x": 40.0, "y": 0.0, "z": 100.0},
                {"x": 50.0, "y": 0.0, "z": 100.0},
            ],
            "completed": 0,
        }
        with patch("vision_node.cv2.line") as draw_line:
            _draw_trajectory(frame, state, history)
        self.assertEqual(
            [call.args[3] for call in draw_line.call_args_list],
            [(150, 150, 150), (0, 255, 255)],
        )

        state["trajectory"]["completed"] = 1
        with patch("vision_node.cv2.line") as draw_line:
            _draw_trajectory(frame, state)
        self.assertEqual(
            [call.args[3] for call in draw_line.call_args_list],
            [(150, 150, 150)],
        )

    def test_mediapipe_hand_score_is_available_for_the_overlay(self):
        x_values = [0.486, 0.493, 0.500, 0.507, 0.514]
        landmarks = [
            SimpleNamespace(x=x_values[index % len(x_values)], y=0.5)
            for index in range(21)
        ]
        result = SimpleNamespace(
            hand_landmarks=[landmarks],
            handedness=[[SimpleNamespace(score=0.93)]],
        )

        class FakeLandmarker:
            def detect_for_video(self, image, timestamp_ms):
                self.image = image
                self.timestamp_ms = timestamp_ms
                return result

        class FakeImage:
            def __init__(self, image_format, data):
                self.image_format = image_format
                self.data = data

        fake_mediapipe = SimpleNamespace(
            ImageFormat=SimpleNamespace(SRGB="srgb"),
            Image=FakeImage,
        )
        landmarker = FakeLandmarker()
        hand = _detect_mediapipe_hand(
            np.zeros((720, 960, 3), dtype=np.uint8),
            fake_mediapipe,
            landmarker,
            500.0,
            43.5,
            1000,
        )

        self.assertIsNotNone(hand)
        self.assertEqual(hand["confidence"], 0.93)
        self.assertEqual(hand["confidence_source"], "AI")
        self.assertEqual(landmarker.timestamp_ms, 1000)

    def test_hand_status_displays_ai_confidence_as_percentage(self):
        self.assertEqual(
            _format_hand_status({"z": 35.0, "confidence": 0.93, "confidence_source": "AI"}),
            "HAND z=35 mm | AI confidence: 93%",
        )

    def test_virtual_hand_detection_recovers_world_position(self):
        frame = np.full((720, 960, 3), (130, 123, 119), dtype=np.uint8)
        focal = 288.0
        depth = 500.0 - 35.0

        def project(x, y):
            return (
                round(480 + x * focal / depth),
                round(360 - y * focal / depth),
            )

        palm = project(100, 100)
        cv2.ellipse(
            frame,
            palm,
            (10, 13),
            0,
            0,
            360,
            (141, 181, 231),
            -1,
        )
        for index, offset in enumerate((-13, -6.5, 0, 6.5, 13)):
            start = project(100 + offset, 104)
            end = project(
                100 + offset * 1.35,
                100 + (25 if index in (0, 4) else 31),
            )
            cv2.line(frame, start, end, (141, 181, 231), 4, cv2.LINE_AA)

        hand = _detect_synthetic_hand(frame, 500.0)
        self.assertIsNotNone(hand)
        self.assertAlmostEqual(hand["x"], 100.0, delta=5.0)
        self.assertAlmostEqual(hand["y"], 100.0, delta=5.0)
        self.assertAlmostEqual(hand["z"], 35.0, delta=10.0)


if __name__ == "__main__":
    unittest.main()
