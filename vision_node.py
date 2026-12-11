"""Vision OpenCV des disques et de la main sur le flux MJPEG du simulateur."""

from __future__ import annotations

import argparse
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

LOGGER = logging.getLogger("delta-vision")
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def _ensure_hand_model(model_path: Path) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_suffix(".download")
    try:
        response = requests.get(HAND_MODEL_URL, timeout=60)
        response.raise_for_status()
        if len(response.content) <= 1_000_000:
            raise RuntimeError("Le fichier du modèle MediaPipe téléchargé est incomplet")
        temporary_path.write_bytes(response.content)
        temporary_path.replace(model_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return model_path


def _world_from_pixel(
    pixel_x: float,
    pixel_y: float,
    width: int,
    height: int,
    camera_z: float,
    object_z: float,
) -> tuple[float, float]:
    focal = width * 0.3
    depth = camera_z - object_z
    return (
        (pixel_x - width / 2) * depth / focal,
        -(pixel_y - height / 2) * depth / focal,
    )


def _world_to_pixel(
    world_x: float,
    world_y: float,
    width: int,
    height: int,
    camera_z: float,
    object_z: float,
) -> tuple[float, float]:
    focal = width * 0.3
    depth = camera_z - object_z
    return (
        width / 2 + world_x * focal / depth,
        height / 2 - world_y * focal / depth,
    )


def _detect_disks(
    frame: np.ndarray,
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]]]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_red = cv2.inRange(hsv, np.array([0, 100, 70]), np.array([10, 255, 255]))
    upper_red = cv2.inRange(hsv, np.array([170, 100, 70]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(lower_red, upper_red)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 35:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        x = moments["m10"] / moments["m00"]
        y = moments["m01"] / moments["m00"]
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * area / max(perimeter * perimeter, 1)
        candidates.append((x, y, max(0.0, min(1.0, circularity)), contour))

    geometry = state["geometry"]
    expected = []
    for disk in state["disks"]:
        position = disk["position"]
        px, py = _world_to_pixel(
            position["x"],
            position["y"],
            frame.shape[1],
            frame.shape[0],
            geometry["H"],
            position["z"] + 15,
        )
        expected.append((disk["id"], px, py, position))

    matches = []
    used_ids: set[str] = set()
    used_candidates: set[int] = set()
    possible = []
    for candidate_index, (x, y, confidence, _) in enumerate(candidates):
        for disk_id, expected_x, expected_y, position in expected:
            distance = math.hypot(x - expected_x, y - expected_y)
            if distance <= 42:
                possible.append((distance, candidate_index, disk_id, position, confidence))

    detections = []
    for _, candidate_index, disk_id, position, circularity in sorted(possible):
        if candidate_index in used_candidates or disk_id in used_ids:
            continue
        center_x, center_y, _, contour = candidates[candidate_index]
        world_x, world_y = _world_from_pixel(
            center_x,
            center_y,
            frame.shape[1],
            frame.shape[0],
            geometry["H"],
            position["z"] + 15,
        )
        confidence = min(0.99, 0.55 + circularity * 0.4)
        detections.append(
            {
                "id": disk_id,
                "x": world_x,
                "y": world_y,
                "confidence": confidence,
            }
        )
        matches.append((int(round(center_x)), int(round(center_y)), confidence))
        used_ids.add(disk_id)
        used_candidates.add(candidate_index)
        cv2.drawContours(frame, [contour], -1, (0, 255, 255), 2)

    return detections, matches


def _detect_synthetic_hand(
    frame: np.ndarray,
    camera_z: float,
) -> dict[str, Any] | None:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 45, 80]), np.array([25, 230, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    if cv2.contourArea(contour) < 20 or width < 4:
        return None

    # La largeur projetée de la main virtuelle inclut aussi le contour des doigts.
    focal = frame.shape[1] * 0.3
    depth = focal * 43.5 / width
    z = camera_z - depth
    center_x = x + width / 2
    center_y = y + height * 0.63
    world_x, world_y = _world_from_pixel(
        center_x,
        center_y,
        frame.shape[1],
        frame.shape[0],
        camera_z,
        z,
    )
    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 0), 2)
    return {
        "x": world_x,
        "y": world_y,
        "z": max(0.0, z),
        "reachable": 0.0 <= z <= 120.0,
        "confidence": 0.75,
        "confidence_source": "HSV",
    }


def _detect_mediapipe_hand(
    frame: np.ndarray,
    mp: Any,
    hand_landmarker: Any,
    camera_z: float,
    hand_width_mm: float,
    timestamp_ms: int,
) -> dict[str, Any] | None:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
    if not result.hand_landmarks:
        return None

    landmarks = result.hand_landmarks[0]
    palm_indices = (0, 5, 9, 13, 17)
    center_x = sum(landmarks[index].x for index in palm_indices) / len(palm_indices)
    center_y = sum(landmarks[index].y for index in palm_indices) / len(palm_indices)
    index_mcp = landmarks[5]
    little_mcp = landmarks[17]
    palm_width_px = math.hypot(
        (index_mcp.x - little_mcp.x) * frame.shape[1],
        (index_mcp.y - little_mcp.y) * frame.shape[0],
    )
    # Les articulations de la paume donnent une échelle plus stable que les doigts étendus.
    depth = frame.shape[1] * 0.3 * hand_width_mm / max(1.0, palm_width_px)
    z = camera_z - depth
    world_x, world_y = _world_from_pixel(
        center_x * frame.shape[1],
        center_y * frame.shape[0],
        frame.shape[1],
        frame.shape[0],
        camera_z,
        z,
    )
    handedness = result.handedness[0] if result.handedness else []
    score = max((float(category.score) for category in handedness), default=0.0)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Le score de confiance MediaPipe doit être compris entre 0 et 1")
    connections = (
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
        (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    )
    pixels = [
        (int(item.x * frame.shape[1]), int(item.y * frame.shape[0]))
        for item in landmarks
    ]
    for start, end in connections:
        cv2.line(frame, pixels[start], pixels[end], (0, 255, 0), 2, cv2.LINE_AA)
    for point in pixels:
        cv2.circle(frame, point, 3, (0, 0, 255), -1, cv2.LINE_AA)
    return {
        "x": world_x,
        "y": world_y,
        "z": max(0.0, z),
        "reachable": 0.0 <= z <= 120.0,
        "confidence": score,
        "confidence_source": "AI",
    }


def _format_hand_status(hand: dict[str, Any]) -> str:
    confidence = float(hand["confidence"])
    source = hand.get("confidence_source", "AI")
    return f"HAND z={float(hand['z']):.0f} mm | {source} confidence: {confidence * 100:.0f}%"


class TrajectoryHistory:
    """Conserve les segments déjà parcourus pendant la session du nœud vision."""

    def __init__(self) -> None:
        self.segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        self._signature: tuple[tuple[float, float, float], ...] = ()
        self._completed = 0

    def update(self, trajectory: dict[str, Any]) -> None:
        points = tuple(
            (float(point["x"]), float(point["y"]), float(point["z"]))
            for point in trajectory.get("points", [])
        )
        if not points:
            return

        completed = max(0, min(int(trajectory.get("completed", 0)), len(points) - 1))
        if points != self._signature or completed < self._completed:
            self._signature = points
            self._completed = 0

        # Ajouter seulement les nouveaux segments garde la trace sans la dessiner en double.
        for index in range(self._completed, completed):
            self.segments.append((points[index], points[index + 1]))
        self._completed = completed


def _draw_trajectory(
    frame: np.ndarray,
    state: dict[str, Any],
    history: TrajectoryHistory | None = None,
) -> None:
    trajectory = state.get("trajectory", {})
    if history is not None:
        history.update(trajectory)

    geometry = state["geometry"]

    def project(point: tuple[float, float, float]) -> tuple[int, int]:
        pixel = _world_to_pixel(
            point[0],
            point[1],
            frame.shape[1],
            frame.shape[0],
            geometry["H"],
            point[2],
        )
        return tuple(map(int, pixel))

    if history is not None:
        for start, end in history.segments:
            cv2.line(frame, project(start), project(end), (150, 150, 150), 2, cv2.LINE_AA)

    points = trajectory.get("points", [])
    if len(points) < 2:
        return
    path = [project((point["x"], point["y"], point["z"])) for point in points]
    completed = max(0, min(trajectory.get("completed", 0), len(path) - 1))
    if history is None:
        # Sans historique partagé, afficher au moins le passé de la trajectoire courante.
        for index in range(completed):
            cv2.line(frame, path[index], path[index + 1], (150, 150, 150), 2, cv2.LINE_AA)
    for index in range(completed, len(path) - 1):
        cv2.line(frame, path[index], path[index + 1], (0, 255, 255), 2, cv2.LINE_AA)


class FrameGrabber(threading.Thread):
    """Lit le flux MJPEG en continu et ne conserve que l'image la plus récente."""

    def __init__(self, capture: cv2.VideoCapture, stop_event: threading.Event) -> None:
        super().__init__(name="frame-grabber", daemon=True)
        self._capture = capture
        self._stop_event = stop_event
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self.stream_ended = False

    def run(self) -> None:
        while not self._stop_event.is_set():
            success, frame = self._capture.read()
            if not success:
                LOGGER.warning("Lecture du flux interrompue")
                self.stream_ended = True
                self._new_frame_event.set()
                break
            with self._lock:
                self._latest_frame = frame
            self._new_frame_event.set()

    def get_latest_frame(self, timeout: float = 0.5) -> np.ndarray | None:
        if not self._new_frame_event.wait(timeout=timeout):
            return None
        self._new_frame_event.clear()
        with self._lock:
            return self._latest_frame


class StatePoller(threading.Thread):
    """Récupère périodiquement l'état du simulateur sans bloquer la vision."""

    def __init__(
        self,
        api_url: str,
        stop_event: threading.Event,
        interval: float = 0.1,
    ) -> None:
        super().__init__(name="state-poller", daemon=True)
        self._endpoint = f"{api_url}/api/simulation/state"
        self._stop_event = stop_event
        self._interval = interval
        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._state: dict[str, Any] | None = None

    def run(self) -> None:
        with requests.Session() as session:
            while not self._stop_event.is_set():
                try:
                    response = session.get(self._endpoint, timeout=2)
                    response.raise_for_status()
                    data = response.json()
                    with self._lock:
                        self._state = data
                    self._ready_event.set()
                except requests.RequestException as exc:
                    LOGGER.warning("Erreur lors de la récupération de l'état: %s", exc)
                self._stop_event.wait(self._interval)

    def wait_for_initial_state(self, timeout: float = 5.0) -> dict[str, Any]:
        if not self._ready_event.wait(timeout=timeout):
            raise RuntimeError("Impossible de récupérer l'état initial du simulateur.")
        with self._lock:
            assert self._state is not None
            return self._state

    def get_state(self) -> dict[str, Any] | None:
        with self._lock:
            return self._state


class ObservationPublisher(threading.Thread):
    """Envoie les dernières détections à l'API sans ralentir le traitement vidéo."""

    def __init__(self, api_url: str, stop_event: threading.Event) -> None:
        super().__init__(name="observation-publisher", daemon=True)
        self._endpoint = f"{api_url}/api/vision/observations"
        self._stop_event = stop_event
        self._lock = threading.Lock()
        self._has_payload = threading.Event()
        self._pending_payload: dict[str, Any] | None = None

    def publish(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._pending_payload = payload
        self._has_payload.set()

    def run(self) -> None:
        with requests.Session() as session:
            while not self._stop_event.is_set():
                if not self._has_payload.wait(timeout=0.2):
                    continue
                self._has_payload.clear()
                with self._lock:
                    payload = self._pending_payload
                    self._pending_payload = None
                if payload is None:
                    continue
                try:
                    response = session.post(self._endpoint, json=payload, timeout=2)
                    response.raise_for_status()
                except requests.RequestException as exc:
                    LOGGER.warning("Erreur lors de l'envoi des observations: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision du robot Delta simulé.")
    parser.add_argument("--url", default="http://127.0.0.1:5000/video_feed")
    parser.add_argument("--api-url", default="http://127.0.0.1:5000")
    parser.add_argument("--no-window", action="store_true", help="Traiter les images sans ouvrir de fenêtre.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / ".cache" / "delta-simulation" / "hand_landmarker.task",
        help="Chemin du modèle MediaPipe (téléchargé automatiquement s'il manque).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    model_path = _ensure_hand_model(args.model)
    import mediapipe as mp

    capture = cv2.VideoCapture(args.url)
    if not capture.isOpened():
        raise RuntimeError(
            f"Flux inaccessible à {args.url}. Démarrez Flask et la publication vidéo dans l'interface."
        )

    api_url = args.api_url.rstrip("/")
    stop_event = threading.Event()
    grabber = FrameGrabber(capture, stop_event)
    state_poller = StatePoller(api_url, stop_event, interval=0.1)
    publisher = ObservationPublisher(api_url, stop_event)

    trajectory_history = TrajectoryHistory()
    last_timestamp_ms = 0

    try:
        hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(
            mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        grabber.start()
        state_poller.start()
        publisher.start()

        state = state_poller.wait_for_initial_state()

        try:
            while not stop_event.is_set():
                frame = grabber.get_latest_frame(timeout=0.5)
                if frame is None:
                    if grabber.stream_ended:
                        break
                    continue

                latest_state = state_poller.get_state()
                if latest_state is not None:
                    state = latest_state

                now_ms = int(time.monotonic() * 1000)
                timestamp_ms = max(last_timestamp_ms + 1, now_ms)
                last_timestamp_ms = timestamp_ms

                disks, disk_markers = _detect_disks(frame, state)
                camera_z = float(state["geometry"]["H"])
                hand_width_mm = 43.5
                hand = _detect_mediapipe_hand(
                    frame,
                    mp,
                    hand_landmarker,
                    camera_z,
                    hand_width_mm,
                    timestamp_ms,
                )
                if hand is None:
                    hand = _detect_synthetic_hand(frame, camera_z)
                if hand:
                    cv2.putText(
                        frame,
                        _format_hand_status(hand),
                        (20, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 0),
                        2,
                        cv2.LINE_AA,
                    )

                _draw_trajectory(frame, state, trajectory_history)
                for x, y, confidence in disk_markers:
                    cv2.putText(
                        frame,
                        f"{confidence:.2f}",
                        (x + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 0, 0),
                        1,
                        cv2.LINE_AA,
                    )

                publisher.publish({"disks": disks, "hand": hand})

                if not args.no_window:
                    cv2.imshow("Delta robot vision", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            stop_event.set()
            hand_landmarker.close()
    finally:
        stop_event.set()
        grabber.join(timeout=1.0)
        state_poller.join(timeout=1.0)
        publisher.join(timeout=1.0)
        capture.release()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()