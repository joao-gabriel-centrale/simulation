"""Flask application for the interactive Delta robot simulator."""

import math
import threading
import time

from flask import Flask, Response, jsonify, render_template, request

from kinematics import inverse_kinematics
from simulation_state import SimulationState
from supervisor import Supervisor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
simulation = SimulationState()

_supervisor_lock = threading.Lock()
_supervisor_thread: threading.Thread | None = None
_supervisor_url = "http://127.0.0.1:5000"

_video_condition = threading.Condition()
_video_state = {
    "publishing": False,
    "frame": None,
    "sequence": 0,
    "frames_received": 0,
    "clients": 0,
}


def _ensure_supervisor_running() -> None:
    global _supervisor_thread
    with _supervisor_lock:
        if _supervisor_thread is not None and _supervisor_thread.is_alive():
            return
        supervisor = Supervisor(_supervisor_url)
        _supervisor_thread = threading.Thread(
            target=supervisor.run,
            name="delta-supervisor",
            daemon=True,
        )
        _supervisor_thread.start()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/ik")
def solve_ik():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"valid": False, "reason": "Request body must be a JSON object"}), 400

    required = ("X", "Y", "Z", "R", "r", "L", "l")
    missing = [key for key in required if key not in data]
    if missing:
        return jsonify(
            {"valid": False, "reason": f"Missing required values: {', '.join(missing)}"}
        ), 400

    try:
        result = inverse_kinematics(
            *(data[key] for key in required),
            base_height=data.get("H", 500),
        )
    except ValueError as error:
        return jsonify({"valid": False, "reason": str(error)}), 400

    return jsonify(result)


@app.get("/api/simulation/state")
def simulation_state():
    return jsonify(simulation.public_state())


@app.put("/api/simulation/disks")
def update_simulation_disks():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "disks" not in data:
        return jsonify({"error": "Le corps doit contenir la liste disks"}), 400
    try:
        simulation.replace_disks(data["disks"])
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"updated": True, "count": len(data["disks"])})


@app.put("/api/simulation/geometry")
def update_simulation_geometry():
    data = request.get_json(silent=True)
    try:
        simulation.set_geometry(data)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    return jsonify({"updated": True, "geometry": simulation.public_state()["geometry"]})


@app.post("/api/simulation/target")
def confirm_target_mass():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Le corps doit être un objet JSON"}), 400
    try:
        simulation.set_target(data.get("mass_g"))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    try:
        _ensure_supervisor_running()
    except RuntimeError as error:
        return jsonify({"error": f"Impossible de démarrer le superviseur : {error}"}), 503
    return jsonify({"confirmed": True})


@app.post("/api/simulation/hand")
def set_simulated_hand():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("available"), bool):
        return jsonify({"error": "Le champ available booléen est obligatoire"}), 400
    hand = data.get("hand")
    heartbeat = data.get("heartbeat", False)
    if not isinstance(heartbeat, bool):
        return jsonify({"error": "heartbeat doit être booléen"}), 400
    if hand is not None and not isinstance(hand, dict):
        return jsonify({"error": "hand doit être un objet JSON"}), 400
    if data["available"] and not isinstance(hand, dict) and not heartbeat:
        return jsonify({"error": "Une main disponible doit fournir sa position x, y, z"}), 400
    if hand is not None:
        if any(
            isinstance(hand.get(axis), bool)
            or not isinstance(hand.get(axis), (int, float))
            or not math.isfinite(hand[axis])
            for axis in ("x", "y", "z")
        ):
            return jsonify({"error": "La position de main doit contenir des coordonnées finies"}), 400
    with simulation.lock:
        if heartbeat:
            simulation.hand_available = bool(
                data["available"] and simulation.vision.get("hand")
            )
        else:
            simulation.hand_available = data["available"]
            simulation.vision["hand"] = (
                {
                    "x": float(hand["x"]),
                    "y": float(hand["y"]),
                    "z": float(hand["z"]),
                    "reachable": data["available"],
                    "confidence": 1.0,
                }
                if data["available"]
                else None
            )
            simulation.vision["hand_source"] = "ui" if data["available"] else None
        simulation.vision["updated_at"] = time.monotonic()
    return jsonify({"available": simulation.hand_available})


@app.post("/api/simulation/command")
def simulation_command():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Le corps doit être un objet JSON"}), 400

    command = data.get("command")
    try:
        if command == "move":
            position = data.get("position")
            geometry = simulation.public_state()["geometry"]
            if not isinstance(position, dict):
                raise ValueError("La commande move exige position")
            result = inverse_kinematics(
                position.get("x"),
                position.get("y"),
                position.get("z") - geometry["H"],
                geometry["R"],
                geometry["r"],
                geometry["L"],
                geometry["l"],
                base_height=geometry["H"],
            )
            if not result["valid"]:
                raise ValueError(result["reason"])
            simulation.set_pose(position, result["theta_deg"])
        elif command == "grasp":
            simulation.grasp(str(data.get("disk_id", "")))
        elif command == "release":
            simulation.release(data.get("support", "floor"))
        elif command == "lighting":
            color = data.get("color")
            if color not in {"off", "yellow", "green", "red", "red_blink"}:
                raise ValueError("Couleur d'éclairage inconnue")
            with simulation.lock:
                simulation.flags["lighting"] = color
        elif command == "state":
            state = data.get("value")
            if not isinstance(state, str) or not state:
                raise ValueError("La valeur de l'état est obligatoire")
            with simulation.lock:
                simulation.flags["state"] = state
        elif command == "trajectory":
            points = data.get("points") if "points" in data else None
            completed = data.get("completed")
            if (points is not None and not isinstance(points, list)) or not isinstance(completed, int):
                raise ValueError("La trajectoire doit contenir une progression entière et une liste de points optionnelle")
            with simulation.lock:
                if points is not None:
                    simulation.trajectory["points"] = points
                simulation.trajectory["completed"] = completed
        elif command == "emergency":
            with simulation.lock:
                simulation.flags["emergency_stop"] = True
                simulation.flags["state"] = "ESTOP"
                simulation.flags["catch"] = False
                # L'arrêt d'urgence reste signalé par l'état; le fond sert aux deux signaux demandés.
                simulation.flags["lighting"] = "off"
                simulation.events.append({"type": "emergency_stop"})
            simulation.release("floor")
        elif command == "reset":
            with simulation.lock:
                simulation.flags["reset_requested"] = True
        else:
            raise ValueError("Commande de simulation inconnue")
    except (TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400

    return jsonify({"accepted": True, "state": simulation.public_state()})


@app.get("/api/simulation/mass")
def read_mass_sensor():
    disk_id = request.args.get("disk_id", "")
    try:
        measurement = simulation.mass_sensor(disk_id)
    except ValueError as error:
        return jsonify({"error": str(error)}), 409
    if not measurement["ready"]:
        return jsonify(measurement), 425
    return jsonify(measurement)


@app.post("/api/vision/observations")
def update_vision_observations():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("disks"), list):
        return jsonify({"error": "Les observations doivent contenir une liste disks"}), 400
    hand = data.get("hand")
    if hand is not None:
        required = ("x", "y", "z", "reachable")
        if not isinstance(hand, dict) or any(key not in hand for key in required):
            return jsonify({"error": "Observation de main incomplète"}), 400
        if not isinstance(hand["reachable"], bool):
            return jsonify({"error": "reachable doit être booléen"}), 400
        for axis in ("x", "y", "z"):
            value = hand[axis]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return jsonify({"error": f"La coordonnée de main {axis} doit être numérique"}), 400
            if not math.isfinite(value):
                return jsonify({"error": f"La coordonnée de main {axis} doit être finie"}), 400
    observations = []
    for observation in data["disks"]:
        if not isinstance(observation, dict) or "id" not in observation:
            return jsonify({"error": "Chaque détection doit contenir id, x, y et confidence"}), 400
        detection = {"id": str(observation["id"])}
        for key in ("x", "y", "confidence"):
            value = observation.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return jsonify({"error": f"La propriété détectée {key} doit être numérique"}), 400
            if not math.isfinite(value):
                return jsonify({"error": f"La propriété détectée {key} doit être finie"}), 400
            detection[key] = float(value)
        if not 0 <= detection["confidence"] <= 1:
            return jsonify({"error": "confidence doit être comprise entre 0 et 1"}), 400
        observations.append(detection)
    with simulation.lock:
        if hand is not None or simulation.vision.get("hand_source") != "ui":
            simulation.vision["hand"] = hand
            simulation.vision["hand_source"] = "vision" if hand else None
            simulation.hand_available = bool(hand and hand["reachable"])
        simulation.vision = {
            **simulation.vision,
            "disks": observations,
            "updated_at": time.monotonic(),
        }
    return jsonify({"received": True})


@app.post("/api/simulation/reset")
def reset_emergency_stop():
    with simulation.lock:
        home_z = 150.0
        if (
            abs(simulation.robot_pose["x"]) > 2
            or abs(simulation.robot_pose["y"]) > 2
            or abs(simulation.robot_pose["z"] - home_z) > 2
        ):
            return jsonify({"error": "Le robot doit être revenu à sa position home"}), 409
        simulation.flags["emergency_stop"] = False
        simulation.flags["reset_requested"] = False
        simulation.flags["state"] = "IDLE"
        simulation.flags["lighting"] = "off"
        simulation.target_mass_g = None
        simulation.target_confirmed = False
    return jsonify({"reset": True})


@app.post("/api/video/start")
def start_video_stream():
    with _video_condition:
        _video_state["publishing"] = True
        _video_state["frame"] = None
        _video_state["sequence"] = 0
        _video_state["frames_received"] = 0
        _video_condition.notify_all()
    return jsonify({"publishing": True})


@app.post("/api/video/stop")
def stop_video_stream():
    with _video_condition:
        _video_state["publishing"] = False
        _video_state["frame"] = None
        _video_condition.notify_all()
    return jsonify({"publishing": False})


@app.get("/api/video/status")
def video_stream_status():
    with _video_condition:
        return jsonify(
            {
                "publishing": _video_state["publishing"],
                "frames_received": _video_state["frames_received"],
                "clients": _video_state["clients"],
            }
        )


@app.post("/api/video/frame")
def receive_video_frame():
    if request.mimetype != "image/jpeg":
        return jsonify({"error": "Frame must use image/jpeg content type"}), 415

    frame = request.get_data(cache=False)
    if len(frame) < 4 or not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
        return jsonify({"error": "Request body is not a valid JPEG frame"}), 400

    with _video_condition:
        if not _video_state["publishing"]:
            return jsonify({"error": "Video publishing is stopped"}), 409
        _video_state["frame"] = frame
        _video_state["sequence"] += 1
        _video_state["frames_received"] += 1
        sequence = _video_state["sequence"]
        _video_condition.notify_all()

    return jsonify({"received": True, "sequence": sequence})


@app.get("/video_feed")
def video_feed():
    with _video_condition:
        if not _video_state["publishing"]:
            return jsonify({"error": "Start video publishing in the simulator first"}), 503
        _video_state["clients"] += 1

    def generate_frames():
        last_sequence = 0
        try:
            while True:
                with _video_condition:
                    while (
                        _video_state["publishing"]
                        and _video_state["sequence"] == last_sequence
                    ):
                        _video_condition.wait()

                    if not _video_state["publishing"]:
                        break

                    frame = _video_state["frame"]
                    last_sequence = _video_state["sequence"]

                if frame:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: "
                        + str(len(frame)).encode("ascii")
                        + b"\r\n\r\n"
                        + frame
                        + b"\r\n"
                    )
        finally:
            with _video_condition:
                _video_state["clients"] -= 1

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


if __name__ == "__main__":
    app.run(debug=True, threaded=True, use_reloader=False)
