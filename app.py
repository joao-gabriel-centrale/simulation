"""Flask application for the interactive Delta robot simulator."""

import threading

from flask import Flask, Response, jsonify, render_template, request

from kinematics import inverse_kinematics

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

_video_condition = threading.Condition()
_video_state = {
    "publishing": False,
    "frame": None,
    "sequence": 0,
    "frames_received": 0,
    "clients": 0,
}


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
