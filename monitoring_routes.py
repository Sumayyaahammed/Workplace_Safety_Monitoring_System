import threading
import time

import cv2
from flask import (Blueprint, Response, flash, jsonify, redirect,
                   render_template, request, url_for)
from flask_login import current_user, login_required

from db import query

monitoring_bp = Blueprint("monitoring", __name__, url_prefix="/monitoring")

lock = threading.Lock()
state = {"thread": None, "stop": None, "camera_id": None,
         "frame": None, "count": 0, "error": None, "filter": ""}


def is_running():
    thread = state["thread"]
    return thread is not None and thread.is_alive()


def save_frame(frame):
    ok, jpeg = cv2.imencode(".jpg", frame)
    if ok:
        state["frame"] = jpeg.tobytes()
        state["count"] += 1


def worker(camera_id, stop):
    try:
        from monitor import main  # loaded only when monitoring starts

        main(camera_id, on_frame=save_frame, stop_event=stop,
             get_filter=lambda: state["filter"])

        if state["frame"] is None and not stop.is_set():
            state["error"] = "No video received. Check the VS Code terminal."
    except Exception as error:
        print("Monitoring error:", error)
        state["error"] = "Monitoring failed. Check the VS Code terminal."


@monitoring_bp.route("/")
@login_required
def page():
    cameras = query(
        "SELECT camera_id, camera_name FROM cameras ORDER BY camera_name"
    )
    return render_template("monitoring.html", cameras=cameras,
                           running=is_running(),
                           selected=state["camera_id"])


@monitoring_bp.route("/start", methods=["POST"])
@login_required
def start():
    if current_user.role != "Admin":
        return "Forbidden", 403

    camera_id = request.form.get("camera_id", type=int)

    with lock:
        if camera_id is None:
            flash("Select a camera first.", "warning")
        elif is_running():
            flash("Monitoring is already running. Stop it first.", "warning")
        else:
            stop = threading.Event()
            thread = threading.Thread(
                target=worker, args=(camera_id, stop), daemon=True)
            state.update(thread=thread, stop=stop, camera_id=camera_id,
                         frame=None, count=0, error=None)
            thread.start()

    return redirect(url_for("monitoring.page"))


@monitoring_bp.route("/stop", methods=["POST"])
@login_required
def stop():
    if current_user.role != "Admin":
        return "Forbidden", 403

    with lock:
        if is_running():
            state["stop"].set()
            state["thread"].join(timeout=10)

    return redirect(url_for("monitoring.page"))


def frames():
    sent = 0
    while is_running():
        if state["frame"] is not None and state["count"] != sent:
            sent = state["count"]
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + state["frame"] + b"\r\n")
        time.sleep(0.05)


@monitoring_bp.route("/feed")
@login_required
def feed():
    return Response(frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@monitoring_bp.route("/status")
@login_required
def status():
    alerts = []
    word = request.args.get("type", "")
    state["filter"] = word

    if state["camera_id"] is not None:
        rows = query(
            """
            SELECT t.type_name, v.detected_at
            FROM violations AS v
            JOIN violation_types AS t ON v.type_id = t.type_id
            WHERE v.camera_id = %s AND t.type_name LIKE %s
            ORDER BY v.detected_at DESC
            LIMIT 5
            """,
            (state["camera_id"], f"%{word}%"),
        )
        alerts = [f'{row["detected_at"]}  {row["type_name"]}' for row in rows]

    if state["error"]:
        text = state["error"]
    elif not is_running():
        text = "Stopped"
    elif state["frame"] is None:
        text = "Starting. Loading the AI models..."
    else:
        text = "Monitoring"

    return jsonify(running=is_running(), text=text, alerts=alerts)