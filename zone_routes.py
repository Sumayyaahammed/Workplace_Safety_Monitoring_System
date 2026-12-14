import json
import math

import cv2
from flask import (
    Blueprint,
    Response,
    render_template,
    request,
    redirect,
    url_for,
    flash
)
from flask_login import login_required, current_user

from db import query


zone_bp = Blueprint("zones", __name__, url_prefix="/zones")


def require_admin(view):
    from functools import wraps

    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if current_user.role != "Admin":
            return "Forbidden", 403
        return view(*args, **kwargs)
    return wrapped

ZONE_TYPES = [
    "Restricted",
    "Danger",
    "Clearance",
    "Operator",
    "Guard"
]


def validate_polygon(raw_polygon):
    """Validate a polygon containing at least three normalized points."""

    try:
        points = json.loads(raw_polygon)

        if not isinstance(points, list) or len(points) < 3:
            return None

        validated = []

        for point in points:
            if not isinstance(point, dict):
                return None

            x = point.get("x")
            y = point.get("y")

            if (
                isinstance(x, bool)
                or isinstance(y, bool)
                or not isinstance(x, (int, float))
                or not isinstance(y, (int, float))
                or not math.isfinite(x)
                or not math.isfinite(y)
                or not 0 <= x <= 1
                or not 0 <= y <= 1
            ):
                return None

            validated.append({"x": float(x), "y": float(y)})

        return validated

    except (ValueError, TypeError):
        return None


@zone_bp.route("/")
@login_required
def zone_list():
    zones = query(
        """
        SELECT
            rz.zone_id,
            rz.camera_id,
            rz.zone_type,
            rz.polygon_json,
            c.camera_name
        FROM restricted_zones rz
        JOIN cameras c ON rz.camera_id = c.camera_id
        ORDER BY rz.zone_id DESC
        """
    )

    return render_template("zones.html", zones=zones)


@zone_bp.route("/add", methods=["GET", "POST"])
@require_admin
def add_zone():
    cameras = query(
        """
        SELECT camera_id, camera_name
        FROM cameras
        ORDER BY camera_name
        """
    )

    if not cameras:
        flash("Please add a camera before creating a zone.", "warning")
        return redirect(url_for("cameras.camera_list"))

    if request.method == "POST":
        zones = []

        try:
            camera_id = int(request.form.get("camera_id", ""))

            for item in json.loads(request.form.get("zones_json", "[]")):
                polygon = validate_polygon(json.dumps(item["points"]))

                if item["type"] not in ZONE_TYPES or polygon is None:
                    raise ValueError("Invalid zone")

                zones.append((item["type"], polygon))

        except (ValueError, TypeError, KeyError):
            zones = []

        if not zones:
            flash("Draw at least one zone with three or more points.", "danger")
        else:
            try:
                for zone_type, polygon in zones:
                    query(
                        """
                        INSERT INTO restricted_zones
                            (camera_id, zone_type, polygon_json)
                        VALUES (%s, %s, %s)
                        """,
                        (camera_id, zone_type, json.dumps(polygon)),
                        commit=True
                    )

                flash(f"{len(zones)} zone(s) created successfully.", "success")
                return redirect(url_for("zones.zone_list"))

            except Exception as error:
                print("Zone creation error:", error)
                flash("Unable to save all zones. Check the zone list.", "danger")

    return render_template(
        "add_zone.html",
        cameras=cameras,
        zone_types=ZONE_TYPES,
        zone=None
    )


@zone_bp.route("/edit/<int:zone_id>", methods=["GET", "POST"])
@require_admin
def edit_zone(zone_id):
    zone = query(
        """
        SELECT zone_id, camera_id, zone_type, polygon_json
        FROM restricted_zones
        WHERE zone_id = %s
        """,
        (zone_id,),
        one=True
    )

    if not zone:
        flash("Zone not found.", "danger")
        return redirect(url_for("zones.zone_list"))

    cameras = query(
        """
        SELECT camera_id, camera_name
        FROM cameras
        ORDER BY camera_name
        """
    )

    if request.method == "POST":
        camera_id = request.form.get("camera_id", "").strip()
        zone_type = request.form.get("zone_type", "").strip()
        raw_polygon = request.form.get("polygon_json", "")

        polygon = validate_polygon(raw_polygon)

        if zone_type not in ZONE_TYPES or polygon is None:
            flash("Please provide a valid zone type and polygon.", "danger")
        else:
            try:
                query(
                    """
                    UPDATE restricted_zones
                    SET camera_id = %s,
                        zone_type = %s,
                        polygon_json = %s
                    WHERE zone_id = %s
                    """,
                    (
                        int(camera_id),
                        zone_type,
                        json.dumps(polygon),
                        zone_id
                    ),
                    commit=True
                )

                flash("Zone updated successfully.", "success")
                return redirect(url_for("zones.zone_list"))

            except (ValueError, TypeError):
                flash("Invalid camera selection.", "danger")
            except Exception as error:
                print("Zone update error:", error)
                flash("Unable to update zone.", "danger")

    return render_template(
        "add_zone.html",
        cameras=cameras,
        zone_types=ZONE_TYPES,
        zone=zone
    )


@zone_bp.route("/delete/<int:zone_id>", methods=["POST"])
@require_admin
def delete_zone(zone_id):
    try:
        query(
            "DELETE FROM restricted_zones WHERE zone_id = %s",
            (zone_id,),
            commit=True
        )

        flash("Zone deleted successfully.", "success")

    except Exception as error:
        print("Zone deletion error:", error)
        flash("Unable to delete zone.", "danger")

    return redirect(url_for("zones.zone_list"))


@zone_bp.route("/snapshot/<int:camera_id>")
@require_admin
def snapshot(camera_id):
    """Return one picture from the camera, used for drawing zones."""
    camera = query(
        "SELECT source_url FROM cameras WHERE camera_id = %s",
        (camera_id,),
        one=True
    )

    if not camera:
        return "Camera not found.", 404

    source = str(camera["source_url"]).strip().strip('"').strip("'")
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    frame = None

    try:
        # Webcams often return dark frames first, so read a few.
        for _ in range(10):
            success, current = capture.read()
            if not success:
                break
            frame = current
    finally:
        capture.release()

    if frame is None:
        return "Could not read the camera.", 503

    encoded, jpeg = cv2.imencode(".jpg", frame)

    if not encoded:
        return "Could not create the picture.", 500

    return Response(
        jpeg.tobytes(),
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store"}
    )