
from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user
from db import query

camera_bp = Blueprint("cameras", __name__, url_prefix="/cameras")


def require_admin(view):
    from functools import wraps

    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if current_user.role != "Admin":
            return "Forbidden", 403
        return view(*args, **kwargs)
    return wrapped


@camera_bp.route("/")
@login_required
def camera_list():
    cameras = query(
        """
        SELECT camera_id, camera_name, source_url, location
        FROM cameras
        ORDER BY camera_id DESC
        """
    )
    return render_template("cameras.html", cameras=cameras)


@camera_bp.route("/add", methods=["GET", "POST"])
@require_admin
def add_camera():
    if request.method == "POST":
        camera_name = request.form.get("camera_name", "").strip()
        source_url = request.form.get("source_url", "").strip()
        location = request.form.get("location", "").strip()

        if not camera_name or not source_url:
            flash("Camera name and source are required.", "danger")
            return render_template("add_camera.html")

        try:
            query(
                """
                INSERT INTO cameras (camera_name, source_url, location)
                VALUES (%s, %s, %s)
                """,
                (camera_name, source_url, location or None),
                commit=True
            )
            flash("Camera added successfully.", "success")
            return redirect(url_for("cameras.camera_list"))

        except Exception as error:
            print("Camera creation error:", error)
            flash("Unable to add camera. Check the database connection.", "danger")

    return render_template("add_camera.html")


@camera_bp.route("/edit/<int:camera_id>", methods=["GET", "POST"])
@require_admin
def edit_camera(camera_id):
    camera = query(
        "SELECT * FROM cameras WHERE camera_id = %s",
        (camera_id,),
        one=True
    )

    if not camera:
        flash("Camera not found.", "danger")
        return redirect(url_for("cameras.camera_list"))

    if request.method == "POST":
        camera_name = request.form.get("camera_name", "").strip()
        source_url = request.form.get("source_url", "").strip()
        location = request.form.get("location", "").strip()

        if not camera_name or not source_url:
            flash("Camera name and source are required.", "danger")
            return render_template("add_camera.html", camera=camera)

        try:
            query(
                """
                UPDATE cameras
                SET camera_name = %s, source_url = %s, location = %s
                WHERE camera_id = %s
                """,
                (camera_name, source_url, location or None, camera_id),
                commit=True
            )
            flash("Camera updated successfully.", "success")
            return redirect(url_for("cameras.camera_list"))

        except Exception as error:
            print("Camera update error:", error)
            flash("Unable to update camera.", "danger")

    return render_template("add_camera.html", camera=camera)


@camera_bp.route("/delete/<int:camera_id>", methods=["POST"])
@require_admin
def delete_camera(camera_id):
    try:
        query(
            "DELETE FROM cameras WHERE camera_id = %s",
            (camera_id,),
            commit=True
        )
        flash("Camera deleted successfully.", "success")

    except Exception as error:
        print("Camera deletion error:", error)
        flash(
            "Unable to delete camera. It may be referenced by existing records.",
            "danger"
        )

    return redirect(url_for("cameras.camera_list"))
