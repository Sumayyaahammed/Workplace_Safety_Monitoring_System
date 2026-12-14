import glob
import os
import uuid

from flask import (Blueprint, flash, redirect, render_template, request,
                   url_for)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from db import delete_violation_and_alerts, query
from video_analyzer import active, output_path, start_analysis

video_bp = Blueprint("videos", __name__, url_prefix="/videos")

UPLOAD_FOLDER = os.path.join("static", "uploads", "videos")
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}


def allowed_file(filename):
    return ("." in filename
            and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS)


@video_bp.route("/", methods=["GET", "POST"])
@login_required
def video_upload():
    if current_user.role != "Admin":
        return "Forbidden", 403

    if request.method == "POST":
        file = request.files.get("video")

        if not file or file.filename == "":
            flash("Please select a video.", "danger")
            return redirect(url_for("videos.video_upload"))

        if not allowed_file(file.filename):
            flash("Only MP4, AVI, MOV and MKV files are allowed.", "danger")
            return redirect(url_for("videos.video_upload"))

        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        extension = secure_filename(file.filename).rsplit(".", 1)[-1].lower()
        filename = f"{uuid.uuid4().hex}.{extension}"
        full_path = os.path.join(UPLOAD_FOLDER, filename)
        relative_path = f"static/uploads/videos/{filename}"

        try:
            file.save(full_path)
            video_id = query(
                """
                INSERT INTO video_uploads (admin_id, file_path, status)
                VALUES (%s, %s, 'Pending')
                """,
                (int(current_user.id), relative_path),
                commit=True,
            )
            start_analysis(video_id, relative_path)
            flash("Video uploaded. Analysis has started.", "success")
        except Exception as error:
            if os.path.exists(full_path):
                os.remove(full_path)
            print("Video upload error:", error)
            flash("Unable to upload video. Check the VS Code terminal.", "danger")

        return redirect(url_for("videos.video_upload"))

    videos = query(
        """
        SELECT video_id, file_path, uploaded_at, status
        FROM video_uploads
        ORDER BY video_id DESC
        """
    )

    for video in videos:
        path = output_path(video["video_id"])
        video["busy"] = video["video_id"] in active
        video["result_url"] = None
        if video["status"] == "Completed" and os.path.exists(path):
            video["result_url"] = url_for(
                "static", filename=f"outputs/{os.path.basename(path)}")

    return render_template("video_upload.html", videos=videos,
                           busy=bool(active))


@video_bp.route("/<int:video_id>/analyze", methods=["POST"])
@login_required
def analyze_video(video_id):
    if current_user.role != "Admin":
        return "Forbidden", 403

    video = query("SELECT file_path FROM video_uploads WHERE video_id = %s",
                  (video_id,), one=True)

    if video:
        start_analysis(video_id, video["file_path"])
        flash(f"Analysis started for video {video_id}.", "success")
    else:
        flash("Video not found.", "warning")

    return redirect(url_for("videos.video_upload"))


@video_bp.route("/<int:video_id>/delete", methods=["POST"])
@login_required
def delete_video(video_id):
    if current_user.role != "Admin":
        return "Forbidden", 403

    if video_id in active:
        flash("Wait for the analysis to finish before deleting.", "warning")
        return redirect(url_for("videos.video_upload"))

    try:
        video = query("SELECT file_path FROM video_uploads WHERE video_id = %s",
                      (video_id,), one=True)
        if not video:
            flash("Video not found.", "warning")
            return redirect(url_for("videos.video_upload"))

        for row in query(
                "SELECT violation_id FROM violations WHERE video_id = %s",
                (video_id,)):
            delete_violation_and_alerts(row["violation_id"])

        query("DELETE FROM video_uploads WHERE video_id = %s",
              (video_id,), commit=True)
    except Exception as error:
        print("Video delete error:", error)
        flash("Could not delete the video. Check the terminal.", "danger")
        return redirect(url_for("videos.video_upload"))

    files = [video["file_path"], output_path(video_id)]
    files += glob.glob(os.path.join("static", "snapshots",
                                    f"video_{video_id}_*.jpg"))
    for path in files:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError as error:
            print("Could not remove file:", path, error)

    flash(f"Video {video_id} deleted.", "success")
    return redirect(url_for("videos.video_upload"))