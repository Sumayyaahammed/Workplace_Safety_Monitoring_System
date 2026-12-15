import os
from datetime import timedelta
from functools import wraps
from io import BytesIO

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    jsonify,
    send_file,
)
from flask_wtf.csrf import CSRFProtect
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from werkzeug.security import check_password_hash
from dotenv import load_dotenv

from zone_routes import zone_bp
from db import delete_violation_and_alerts, query
from extensions import socketio
from camera_routes import camera_bp
from video_routes import video_bp
from monitoring_routes import monitoring_bp
from reports import csv_report, pdf_report
from dashboard_stats import get_dashboard_stats
from shifts import MAX_SHIFTS, check_shift, clock, load_shifts, to_minutes


load_dotenv()

login_manager = LoginManager()
login_manager.login_view = "login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "warning"


class Admin(UserMixin):
    def __init__(self, admin_id, username, role):
        self.id = str(admin_id)
        self.username = username
        self.role = role


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if current_user.role != "Admin":
            return "Forbidden", 403
        return view(*args, **kwargs)

    return wrapped


@login_manager.user_loader
def load_user(user_id):
    try:
        admin = query(
            """
            SELECT admin_id, username, role
            FROM admin_users
            WHERE admin_id = %s
            """,
            (user_id,),
            one=True,
        )

        if admin:
            return Admin(
                admin["admin_id"],
                admin["username"],
                admin["role"],
            )

    except Exception as error:
        print("User loading error:", error)

    return None


def get_violations(args):
    """Read violations with their type and camera names."""

    sql = """
        SELECT
            v.*,
            t.type_name,
            t.category,
            c.camera_name
        FROM violations AS v
        JOIN violation_types AS t
            ON v.type_id = t.type_id
        LEFT JOIN cameras AS c
            ON v.camera_id = c.camera_id
        WHERE 1 = 1
    """
    params = []

    filters = (
        ("type", "v.type_id", "="),
        ("camera", "v.camera_id", "="),
        ("video", "v.video_id", "="),
        ("from", "v.detected_at", ">="),
        ("to", "v.detected_at", "<="),
    )

    for field, column, operator in filters:
        value = args.get(field)

        if not value:
            continue

        if field == "to":
            value = value + " 23:59:59"

        sql += f" AND {column} {operator} %s"
        params.append(value)

    sql += " ORDER BY v.detected_at DESC LIMIT 1000"

    return query(sql, params)


def get_filter_options():
    violation_types = query(
        """
        SELECT type_id, type_name
        FROM violation_types
        ORDER BY type_name
        """
    )

    cameras = query(
        """
        SELECT camera_id, camera_name
        FROM cameras
        ORDER BY camera_name
        """
    )

    return violation_types, cameras


def add_snapshot_urls(records):
    """Convert saved Windows snapshot paths to Flask static URLs."""

    for record in records:
        stored_path = record.get("snapshot_path")

        if not stored_path:
            record["snapshot_url"] = None
            continue

        normalized_path = str(stored_path).replace("\\", "/")

        if "static/" in normalized_path:
            static_path = normalized_path.rsplit("static/", 1)[1]
        else:
            static_path = (
                "snapshots/"
                + os.path.basename(normalized_path)
            )

        record["snapshot_url"] = url_for(
            "static",
            filename=static_path,
        )

    return records


def create_app():
    app = Flask(__name__)

    app.config["SECRET_KEY"] = os.getenv(
        "SECRET_KEY",
        "development-secret-key-change-before-deployment",
    )
    app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=30)
    app.config["SESSION_COOKIE_SECURE"] = (
        os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    )

    CSRFProtect(app)
    login_manager.init_app(app)
    socketio.init_app(app)

    app.register_blueprint(camera_bp)
    app.register_blueprint(zone_bp)
    app.register_blueprint(video_bp)
    app.register_blueprint(monitoring_bp)

    os.makedirs(os.path.join("static", "uploads"), exist_ok=True)
    os.makedirs(os.path.join("static", "outputs"), exist_ok=True)
    os.makedirs(os.path.join("static", "snapshots"), exist_ok=True)

    @app.route("/")
    def index():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            if not username or not password:
                flash(
                    "Please enter username and password.",
                    "danger",
                )
                return render_template("login.html")

            try:
                admin = query(
                    """
                    SELECT admin_id, username, password_hash, role
                    FROM admin_users
                    WHERE username = %s
                    """,
                    (username,),
                    one=True,
                )

                if admin and check_password_hash(
                    admin["password_hash"],
                    password,
                ):
                    user = Admin(
                        admin["admin_id"],
                        admin["username"],
                        admin["role"],
                    )
                    login_user(user)

                    from flask import session
                    session.permanent = True

                    flash("Login successful!", "success")
                    return redirect(url_for("dashboard"))

                flash("Invalid username or password.", "danger")

            except Exception as error:
                print("Login error:", error)
                flash(
                    "Database connection failed. Please try again.",
                    "danger",
                )

        return render_template("login.html")

    @app.route("/dashboard")
    @login_required
    def dashboard():
        try:
            stats = get_dashboard_stats(
                request.args.get("days", 30, type=int),
                request.args.get("shift"),
            )
        except Exception as error:
            print("Dashboard statistics error:", error)
            stats = None

        return render_template("dashboard.html", stats=stats)

    def saved_shifts():
        """Shifts saved in the database (empty list if none are saved yet)."""
        return query(
            """
            SELECT shift_id, shift_name,
                   TIME_TO_SEC(start_time) DIV 60 AS start_min,
                   TIME_TO_SEC(end_time) DIV 60 AS end_min
            FROM shifts
            ORDER BY start_time
            """
        )

    @app.route("/shifts")
    @admin_required
    def shifts_page():
        try:
            rows = saved_shifts()
            problem = None
        except Exception as error:
            print("Shifts page error:", error)
            rows = []
            problem = "The shifts table is missing. Run shifts.sql once in the workplace_safety database."

        items = [
            {
                "id": row["shift_id"],
                "name": row["shift_name"],
                "start": clock(int(row["start_min"])),
                "end": clock(int(row["end_min"])),
                "crosses": int(row["start_min"]) >= int(row["end_min"]),
            }
            for row in rows
        ]
        return render_template(
            "shifts.html", shifts=items, problem=problem, limit=MAX_SHIFTS
        )

    @app.route("/shifts/save", methods=["POST"])
    @admin_required
    def save_shift():
        shift_id = request.form.get("shift_id", type=int)
        name = request.form.get("name", "").strip()
        start = to_minutes(request.form.get("start", ""))
        end = to_minutes(request.form.get("end", ""))

        try:
            others = [
                {
                    "name": row["shift_name"],
                    "start": int(row["start_min"]),
                    "end": int(row["end_min"]),
                    "id": row["shift_id"],
                }
                for row in saved_shifts()
                if row["shift_id"] != shift_id
            ]
            message = check_shift(name, start, end, others)

            if not message and shift_id is None and len(others) >= MAX_SHIFTS:
                message = f"You can save up to {MAX_SHIFTS} shifts."

            if message:
                flash(message, "danger")
            else:
                start_text = f"{start // 60:02d}:{start % 60:02d}:00"
                end_text = f"{end // 60:02d}:{end % 60:02d}:00"
                if shift_id:
                    query(
                        "UPDATE shifts SET shift_name = %s, start_time = %s, end_time = %s WHERE shift_id = %s",
                        (name, start_text, end_text, shift_id),
                        commit=True,
                    )
                    flash(f"Saved {name}.", "success")
                else:
                    query(
                        "INSERT INTO shifts (shift_name, start_time, end_time) VALUES (%s, %s, %s)",
                        (name, start_text, end_text),
                        commit=True,
                    )
                    flash(f"Added {name}.", "success")
        except Exception as error:
            print("Shift save error:", error)
            flash("Could not save the shift. Check the database.", "danger")

        return redirect(url_for("shifts_page"))

    @app.route("/shifts/<int:shift_id>/delete", methods=["POST"])
    @admin_required
    def delete_shift(shift_id):
        try:
            query("DELETE FROM shifts WHERE shift_id = %s", (shift_id,), commit=True)
            flash("Shift deleted.", "success")
        except Exception as error:
            print("Shift delete error:", error)
            flash("Could not delete the shift.", "danger")

        return redirect(url_for("shifts_page"))

    @app.route("/violations")
    @login_required
    def violations():
        try:
            records = add_snapshot_urls(
                get_violations(request.args)
            )
            violation_types, cameras = get_filter_options()

        except Exception as error:
            print("Violation list error:", error)
            flash(
                "Could not load violation records. Check the database connection.",
                "danger",
            )
            records = []
            violation_types = []
            cameras = []

        return render_template(
            "violations.html",
            violations=records,
            violation_types=violation_types,
            cameras=cameras,
            filters=request.args,
        )

    @app.route("/violations/<int:violation_id>/delete", methods=["POST"])
    @admin_required
    def delete_violation(violation_id):
        try:
            deleted = delete_violation_and_alerts(violation_id)

            if deleted:
                flash(
                    f"Violation record {violation_id} and its linked alerts were deleted.",
                    "success",
                )
            else:
                flash("That violation record was not found.", "warning")

        except Exception as error:
            print("Violation delete error:", error)
            flash(
                "Could not delete the violation record. Please check the database.",
                "danger",
            )

        return redirect(url_for("violations"))

    @app.route("/violations/delete-selected", methods=["POST"])
    @admin_required
    def delete_selected_violations():
        deleted = 0

        try:
            for violation_id in request.form.getlist("ids", type=int):
                if delete_violation_and_alerts(violation_id):
                    deleted += 1
            flash(f"Deleted {deleted} violation record(s).", "success")
        except Exception as error:
            print("Bulk delete error:", error)
            flash(
                f"Stopped after deleting {deleted} record(s). Check the terminal.",
                "danger",
            )

        return redirect(url_for("violations"))

    @app.route("/reports")
    @login_required
    def reports_page():
        try:
            records = get_violations(request.args)
            violation_types, cameras = get_filter_options()

        except Exception as error:
            print("Report page error:", error)
            flash(
                "Could not load report records. Check the database connection.",
                "danger",
            )
            records = []
            violation_types = []
            cameras = []

        filters = request.args.to_dict()

        return render_template(
            "reports.html",
            violations=records,
            violation_types=violation_types,
            cameras=cameras,
            filters=request.args,
            csv_url=url_for("download_csv_report", **filters),
            pdf_url=url_for("download_pdf_report", **filters),
        )

    @app.route("/reports/csv")
    @login_required
    def download_csv_report():
        try:
            records = get_violations(request.args)
            csv_text = csv_report(records)
            output = BytesIO(csv_text.encode("utf-8-sig"))
            output.seek(0)

            return send_file(
                output,
                mimetype="text/csv",
                as_attachment=True,
                download_name="workplace_safety_violations.csv",
            )

        except Exception as error:
            print("CSV report error:", error)
            flash("Could not create the CSV report.", "danger")
            return redirect(url_for("reports_page"))

    @app.route("/reports/pdf")
    @login_required
    def download_pdf_report():
        try:
            records = get_violations(request.args)
            output = BytesIO()
            pdf_report(records, output)
            output.seek(0)

            return send_file(
                output,
                mimetype="application/pdf",
                as_attachment=True,
                download_name="workplace_safety_violations.pdf",
            )

        except Exception as error:
            print("PDF report error:", error)
            flash("Could not create the PDF report.", "danger")
            return redirect(url_for("reports_page"))

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        logout_user()
        flash("You have been logged out successfully.", "success")
        return redirect(url_for("login"))

    @app.route("/health")
    def health():
        return jsonify({
            "status": "running",
            "application": "Workplace Safety Monitoring System",
        })

    @app.errorhandler(404)
    def page_not_found(error):
        return "Page not found.", 404

    @app.errorhandler(500)
    def internal_server_error(error):
        return "Internal server error.", 500

    return app


app = create_app()


if __name__ == "__main__":
    print("======================================")
    print(" WORKPLACE SAFETY MONITORING SYSTEM")
    print("======================================")
    print("Starting Flask application...")

    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False,
    )