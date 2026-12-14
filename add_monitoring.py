"""Connects Safety Monitoring to the dashboard. Run once from the project folder."""
import shutil
from pathlib import Path

CHANGES = {
    "monitor.py": [
        ("def main():", "def main(camera_id=None, on_frame=None, stop_event=None):"),
        (r'selected_id = int(input("\nEnter Camera ID to monitor: "))',
         r'selected_id = camera_id if camera_id is not None else int(input("\nEnter Camera ID to monitor: "))'),
        ("while True:", "while stop_event is None or not stop_event.is_set():"),
        ('''            cv2.imshow(
                "AI Workplace Safety Monitoring",
                annotated_frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
''', '''            if on_frame is not None:
                on_frame(annotated_frame)
            else:
                cv2.imshow("AI Workplace Safety Monitoring", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
'''),
        ("        cv2.destroyAllWindows()",
         "        if on_frame is None:\n            cv2.destroyAllWindows()"),
    ],
    "app.py": [
        ("from video_routes import video_bp",
         "from video_routes import video_bp\nfrom monitoring_routes import monitoring_bp"),
        ("app.register_blueprint(video_bp)",
         "app.register_blueprint(video_bp)\n    app.register_blueprint(monitoring_bp)"),
        ("debug=True,", "debug=True,\n        use_reloader=False,"),
    ],
    "templates/dashboard.html": [
        ("<p>Camera monitoring and zone evaluation are available.</p>",
         "<p>Camera monitoring and zone evaluation are available.</p>\n"
         "            <a href=\"{{ url_for('monitoring.page') }}\">Open Monitoring</a>"),
    ],
}

results = {}
for name, changes in CHANGES.items():
    text = Path(name).read_text(encoding="utf-8")
    for old, new in changes:
        if text.count(old) != 1:
            raise SystemExit(f"Stopped, nothing changed. Could not match in {name}:\n{old}")
        text = text.replace(old, new)
    results[name] = text

for name, text in results.items():
    shutil.copy(name, name + ".bak")
    Path(name).write_text(text, encoding="utf-8")
    print("Updated", name, "(backup:", name + ".bak)")