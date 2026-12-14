"""Run PPE detection on an uploaded video in the background."""
import os
import threading
from datetime import datetime

import cv2

from db import delete_violation_and_alerts, query
from monitor_service import MonitorService

OUTPUT_DIR = os.path.join("static", "outputs")
active = set()           # video IDs queued or being analysed
lock = threading.Lock()  # analyse one video at a time


def output_path(video_id):
    return os.path.join(OUTPUT_DIR, f"video_{video_id}.webm")


def set_status(video_id, status):
    query("UPDATE video_uploads SET status = %s WHERE video_id = %s",
          (status, video_id), commit=True)


def start_analysis(video_id, path):
    if video_id in active:
        return
    active.add(video_id)
    threading.Thread(target=worker, args=(video_id, path), daemon=True).start()


def worker(video_id, path):
    try:
        with lock:
            set_status(video_id, "Processing")
            analyze(video_id, path)
            set_status(video_id, "Completed")
    except Exception as error:
        print(f"Video {video_id} analysis error:", error)
        try:
            set_status(video_id, "Failed")
        except Exception as status_error:
            print("Status update error:", status_error)
    finally:
        active.discard(video_id)


def analyze(video_id, path):
    from monitor import (PPE_MODEL_PATH, REPEAT_WAIT_SECONDS, SNAPSHOT_DIR,
                         WORKER_TRACKER_CONFIG, resize_for_monitor)
    from rules import evaluate_ppe_violations
    from video_processor import VideoProcessor

    # Remove results from an earlier unfinished run.
    for row in query("SELECT violation_id FROM violations WHERE video_id = %s",
                     (video_id,)):
        delete_violation_and_alerts(row["violation_id"])

    processor = VideoProcessor(confidence=0.40, model_path=PPE_MODEL_PATH,
                               tracker_path=WORKER_TRACKER_CONFIG)
    if not processor.supports_ppe_detection:
        raise RuntimeError("The model does not support PPE detection.")

    service = MonitorService()
    service.record_once_per_source = True

    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    fps = video.get(cv2.CAP_PROP_FPS) or 25
    writer = None
    frame_number = 0
    last_saved = {}  # violation type -> video time in seconds
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    try:
        while True:
            success, original = video.read()
            if not success:
                break

            frame_number += 1
            video_time = frame_number / fps
            frame = resize_for_monitor(original)
            annotated, detections = processor.process_frame(frame)
            violations = evaluate_ppe_violations(
                detections,
                required=processor.supported_ppe_items,
                explicit_negative_classes=processor.supports_explicit_ppe_violations,
            )

            for index, name in enumerate(sorted(
                    {item["violation_type"] for item in violations})):
                cv2.putText(annotated, "WARNING: " + name,
                            (20, 40 + index * 35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

            for violation in violations:
                name = violation["violation_type"]
                track_id = violation.get("track_id")
                if track_id is None or not service.should_record(None, name, track_id):
                    continue
                if (name in last_saved
                        and video_time - last_saved[name] < REPEAT_WAIT_SECONDS):
                    continue

                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                snapshot = os.path.join(SNAPSHOT_DIR,
                                        f"video_{video_id}_{stamp}.jpg")
                cv2.imwrite(snapshot, annotated)
                service.record_violation(None, dict(violation, track_id=None),
                                         snapshot, video_id=video_id)
                service.mark_recorded(None, name, track_id)
                last_saved[name] = video_time

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(output_path(video_id),
                                         cv2.VideoWriter_fourcc(*"VP80"),
                                         fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Cannot create the output video.")
            writer.write(annotated)

        if writer is None:
            raise RuntimeError("The video contains no readable frames.")
    finally:
        video.release()
        if writer is not None:
            writer.release()