import os
import uuid
import cv2

from db import query
from extensions import socketio


def save_violation(type_name, confidence, frame, camera_id=None, video_id=None,
                   track_id=None, frame_time=None, live=False):
    violation_type = query(
        "SELECT type_id FROM violation_types WHERE type_name=%s",
        (type_name,),
        one=True,
    )
    if not violation_type:
        return None

    os.makedirs(os.path.join("static", "snapshots"), exist_ok=True)
    filename = uuid.uuid4().hex + ".jpg"
    snapshot_path = os.path.join("static", "snapshots", filename)
    cv2.imwrite(snapshot_path, frame)

    violation_id = query(
        """
        INSERT INTO violations
        (type_id, camera_id, video_id, detected_at, frame_time, track_id,
         confidence, snapshot_path)
        VALUES (%s,%s,%s,NOW(),%s,%s,%s,%s)
        """,
        (
            violation_type["type_id"],
            camera_id,
            video_id,
            frame_time,
            track_id,
            round(float(confidence), 3),
            "snapshots/" + filename,
        ),
        commit=True,
    )

    if live:
        query(
            "INSERT INTO alerts (violation_id, channel) VALUES (%s,'Dashboard')",
            (violation_id,),
            commit=True,
        )
        socketio.emit(
            "alert",
            {
                "type": type_name,
                "camera": camera_id,
                "image": "/static/snapshots/" + filename,
            },
        )
    return violation_id


def save_stats(seen, violating, camera_id=None, video_id=None):
    query(
        """
        INSERT INTO monitoring_stats
        (camera_id, video_id, stat_date, workers_seen, workers_violating)
        VALUES (%s,%s,CURDATE(),%s,%s)
        """,
        (camera_id, video_id, seen, violating),
        commit=True,
    )
