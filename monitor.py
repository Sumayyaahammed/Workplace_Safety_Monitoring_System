import cv2
import os
import time
import numpy as np
import torch
import torch.nn as nn

from collections import deque
from datetime import datetime
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

from video_processor import VideoProcessor
from rules import (
    evaluate_ppe_violations,
    evaluate_wrist_violations,
    evaluate_zone_violations,
)
from monitor_service import MonitorService


SNAPSHOT_DIR = "static/snapshots"
MAX_INFERENCE_SIDE = 640
# Save the same violation type again only after this many seconds.
REPEAT_WAIT_SECONDS = 60
VERBOSE_FRAME_LOGS = False

PPE_MODEL_PATH = os.path.join(
    "models",
    "ppe_construction_candidate.pt",
)

WORKER_TRACKER_CONFIG = os.environ.get(
    "WORKER_TRACKER_CONFIG",
    os.path.join("models", "workplace_botsort_person.yaml"),
)

POSE_MODEL_PATH = os.environ.get(
    "POSE_MODEL_PATH",
    os.path.join("models", "yolov8n-pose.pt"),
)

GUARD_MODEL_PATH = os.environ.get(
    "GUARD_MODEL_PATH",
    os.path.join("models", "guard_classifier.pth"),
)

# Machine guard detection enabled for Camera ID 4
GUARD_CAMERA_IDS = {4}  # add the new camera's ID, for example {4, 5}

GUARD_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])


def send_alert(violation_type, camera_name, snapshot_path):
    """Push a live alert to every open page of the web application."""

    try:
        from extensions import socketio

        socketio.emit("violation_alert", {
            "type": violation_type,
            "camera": camera_name,
            "time": datetime.now().strftime("%H:%M:%S"),
            "snapshot": "/" + snapshot_path.replace("\\", "/"),
        })
    except Exception as error:
        print("Alert error:", error)


def get_camera_source(source_url):
    """Convert webcam numbers to integers and remove path quotes."""

    source = str(source_url).strip().strip('"').strip("'")

    if source.isdigit():
        return int(source)

    return source


def resize_for_monitor(frame):
    """Reduce large frames while preserving their aspect ratio."""

    height, width = frame.shape[:2]
    scale = min(
        MAX_INFERENCE_SIDE / width,
        MAX_INFERENCE_SIDE / height,
        1.0,
    )

    if scale >= 1.0:
        return frame

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR,
    )


def load_guard_classifier():
    """Load the trained MobileNetV3 guard classifier."""

    checkpoint = torch.load(
        GUARD_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    classes = checkpoint["classes"]

    if "open" not in classes or "closed" not in classes:
        raise ValueError(
            "Guard model must contain 'open' and 'closed' classes. "
            f"Found: {classes}"
        )

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        len(classes),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, classes


def get_guard_open_probability(frame, model, classes):
    """Classify one frame using the same crop and transform as training."""

    height, width = frame.shape[:2]

    # The guard model was trained on a 16:9 camera view.
    if abs((width / height) - (16 / 9)) > 0.03:
        return None

    # Match prepare_guard_frames.py.
    scale = min(640 / width, 640 / height, 1.0)

    if scale < 1:
        frame = cv2.resize(
            frame,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_LINEAR,
        )

    if frame.shape[0] < 360 or frame.shape[1] < 320:
        return None

    # Match crop_guard_frames.py.
    crop = frame[30:360, 0:320]

    if crop.size == 0:
        return None

    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_crop)
    image_tensor = GUARD_TRANSFORM(image).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]

    open_index = classes.index("open")
    return float(probabilities[open_index])


def classify_video_guard(camera, model, classes):
    """Classify five evenly spaced video frames."""

    total_frames = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        return None, None, 0

    scores = []

    for fraction in (0.10, 0.30, 0.50, 0.70, 0.90):
        frame_index = min(
            total_frames - 1,
            int(total_frames * fraction),
        )

        camera.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = camera.read()

        if not success:
            continue

        score = get_guard_open_probability(frame, model, classes)

        if score is not None:
            scores.append(score)

    # Start normal playback from the beginning.
    camera.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if not scores:
        return None, None, 0

    open_votes = sum(score >= 0.5 for score in scores)
    average_open_score = sum(scores) / len(scores)

    state = (
        "OPEN"
        if open_votes > len(scores) / 2
        else "CLOSED"
    )

    return state, average_open_score, len(scores)


def draw_guard_status(frame, state, open_score):
    """Draw guard status at the upper right of the video."""

    if state == "OPEN":
        text_color = (0, 0, 255)  # Red in OpenCV's BGR format.
    else:
        text_color = (0, 180, 0)  # Green in OpenCV's BGR format.

    text = f"GUARD: {state} ({open_score:.2f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    padding = 12

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    frame_height, frame_width = frame.shape[:2]
    x = max(10, frame_width - text_width - (padding * 2) - 10)
    y = 15

    box_width = text_width + (padding * 2)
    box_height = text_height + baseline + (padding * 2)

    box_right = min(frame_width - 1, x + box_width)
    box_bottom = min(frame_height - 1, y + box_height)

    cv2.rectangle(
        frame,
        (x, y),
        (box_right, box_bottom),
        (30, 30, 30),
        cv2.FILLED,
    )

    cv2.putText(
        frame,
        text,
        (x + padding, y + padding + text_height),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_zones(frame, zones):
    """Draw saved database zones on the video."""

    height, width = frame.shape[:2]

    for zone in zones:
        polygon = zone["polygon"]

        points = [
            (
                int(float(point["x"]) * width),
                int(float(point["y"]) * height),
            )
            for point in polygon
        ]

        points_array = np.array(points, dtype=np.int32)
        zone_type = zone["zone_type"]

        if zone_type == "Restricted":
            color = (0, 0, 255)
        elif zone_type == "Danger":
            color = (0, 165, 255)
        else:
            color = (255, 255, 0)

        cv2.polylines(
            frame,
            [points_array],
            True,
            color,
            2,
        )

        label_x, label_y = points[0]

        cv2.putText(
            frame,
            zone_type,
            (label_x, max(20, label_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )


def get_wrist_points(frame, pose_model, confidence_threshold=0.5):
    result = pose_model(frame, verbose=False)[0]
    keypoints = result.keypoints

    if keypoints is None or keypoints.conf is None:
        return []

    points = keypoints.xy.cpu().numpy()
    confidences = keypoints.conf.cpu().numpy()
    wrists = []

    for person_points, person_confidences in zip(points, confidences):
        for index in (9, 10):
            x, y = person_points[index]
            confidence = float(person_confidences[index])

            if confidence >= confidence_threshold and (x > 0 or y > 0):
                wrists.append((float(x), float(y), confidence))

    return wrists


def draw_selected(frame, word, zones, detections, violations):
    """Draw only the warning chosen on the monitoring page."""
    view = frame.copy()

    if word in ("hand", "restricted", "zone"):
        draw_zones(view, zones)

    if word in ("helmet", "vest"):
        for detection in detections:
            name = detection["class_name"].lower()
            if name.startswith("no") and word in name:
                box = detection["bbox"]
                cv2.rectangle(
                    view,
                    (int(box["x1"]), int(box["y1"])),
                    (int(box["x2"]), int(box["y2"])),
                    (0, 0, 255),
                    2,
                )

    names = sorted({item["violation_type"] for item in violations})
    matches = [name for name in names if word in name.lower()]

    for index, name in enumerate(matches):
        cv2.putText(view, "WARNING: " + name, (20, 40 + index * 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return view


def main(camera_id=None, on_frame=None, stop_event=None, get_filter=None):
    print("\n======================================")
    print(" AI WORKPLACE SAFETY MONITORING SYSTEM")
    print("======================================")
    print("PyTorch CUDA available:", torch.cuda.is_available())
    print("Large frames will be reduced to a maximum side of 640 pixels.")

    service = MonitorService(cooldown_seconds=30)

    # Load cameras from MySQL.
    cameras = service.get_cameras()

    if not cameras:
        print("No cameras registered in database.")
        return

    print("\nAvailable cameras:")

    for camera_info in cameras:
        print(
            f'{camera_info["camera_id"]}: '
            f'{camera_info["camera_name"]} '
            f'({camera_info["source_url"]})'
        )

    try:
        selected_id = camera_id if camera_id is not None else int(input("\nEnter Camera ID to monitor: "))
    except ValueError:
        print("Invalid camera ID.")
        return

    camera_info = next(
        (
            item for item in cameras
            if item["camera_id"] == selected_id
        ),
        None,
    )

    if camera_info is None:
        print("Camera not found.")
        return

    # Zones are optional.
    zones = service.get_zones(selected_id)

    print("\n========== LOADED ZONES ==========")

    if zones:
        for zone in zones:
            print("Zone ID:", zone["zone_id"])
            print("Zone Type:", zone["zone_type"])
            print("Polygon:", zone["polygon"])
    else:
        print("No saved zones; zone-entry and wrist checks are disabled.")

    if not os.path.isfile(PPE_MODEL_PATH):
        print("ERROR: PPE model was not found:", PPE_MODEL_PATH)
        return

    print("\nLoading YOLO model:", PPE_MODEL_PATH)

    processor = VideoProcessor(
        confidence=0.40,
        model_path=PPE_MODEL_PATH,
        tracker_path=WORKER_TRACKER_CONFIG,
    )

    ppe_enabled = processor.supports_ppe_detection
    # Use the construction model's explicit missing-PPE classes when present.
    # This matches the setup that previously avoided false No Helmet alerts.
    explicit_ppe_violations = processor.supports_explicit_ppe_violations
    required_ppe = processor.supported_ppe_items

    if not ppe_enabled:
        print(
            "WARNING: The selected model does not contain the required "
            "person, helmet, and vest classes."
        )
        print("PPE checks are disabled.")
    elif explicit_ppe_violations:
        print(
            "PPE checks use the model's explicit no-helmet, no-vest, "
            "no-gloves, no-boots, and no-goggle classes."
        )
    else:
        print(
            "PPE checks use positive detections for: "
            + ", ".join(required_ppe)
            + "."
        )

    pose_model = None

    if zones and os.path.isfile(POSE_MODEL_PATH):
        try:
            print("Loading pose model:", POSE_MODEL_PATH)
            pose_model = YOLO(POSE_MODEL_PATH)
        except Exception as error:
            print("WARNING: Pose model could not be loaded:", error)
            print("Wrist checks are disabled.")

    guard_model = None
    guard_classes = None
    guard_enabled = selected_id in GUARD_CAMERA_IDS

    if not guard_enabled:
        print(
            f"Guard checks disabled for camera {selected_id}. "
            "Set GUARD_CAMERA_IDS to this camera ID to enable them."
        )
    elif os.path.isfile(GUARD_MODEL_PATH):
        try:
            print("Loading guard classifier:", GUARD_MODEL_PATH)
            guard_model, guard_classes = load_guard_classifier()
        except Exception as error:
            print("WARNING: Guard classifier could not be loaded:", error)
            print("Guard checks are disabled.")
    else:
        print(
            "WARNING: Guard classifier not found at "
            f"{GUARD_MODEL_PATH}; guard checks are disabled."
        )

    # Open selected camera or video.
    source = get_camera_source(camera_info["source_url"])
    source_is_file = isinstance(source, str) and os.path.isfile(source)
    service.record_once_per_source = source_is_file
    camera = cv2.VideoCapture(source)

    if not camera.isOpened():
        print("ERROR: Unable to open selected camera or video.")
        return

    guard_scores = deque(maxlen=5)
    last_guard_check = 0.0
    last_guard_state = None
    guard_state = None
    average_open_score = None
    guard_format_warning_shown = False
    # A prerecorded clip produces at most one Guard Open database record.
    guard_open_recorded = False

    # Preclassify video files using the same five positions as evaluation.
    if guard_model is not None and source_is_file:
        print("Classifying five evenly spaced frames from this video...")

        (
            guard_state,
            average_open_score,
            samples_used,
        ) = classify_video_guard(
            camera,
            guard_model,
            guard_classes,
        )

        if guard_state is None:
            print(
                "Guard state could not be determined. "
                "Check that the video is 16:9 and at least 640x360."
            )
        else:
            print(
                f"Machine guard: {guard_state} "
                f"(open score: {average_open_score:.3f}, "
                f"samples: {samples_used})"
            )
            last_guard_state = guard_state

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    print("\nCamera connected:", camera_info["camera_name"])
    print("Monitoring started.")

    if source_is_file and guard_model is not None:
        print("Guard state is based on five evenly spaced video frames.")
    if source_is_file:
        print(
            "Recorded-video mode: ByteTrack follows each worker; "
            "each track ID and violation is saved once per clip."
        )
    elif guard_model is not None:
        print("Live guard checks run approximately twice per second.")

    print("Press Q to stop monitoring.")

    last_violation_signature = None
    last_saved = {}  # violation type -> time it was last saved
    try:
        while stop_event is None or not stop_event.is_set():
            success, original_frame = camera.read()

            if not success:
                if source_is_file:
                    print("Video ended.")
                else:
                    print("Unable to read camera frame.")
                break

            # Use a smaller frame for YOLO and display.
            frame = resize_for_monitor(original_frame)
            height, width = frame.shape[:2]

            # Step 1: Detect objects.
            clean_frame = frame.copy()
            annotated_frame, detections = processor.process_frame(frame)

            # Step 2: Draw person foot positions.
            people = [
                detection
                for detection in detections
                if detection["class_name"].lower() == "person"
            ]

            for detection in people:
                bbox = detection["bbox"]
                foot_x = int((bbox["x1"] + bbox["x2"]) / 2)
                foot_y = int(bbox["y2"])

                cv2.circle(
                    annotated_frame,
                    (foot_x, foot_y),
                    6,
                    (255, 0, 255),
                    -1,
                )

                if VERBOSE_FRAME_LOGS:
                    print("Person foot position:", foot_x, foot_y)

            if VERBOSE_FRAME_LOGS:
                print("People detected:", len(people))

            # Step 3: Evaluate zone and PPE violations.
            violations = []

            if zones:
                violations.extend(
                    evaluate_zone_violations(
                        detections,
                        zones,
                        width,
                        height,
                    )
                )

            if ppe_enabled:
                violations.extend(
                    evaluate_ppe_violations(
                        detections,
                        required=required_ppe,
                        explicit_negative_classes=explicit_ppe_violations,
                    )
                )

            if pose_model is not None and zones:
                wrists = get_wrist_points(frame, pose_model)

                violations.extend(
                    evaluate_wrist_violations(
                        wrists,
                        zones,
                        width,
                        height,
                    )
                )

                for x, y, _ in wrists:
                    cv2.circle(
                        annotated_frame,
                        (int(x), int(y)),
                        5,
                        (0, 255, 255),
                        -1,
                    )

            # Live cameras use a rolling five-sample guard vote.
            if guard_model is not None and not source_is_file:
                now = time.monotonic()

                if now - last_guard_check >= 0.5:
                    last_guard_check = now

                    open_probability = get_guard_open_probability(
                        frame,
                        guard_model,
                        guard_classes,
                    )

                    if open_probability is None:
                        if not guard_format_warning_shown:
                            print(
                                "Guard classifier skipped: it expects a "
                                "16:9 view at least 640x360, similar to its "
                                "factory training footage."
                            )
                            guard_format_warning_shown = True
                    else:
                        guard_scores.append(open_probability)

                if len(guard_scores) == 5:
                    open_votes = sum(
                        score >= 0.5 for score in guard_scores
                    )
                    average_open_score = (
                        sum(guard_scores) / len(guard_scores)
                    )

                    if open_votes >= 3:
                        guard_state = "OPEN"
                    else:
                        guard_state = "CLOSED"

                    if guard_state != last_guard_state:
                        print(
                            f"Machine guard: {guard_state} "
                            f"(open score: {average_open_score:.3f})"
                        )
                        last_guard_state = guard_state

            # Add Guard Open only until the first successful database save.
            if (
                source_is_file
                and guard_state == "OPEN"
                and average_open_score is not None
                and not guard_open_recorded
            ):
                violations.append({
                    "violation_type": "Guard Open",
                    "object": "machine_guard",
                    "confidence": round(average_open_score, 3),
                })

            # Live cameras: report Guard Open while the guard vote says OPEN.
            # The repeat wait below stops it being saved again at once.
            if (
                not source_is_file
                and guard_state == "OPEN"
                and average_open_score is not None
            ):
                violations.append({
                    "violation_type": "Guard Open",
                    "object": "machine_guard",
                    "confidence": round(average_open_score, 3),
                })

            # Print violation changes only, to reduce terminal overhead.
            violation_signature = tuple(sorted({
                item["violation_type"]
                for item in violations
            }))

            if violation_signature != last_violation_signature:
                if violation_signature:
                    print("Detected violations:", list(violation_signature))
                else:
                    print("No violations detected.")

                last_violation_signature = violation_signature

            # Step 4: Draw zones.
            draw_zones(annotated_frame, zones)

            # Step 5: Draw and record violations.
            if violations:
                warning_types = sorted({
                    item["violation_type"]
                    for item in violations
                })
                for index, violation_type in enumerate(warning_types):
                    cv2.putText(
                        annotated_frame,
                        "WARNING: " + violation_type,
                        (20, 40 + index * 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )

                for violation in violations:
                    track_id = violation.get("track_id")
                    if (
                        track_id is None
                        and violation["violation_type"]
                        not in {"Guard Open", "Hand In Danger Zone"}
                    ):
                        continue

                    saved_at = last_saved.get(violation["violation_type"])
                    if (
                        saved_at is not None
                        and time.monotonic() - saved_at < REPEAT_WAIT_SECONDS
                    ):
                        continue

                    if service.should_record(
                        selected_id,
                        violation["violation_type"],
                        track_id,
                    ):
                        timestamp = datetime.now().strftime(
                            "%Y%m%d_%H%M%S_%f"
                        )
                        filename = f"camera_{selected_id}_{timestamp}.jpg"
                        snapshot_path = os.path.join(
                            SNAPSHOT_DIR,
                            filename,
                        )

                        cv2.imwrite(snapshot_path, annotated_frame)

                        try:
                            saved_violation = dict(violation)
                            # Keep tracker IDs internally for one-record-per-
                            # track deduplication, but do not show or save
                            # worker numbers in the violation records.
                            saved_violation["track_id"] = None
                            result = service.record_violation(
                                selected_id,
                                saved_violation,
                                snapshot_path,
                            )
                            service.mark_recorded(
                                selected_id, violation["violation_type"], track_id)
                            print("SUCCESS: VIOLATION SAVED", result)
                            send_alert(
                                violation["violation_type"],
                                camera_info["camera_name"],
                                snapshot_path,
                            )
                            last_saved[violation["violation_type"]] = time.monotonic()

                            if violation["violation_type"] == "Guard Open":
                                guard_open_recorded = True
                        except Exception as error:
                            print("DATABASE ERROR:", error)

            # Draw guard status at the upper right.
            if (
                guard_state is not None
                and average_open_score is not None
            ):
                draw_guard_status(
                    annotated_frame,
                    guard_state,
                    average_open_score,
                )

            # Step 6: Display monitoring window.
            if on_frame is not None:
                word = get_filter() if get_filter else ""
                if word:
                    on_frame(draw_selected(
                        clean_frame, word, zones, detections, violations))
                else:
                    on_frame(annotated_frame)
            else:
                cv2.imshow("AI Workplace Safety Monitoring", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        if on_frame is None:
            cv2.destroyAllWindows()

        print("\nMonitoring stopped.")
        print("Camera resources released.")


if __name__ == "__main__":
    main()