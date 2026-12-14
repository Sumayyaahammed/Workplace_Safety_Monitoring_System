import cv2

from detector import SafetyDetector


class VideoProcessor:
    """Run one YOLO tracking pass per frame and return PPE detections."""

    PERSON_MIN_CONFIDENCE = 0.25
    INFERENCE_CONFIDENCE = 0.15

    def __init__(
        self,
        confidence=0.40,
        model_path="yolov8n.pt",
        tracker_path="models/workplace_botsort_person.yaml",
    ):
        self.detector = SafetyDetector(
            model_path=model_path,
            confidence=confidence,
        )
        self.tracker_path = tracker_path
        self.raw_to_worker_id = {}
        self.next_worker_id = 1

        tracker_name = str(self.tracker_path).lower()
        if "bytetrack" in tracker_name:
            tracker_name = "ByteTrack"
        elif "botsort" in tracker_name:
            tracker_name = "BoT-SORT with appearance matching"
        else:
            tracker_name = "custom tracker"

        print(
            "Worker tracker: single-pass " + tracker_name,
            "(" + str(self.tracker_path) + ")",
        )

    @staticmethod
    def normalize_class_name(name):
        """Convert dataset class names to the names used by this project."""
        name = str(name).strip().lower()
        aliases = {"safety-vest": "vest"}
        return aliases.get(name, name)

    @property
    def supports_ppe_detection(self):
        names = self.detector.model.names
        if isinstance(names, dict):
            names = names.values()
        normalized_names = {
            self.normalize_class_name(name) for name in names
        }
        return {"person", "helmet", "vest"}.issubset(normalized_names)

    @property
    def supports_explicit_ppe_violations(self):
        """Whether the model has learned explicit missing-PPE classes."""
        names = self.detector.model.names
        if isinstance(names, dict):
            names = names.values()
        normalized_names = {
            self.normalize_class_name(name) for name in names
        }
        return {
            "no_helmet",
            "no_vest",
            "no_gloves",
            "no_boots",
            "no_goggle",
        }.issubset(normalized_names)

    @property
    def supported_ppe_items(self):
        """Return positive PPE classes available in the selected model."""
        names = self.detector.model.names
        if isinstance(names, dict):
            names = names.values()

        normalized_names = {
            self.normalize_class_name(name)
            for name in names
        }
        aliases = {
            "safety-vest": "vest",
            "glasses": "goggles",
            "shoes": "boots",
            "shoe": "boots",
        }
        available = {aliases.get(name, name) for name in normalized_names}
        desired_order = ("helmet", "vest", "gloves", "boots", "goggles")
        return tuple(
            name for name in desired_order
            if name in available
        )

    def _display_worker_id(self, raw_id):
        """Use compact worker labels while retaining tracker identity."""
        raw_id = int(raw_id)
        if raw_id not in self.raw_to_worker_id:
            self.raw_to_worker_id[raw_id] = self.next_worker_id
            self.next_worker_id += 1
        return self.raw_to_worker_id[raw_id]

    def process_frame(self, frame):
        """Detect and track all objects with a single model call."""
        result = self.detector.model.track(
            frame,
            conf=self.INFERENCE_CONFIDENCE,
            tracker=self.tracker_path,
            persist=True,
            verbose=False,
        )[0]

        annotated_frame = frame.copy()
        detections = []
        names = self.detector.model.names
        track_ids = result.boxes.id

        for index, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            class_name = self.normalize_class_name(names[class_id])
            confidence = float(box.conf[0])

            if class_name == "person":
                if confidence < self.PERSON_MIN_CONFIDENCE:
                    continue
            else:
                minimum_confidence = (
                    0.25
                    if class_name == "helmet"
                    else self.detector.confidence
                )
                if confidence < minimum_confidence:
                    continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detection = {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence, 3),
                "bbox": {
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                },
            }

            if class_name == "person":
                raw_track_id = (
                    int(track_ids[index].item())
                    if track_ids is not None
                    else None
                )
                detection["track_id"] = (
                    self._display_worker_id(raw_track_id)
                    if raw_track_id is not None
                    else None
                )

            detections.append(detection)

            left, top, right, bottom = map(
                int,
                (x1, y1, x2, y2),
            )
            color = (
                (255, 120, 0)
                if class_name == "person"
                else (0, 0, 255)
                if class_name.startswith("no_")
                else (0, 190, 0)
            )
            cv2.rectangle(
                annotated_frame,
                (left, top),
                (right, bottom),
                color,
                2,
            )
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (left, max(18, top - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated_frame, detections