import cv2
import numpy as np


BOUNDARY_TOLERANCE = 18


def overlap_fraction(inner, outer):
    """Return the fraction of inner covered by outer."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inner_area = max(
        1,
        (inner[2] - inner[0]) * (inner[3] - inner[1]),
    )

    return intersection / inner_area


def body_regions(person):
    """Return approximate body areas where PPE should appear."""
    x1, y1, x2, y2 = person
    height = y2 - y1
    width = x2 - x1

    return {
        "helmet": (
            x1 - 0.30 * width,
            y1 - 0.18 * height,
            x2 + 0.30 * width,
            y1 + 0.45 * height,
        ),
        "goggles": (
            x1 - 0.15 * width,
            y1 - 0.03 * height,
            x2 + 0.15 * width,
            y1 + 0.35 * height,
        ),
        "vest": (
            x1 - 0.10 * width,
            y1 + 0.18 * height,
            x2 + 0.10 * width,
            y1 + 0.72 * height,
        ),
        "apron": (
            x1 - 0.10 * width,
            y1 + 0.28 * height,
            x2 + 0.10 * width,
            y1 + 0.85 * height,
        ),
        "gloves": (
            x1 - 0.25 * width,
            y1 + 0.25 * height,
            x2 + 0.25 * width,
            y1 + 0.85 * height,
        ),
        "boots": (
            x1 - 0.15 * width,
            y1 + 0.68 * height,
            x2 + 0.15 * width,
            y2 + 0.05 * height,
        ),
    }


def ppe_matches_region(item_box, region):
    """Check whether a detected PPE box is near its expected body area."""
    center_x = (item_box[0] + item_box[2]) / 2
    center_y = (item_box[1] + item_box[3]) / 2

    region_x1, region_y1, region_x2, region_y2 = region

    center_inside = (
        region_x1 <= center_x <= region_x2
        and region_y1 <= center_y <= region_y2
    )

    # Also accept partial overlap, since PPE boxes can be small or imprecise.
    item_overlap = overlap_fraction(item_box, region)

    return center_inside or item_overlap >= 0.25


def missing_ppe(person, ppe_items, required=("helmet", "vest")):
    """Return required PPE items not matched to this person."""
    regions = body_regions(person)
    found = set()

    for name, item_box in ppe_items:
        if name in regions and ppe_matches_region(
            item_box,
            regions[name],
        ):
            found.add(name)

    return [
        item
        for item in required
        if item not in found
    ]


def evaluate_ppe_violations(
    detections,
    required=("helmet", "vest"),
    explicit_negative_classes=False,
):
    """Find missing-PPE violations using explicit or positive detections."""

    if explicit_negative_classes:
        negative_class_names = {
            "no_helmet": "No Helmet",
            "no_vest": "No Vest",
            "no_gloves": "No Gloves",
            "no_boots": "No Boots",
            "no_goggle": "No Goggles",
            "no_goggles": "No Goggles",
        }
        people = [
            detection
            for detection in detections
            if detection["class_name"].strip().lower() == "person"
        ]
        violations_by_person = {}

        positive_aliases = {
            "safety-vest": "vest",
            "glove": "gloves",
            "shoe": "boots",
            "shoes": "boots",
            "glasses": "goggles",
        }

        positive_items = []
        for candidate in detections:
            candidate_name = candidate["class_name"].strip().lower()
            candidate_name = positive_aliases.get(
                candidate_name,
                candidate_name,
            )
            if candidate_name in {
                "helmet",
                "vest",
                "gloves",
                "boots",
                "goggles",
            }:
                candidate_box = candidate["bbox"]
                positive_items.append((
                    candidate_name,
                    (
                        float(candidate_box["x1"]),
                        float(candidate_box["y1"]),
                        float(candidate_box["x2"]),
                        float(candidate_box["y2"]),
                    ),
                ))

        negative_to_positive = {
            "No Helmet": {"helmet"},
            "No Vest": {"vest"},
            "No Gloves": {"gloves"},
            "No Boots": {"boots"},
            "No Goggles": {"goggles"},
        }

        for detection in detections:
            class_name = detection["class_name"].strip().lower()
            violation_name = negative_class_names.get(class_name)

            if not violation_name:
                continue

            required_positive = negative_to_positive.get(
                violation_name,
                set(),
            )

            if not required_positive:
                continue

            # Associate a missing-PPE box with the matching body area, not
            # simply the smallest person box that contains its center. This
            # matters when workers overlap in a crowded frame.
            positive_name = next(iter(required_positive))
            violation_box = detection["bbox"]
            violation_coordinates = (
                float(violation_box["x1"]),
                float(violation_box["y1"]),
                float(violation_box["x2"]),
                float(violation_box["y2"]),
            )
            center_x = (
                violation_coordinates[0] + violation_coordinates[2]
            ) / 2
            center_y = (
                violation_coordinates[1] + violation_coordinates[3]
            ) / 2

            matching_people = []
            for candidate_person in people:
                candidate_box = candidate_person["bbox"]
                candidate_coordinates = (
                    float(candidate_box["x1"]),
                    float(candidate_box["y1"]),
                    float(candidate_box["x2"]),
                    float(candidate_box["y2"]),
                )
                candidate_regions = body_regions(candidate_coordinates)
                target_region = candidate_regions[positive_name]
                if not (
                    ppe_matches_region(
                        violation_coordinates,
                        target_region,
                    )
                    or overlap_fraction(
                        violation_coordinates,
                        candidate_coordinates,
                    ) >= 0.10
                ):
                    continue

                region_center_x = (target_region[0] + target_region[2]) / 2
                region_center_y = (target_region[1] + target_region[3]) / 2
                region_width = max(1.0, target_region[2] - target_region[0])
                region_height = max(1.0, target_region[3] - target_region[1])
                distance = (
                    ((center_x - region_center_x) / region_width) ** 2
                    + ((center_y - region_center_y) / region_height) ** 2
                )
                matching_people.append((distance, candidate_person))

            if not matching_people:
                continue

            # Pick the worker whose relevant body area is closest to the
            # missing-PPE detection, rather than whichever box is smallest.
            matching_people.sort(key=lambda item: item[0])
            person = matching_people[0][1]
            track_id = person.get("track_id")

            person_box = person["bbox"]
            person_coordinates = (
                float(person_box["x1"]),
                float(person_box["y1"]),
                float(person_box["x2"]),
                float(person_box["y2"]),
            )
            regions = body_regions(person_coordinates)

            # Do not call this item missing if a positive PPE box is located
            # in this worker's matching body area.
            positive_found = False
            for item_name, item_box in positive_items:
                if item_name != positive_name:
                    continue

                # If the model marks the same image area as both "helmet"
                # and "no_helmet", treat the positive helmet detection as
                # stronger evidence. This directly handles overlapping
                # worker boxes where person-to-head association is uncertain.
                overlaps_negative_box = (
                    overlap_fraction(item_box, violation_coordinates) >= 0.20
                )
                matches_person_region = ppe_matches_region(
                    item_box,
                    regions[positive_name],
                )
                if overlaps_negative_box or matches_person_region:
                    positive_found = True
                    break
            if positive_found:
                continue

            # Avoid duplicate warnings for the same worker and PPE type
            # within one frame.
            person_identity = (
                track_id if track_id is not None else id(person)
            )
            key = (person_identity, violation_name)
            if key in violations_by_person:
                continue

            confidence = float(detection["confidence"])
            violations_by_person[key] = {
                "violation_type": violation_name,
                "object": class_name,
                "confidence": confidence,
                "track_id": track_id,
            }

        return list(violations_by_person.values())

    """For older models, infer missing helmet/vest from absent PPE boxes."""
    aliases = {
        "safety-vest": "vest",
        "glasses": "goggles",
        "shoes": "boots",
        "shoe": "boots",
    }
    ppe_names = {
        "helmet",
        "vest",
        "gloves",
        "apron",
        "boots",
        "goggles",
    }
    people = []
    ppe_items = []

    for detection in detections:
        raw_name = detection["class_name"].strip().lower()
        name = aliases.get(raw_name, raw_name)
        box = detection["bbox"]

        if name == "person":
            people.append(detection)
        elif name in ppe_names:
            item_box = (
                float(box["x1"]),
                float(box["y1"]),
                float(box["x2"]),
                float(box["y2"]),
            )
            ppe_items.append((name, item_box))

    violations = []

    for person in people:
        box = person["bbox"]
        person_box = (
            float(box["x1"]),
            float(box["y1"]),
            float(box["x2"]),
            float(box["y2"]),
        )

        person_items = []

        for name, item_box in ppe_items:
            center_x = (item_box[0] + item_box[2]) / 2
            center_y = (item_box[1] + item_box[3]) / 2

            # Keep detections close to this person. The body-region check
            # below decides whether they are near the head, torso, etc.
            expanded_x = (person_box[2] - person_box[0]) * 0.15
            expanded_y = (person_box[3] - person_box[1]) * 0.08

            if (
                person_box[0] - expanded_x
                <= center_x
                <= person_box[2] + expanded_x
                and person_box[1] - expanded_y
                <= center_y
                <= person_box[3] + expanded_y
            ):
                person_items.append((name, item_box))

        for item in missing_ppe(
            person_box,
            person_items,
            required,
        ):
            violations.append({
                "violation_type": "No " + item.capitalize(),
                "object": "person",
                "confidence": person["confidence"],
                "track_id": person.get("track_id"),
            })

    return violations


def in_zone(point, polygon):
    if polygon and isinstance(polygon[0], dict):
        raise ValueError(
            "Use point_in_polygon for normalized zone dictionaries"
        )

    return cv2.pointPolygonTest(
        np.array(polygon, np.int32),
        (float(point[0]), float(point[1])),
        False,
    ) >= 0


def foot_point(person):
    return (
        (person[0] + person[2]) / 2,
        person[3],
    )


def bbox(polygon):
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]

    return (
        min(xs),
        min(ys),
        max(xs),
        max(ys),
    )


def machine_active(previous_gray, gray, roi, thresh=25, ratio=0.02):
    x1, y1, x2, y2 = roi

    diff = cv2.absdiff(
        previous_gray[y1:y2, x1:x2],
        gray[y1:y2, x1:x2],
    )

    return float((diff > thresh).mean()) > ratio


class ViolationGate:
    def __init__(self, frames_needed=5, cooldown=30):
        self.need = frames_needed
        self.cool = cooldown
        self.count = {}
        self.last = {}

    def tick(self, active_keys, now):
        for key in list(self.count):
            if key not in active_keys:
                self.count[key] = 0

        confirmed = []

        for key in active_keys:
            self.count[key] = self.count.get(key, 0) + 1

            if (
                self.count[key] >= self.need
                and now - self.last.get(key, 0) >= self.cool
            ):
                self.last[key] = now
                confirmed.append(key)

        return confirmed


def point_in_polygon(
    point,
    polygon,
    image_width=960,
    image_height=540,
    tolerance=BOUNDARY_TOLERANCE,
):
    """Check whether a point is inside or close to a zone boundary."""
    if len(polygon) < 3:
        return False

    pixel_points = []

    for vertex in polygon:
        x = float(vertex["x"]) * image_width
        y = float(vertex["y"]) * image_height
        pixel_points.append([x, y])

    contour = np.array(
        pixel_points,
        dtype=np.float32,
    ).reshape((-1, 1, 2))

    px, py = point

    point_is_normalized = all(
        0 <= value <= 1
        for value in point
    )
    polygon_is_normalized = all(
        0 <= float(value) <= 1
        for vertex in polygon
        for value in (vertex.get("x"), vertex.get("y"))
    )

    if point_is_normalized and polygon_is_normalized:
        px *= image_width
        py *= image_height

    distance = cv2.pointPolygonTest(
        contour,
        (float(px), float(py)),
        True,
    )

    return distance >= -tolerance


def evaluate_zone_violations(
    detections,
    zones,
    image_width,
    image_height,
):
    """Detect people entering Restricted zones."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid image dimensions.")

    violations = []

    for detection in detections:
        if detection["class_name"] != "person":
            continue

        box = detection["bbox"]
        foot_x = (box["x1"] + box["x2"]) / 2
        foot_y = box["y2"]

        for zone in zones:
            zone_type = zone["zone_type"]

            if zone_type != "Restricted":
                continue

            if point_in_polygon(
                (foot_x, foot_y),
                zone["polygon"],
                image_width,
                image_height,
            ):
                violations.append({
                    "violation_type": "Restricted Zone Entry",
                    "zone_type": zone_type,
                    "object": "person",
                    "confidence": detection["confidence"],
                    "track_id": detection.get("track_id"),
                    "position": {
                        "x": round(foot_x / image_width, 4),
                        "y": round(foot_y / image_height, 4),
                    },
                })

    return violations


def evaluate_wrist_violations(
    wrist_points,
    zones,
    image_width,
    image_height,
):
    """Detect wrists entering Danger zones."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid image dimensions.")

    violations = []

    for x, y, confidence in wrist_points:
        for zone in zones:
            if zone["zone_type"] != "Danger":
                continue

            if point_in_polygon(
                (x, y),
                zone["polygon"],
                image_width,
                image_height,
            ):
                violations.append({
                    "violation_type": "Hand In Danger Zone",
                    "zone_type": "Danger",
                    "object": "wrist",
                    "confidence": confidence,
                    "position": {
                        "x": round(x / image_width, 4),
                        "y": round(y / image_height, 4),
                    },
                })
                break

    return violations
