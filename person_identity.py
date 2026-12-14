"""Anonymous person IDs for one camera or recorded video.

The matcher uses body clothing appearance and movement between nearby frames.
It does not identify people by their faces or names. IDs are temporary and may
still change after a long occlusion or when people cross closely together.
"""

import math
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    from torchvision import models
except Exception:  # Keep color-based matching if PyTorch/Torchvision fail.
    torch = None
    models = None

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # Use the built-in greedy matcher when SciPy is unavailable.
    linear_sum_assignment = None


def _box_values(detection):
    box = detection["bbox"]
    return (
        float(box["x1"]),
        float(box["y1"]),
        float(box["x2"]),
        float(box["y2"]),
    )


def _intersection_over_union(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(
        0.0, first[3] - first[1]
    )
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _shift_box(box, dx, dy):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


class _BodyAppearanceModel:
    """Optional MobileNet body-clothing descriptor using locally cached weights."""

    def __init__(self):
        self.network = None
        if torch is None or models is None:
            return

        weights_file = (
            Path.home()
            / ".cache"
            / "torch"
            / "hub"
            / "checkpoints"
            / "mobilenet_v3_small-047dcff4.pth"
        )
        if not weights_file.is_file():
            return

        try:
            network = models.mobilenet_v3_small(weights=None)
            state = torch.load(
                weights_file,
                map_location="cpu",
                weights_only=True,
            )
            network.load_state_dict(state)
            network.classifier = torch.nn.Identity()
            network.eval()
            self.network = network
        except Exception:
            self.network = None

    @property
    def available(self):
        return self.network is not None

    def extract(self, frame, boxes):
        """Return one normalized, face-free clothing descriptor per box."""
        if not self.available or frame is None:
            return [None] * len(boxes)

        frame_height, frame_width = frame.shape[:2]
        crops = []
        valid_indices = []
        mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
        std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            box_width = max(1.0, x2 - x1)
            box_height = max(1.0, y2 - y1)

            # Use torso and legs only. The head and face are excluded.
            left = max(0, int(x1 + 0.12 * box_width))
            right = min(frame_width, int(x2 - 0.12 * box_width))
            top = max(0, int(y1 + 0.28 * box_height))
            bottom = min(frame_height, int(y1 + 0.94 * box_height))
            if right - left < 8 or bottom - top < 16:
                continue

            crop = frame[top:bottom, left:right]
            crop = cv2.resize(crop, (96, 160), interpolation=cv2.INTER_AREA)
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            crop = (crop - mean) / std
            crops.append(np.transpose(crop, (2, 0, 1)))
            valid_indices.append(index)

        descriptors = [None] * len(boxes)
        if not crops:
            return descriptors

        batch = torch.from_numpy(np.stack(crops)).float()
        with torch.inference_mode():
            vectors = self.network(batch)
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)

        for index, vector in zip(valid_indices, vectors.cpu().numpy()):
            descriptors[index] = vector.astype(np.float32)
        return descriptors


def _appearance_descriptor(frame, box, body_vector=None):
    """Build color and optional face-free body descriptors."""
    if frame is None:
        return None

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    left = max(0, int(x1 + 0.12 * box_width))
    right = min(width, int(x2 - 0.12 * box_width))
    top = max(0, int(y1 + 0.28 * box_height))
    bottom = min(height, int(y1 + 0.94 * box_height))

    color_histogram = None
    if right > left and bottom > top:
        crop = cv2.cvtColor(
            frame[top:bottom, left:right],
            cv2.COLOR_BGR2HSV,
        )
        color_histogram = cv2.calcHist(
            [crop], [0, 1, 2], None, [12, 6, 4], [0, 180, 0, 256, 0, 256]
        )
        cv2.normalize(
            color_histogram,
            color_histogram,
            alpha=1.0,
            norm_type=cv2.NORM_L1,
        )

    if color_histogram is None and body_vector is None:
        return None
    return {"color": color_histogram, "body": body_vector}


def _appearance_distances(previous, current):
    if previous is None or current is None:
        return None, None

    color_distance = None
    if previous.get("color") is not None and current.get("color") is not None:
        color_distance = float(
            cv2.compareHist(
                previous["color"],
                current["color"],
                cv2.HISTCMP_BHATTACHARYYA,
            )
        )

    body_distance = None
    if previous.get("body") is not None and current.get("body") is not None:
        similarity = float(np.dot(previous["body"], current["body"]))
        body_distance = max(0.0, min(1.0, 1.0 - similarity))

    return color_distance, body_distance


def _association_cost(worker, current_box, gap, current_appearance=None):
    """Compare a detection with one worker's predicted position and clothing."""
    previous_box = worker["bbox"]
    velocity_x, velocity_y = worker["velocity"]
    prediction_frames = min(gap, 12)
    predicted_box = _shift_box(
        previous_box,
        velocity_x * prediction_frames,
        velocity_y * prediction_frames,
    )
    overlap = _intersection_over_union(predicted_box, current_box)
    predicted_center = _center(predicted_box)
    current_center = _center(current_box)
    distance = math.hypot(
        current_center[0] - predicted_center[0],
        current_center[1] - predicted_center[1],
    )

    previous_area = max(
        1.0,
        (previous_box[2] - previous_box[0])
        * (previous_box[3] - previous_box[1]),
    )
    current_area = max(
        1.0,
        (current_box[2] - current_box[0])
        * (current_box[3] - current_box[1]),
    )
    normalized_distance = distance / max(
        math.sqrt(previous_area), math.sqrt(current_area)
    )

    color_distance, body_distance = _appearance_distances(
        worker.get("appearance"), current_appearance
    )
    visual_values = [
        (0.55, color_distance),
        (0.45, body_distance),
    ]
    visual_values = [item for item in visual_values if item[1] is not None]
    visual_distance = None
    if visual_values:
        weight_total = sum(weight for weight, _ in visual_values)
        visual_distance = sum(
            weight * value for weight, value in visual_values
        ) / weight_total

    # Reject a distant person when neither movement nor clothing supports a match.
    max_distance = 1.05 + min(gap, 12) * 0.09
    if (
        overlap < 0.03
        and normalized_distance > max_distance
        and (visual_distance is None or visual_distance > 0.32)
    ):
        return None

    size_change = abs(math.log(current_area / previous_area))
    cost = (
        0.48 * (1.0 - overlap)
        + 0.22 * min(normalized_distance, 4.0)
        + 0.05 * size_change
    )
    if visual_distance is not None:
        cost += 0.25 * visual_distance
    return cost


def _hungarian_fallback(cost_matrix):
    """Solve a rectangular minimum-cost assignment without SciPy."""
    row_count, column_count = cost_matrix.shape
    if row_count == 0:
        return []
    if row_count > column_count:
        raise ValueError("Assignment needs at least as many columns as rows")

    row_potential = [0.0] * (row_count + 1)
    column_potential = [0.0] * (column_count + 1)
    column_owner = [0] * (column_count + 1)
    previous_column = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        column_owner[0] = row
        current_column = 0
        minimum_values = [float("inf")] * (column_count + 1)
        used_columns = [False] * (column_count + 1)

        while True:
            used_columns[current_column] = True
            current_row = column_owner[current_column]
            delta = float("inf")
            next_column = 0

            for column in range(1, column_count + 1):
                if used_columns[column]:
                    continue
                reduced_cost = (
                    cost_matrix[current_row - 1, column - 1]
                    - row_potential[current_row]
                    - column_potential[column]
                )
                if reduced_cost < minimum_values[column]:
                    minimum_values[column] = reduced_cost
                    previous_column[column] = current_column
                if minimum_values[column] < delta:
                    delta = minimum_values[column]
                    next_column = column

            for column in range(column_count + 1):
                if used_columns[column]:
                    row_potential[column_owner[column]] += delta
                    column_potential[column] -= delta
                else:
                    minimum_values[column] -= delta

            current_column = next_column
            if column_owner[current_column] == 0:
                break

        while True:
            next_column = previous_column[current_column]
            column_owner[current_column] = column_owner[next_column]
            current_column = next_column
            if current_column == 0:
                break

    assignments = [-1] * row_count
    for column in range(1, column_count + 1):
        if column_owner[column] != 0:
            assignments[column_owner[column] - 1] = column - 1
    return assignments


class PersonIdentityMerger:
    """Assign temporary anonymous IDs by matching people across frames."""

    def __init__(self, max_gap_frames=120):
        self.max_gap_frames = max_gap_frames
        self.frame_number = 0
        self.next_worker_id = 1
        self.workers = {}
        self.body_model = _BodyAppearanceModel()
        if self.body_model.available:
            print("Worker matching: clothing appearance and movement")
        else:
            print("Worker matching: color appearance and movement")

    def update(self, detections, frame=None):
        """Attach a canonical track_id to each person detection in-place."""
        self.frame_number += 1
        people = [
            detection
            for detection in detections
            if detection["class_name"].strip().lower() == "person"
        ]
        boxes = [_box_values(person) for person in people]
        body_vectors = self.body_model.extract(frame, boxes)
        appearances = [
            _appearance_descriptor(frame, box, vector)
            for box, vector in zip(boxes, body_vectors)
        ]

        active_workers = {
            worker_id: worker
            for worker_id, worker in self.workers.items()
            if self.frame_number - worker["last_seen"] <= self.max_gap_frames
        }
        worker_ids = list(active_workers)
        costs = np.full((len(people), len(worker_ids)), 1_000_000.0)

        for person_index, current_box in enumerate(boxes):
            for worker_index, worker_id in enumerate(worker_ids):
                worker = active_workers[worker_id]
                gap = self.frame_number - worker["last_seen"]
                cost = _association_cost(
                    worker,
                    current_box,
                    gap,
                    appearances[person_index],
                )
                if cost is not None and cost <= 1.45:
                    costs[person_index, worker_index] = cost

        assignments = {}
        if people:
            # Add one dummy column per person. A dummy assignment means this
            # detection starts a new track instead of forcing a weak match.
            unmatched_cost = 1.45
            assignment_costs = np.full(
                (len(people), len(worker_ids) + len(people)),
                unmatched_cost,
                dtype=np.float64,
            )
            if worker_ids:
                assignment_costs[:, :len(worker_ids)] = np.where(
                    costs <= unmatched_cost,
                    costs,
                    1_000_000.0,
                )

            if linear_sum_assignment is not None:
                rows, columns = linear_sum_assignment(assignment_costs)
                matched_columns = zip(rows, columns)
            else:
                chosen_columns = _hungarian_fallback(assignment_costs)
                matched_columns = enumerate(chosen_columns)

            for row, column in matched_columns:
                if column < len(worker_ids) and costs[row, column] <= unmatched_cost:
                    assignments[int(row)] = worker_ids[int(column)]

        for person_index, person in enumerate(people):
            current_box = boxes[person_index]
            current_appearance = appearances[person_index]

            if person_index in assignments:
                worker_id = assignments[person_index]
                worker = self.workers[worker_id]
                old_center = _center(worker["bbox"])
                new_center = _center(current_box)
                gap = max(1, self.frame_number - worker["last_seen"])
                observed_velocity = (
                    (new_center[0] - old_center[0]) / gap,
                    (new_center[1] - old_center[1]) / gap,
                )
                old_velocity = worker["velocity"]
                velocity = (
                    0.65 * old_velocity[0] + 0.35 * observed_velocity[0],
                    0.65 * old_velocity[1] + 0.35 * observed_velocity[1],
                )
                previous_appearance = worker.get("appearance")
                if current_appearance is None:
                    appearance = previous_appearance
                elif previous_appearance is None:
                    appearance = current_appearance
                else:
                    old_color = previous_appearance.get("color")
                    new_color = current_appearance.get("color")
                    if old_color is None:
                        color = new_color
                    elif new_color is None:
                        color = old_color
                    else:
                        color = cv2.addWeighted(old_color, 0.8, new_color, 0.2, 0)

                    old_body = previous_appearance.get("body")
                    new_body = current_appearance.get("body")
                    if old_body is None:
                        body = new_body
                    elif new_body is None:
                        body = old_body
                    else:
                        body = 0.8 * old_body + 0.2 * new_body
                        norm = float(np.linalg.norm(body))
                        if norm > 0:
                            body = body / norm
                    appearance = {"color": color, "body": body}
            else:
                worker_id = self.next_worker_id
                self.next_worker_id += 1
                velocity = (0.0, 0.0)
                appearance = current_appearance

            person["track_id"] = worker_id
            self.workers[worker_id] = {
                "bbox": current_box,
                "last_seen": self.frame_number,
                "velocity": velocity,
                "appearance": appearance,
            }

        self.workers = {
            worker_id: worker
            for worker_id, worker in self.workers.items()
            if self.frame_number - worker["last_seen"] <= self.max_gap_frames
        }
        return people
