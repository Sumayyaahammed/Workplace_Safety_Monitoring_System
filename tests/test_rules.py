
import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rules import (
    point_in_polygon,
    evaluate_zone_violations,
    evaluate_ppe_violations,
    evaluate_wrist_violations,
    missing_ppe,
    ViolationGate,
)


class TestSafetyRules(unittest.TestCase):

    def setUp(self):
        self.zone = {
            "zone_type": "Restricted",
            "polygon": [
                {"x": 0.2, "y": 0.2},
                {"x": 0.8, "y": 0.2},
                {"x": 0.8, "y": 0.8},
                {"x": 0.2, "y": 0.8}
            ]
        }

    def test_point_inside_polygon(self):
        self.assertTrue(
            point_in_polygon((0.5, 0.5), self.zone["polygon"])
        )

    def test_point_outside_polygon(self):
        self.assertFalse(
            point_in_polygon((0.1, 0.1), self.zone["polygon"])
        )

    def test_person_inside_restricted_zone(self):
        detections = [{
            "class_name": "person",
            "confidence": 0.95,
            "bbox": {
                "x1": 400,
                "y1": 400,
                "x2": 600,
                "y2": 600
            }
        }]

        violations = evaluate_zone_violations(
            detections,
            [self.zone],
            1000,
            1000
        )

        self.assertEqual(len(violations), 1)
        self.assertEqual(
            violations[0]["violation_type"],
            "Restricted Zone Entry"
        )

    def test_person_outside_restricted_zone(self):
        detections = [{
            "class_name": "person",
            "confidence": 0.95,
            "bbox": {
                "x1": 50,
                "y1": 50,
                "x2": 100,
                "y2": 100
            }
        }]

        violations = evaluate_zone_violations(
            detections,
            [self.zone],
            1000,
            1000
        )

        self.assertEqual(len(violations), 0)

    def test_non_person_is_ignored(self):
        detections = [{
            "class_name": "chair",
            "confidence": 0.90,
            "bbox": {
                "x1": 400,
                "y1": 400,
                "x2": 600,
                "y2": 600
            }
        }]

        violations = evaluate_zone_violations(
            detections,
            [self.zone],
            1000,
            1000
        )

        self.assertEqual(len(violations), 0)

    def test_ppe_evaluation_reports_missing_helmet_and_vest(self):
        detections = [{
            "class_name": "person",
            "confidence": 0.91,
            "bbox": {
                "x1": 100,
                "y1": 100,
                "x2": 200,
                "y2": 400,
            },
        }]

        violations = evaluate_ppe_violations(detections)

        self.assertEqual(
            [item["violation_type"] for item in violations],
            ["No Helmet", "No Vest"],
        )

    def test_ppe_evaluation_accepts_detected_helmet_and_vest(self):
        detections = [
            {
                "class_name": "person",
                "confidence": 0.91,
                "bbox": {
                    "x1": 100,
                    "y1": 100,
                    "x2": 200,
                    "y2": 400,
                },
            },
            {
                "class_name": "helmet",
                "confidence": 0.88,
                "bbox": {
                    "x1": 120,
                    "y1": 110,
                    "x2": 180,
                    "y2": 180,
                },
            },
            {
                "class_name": "vest",
                "confidence": 0.86,
                "bbox": {
                    "x1": 110,
                    "y1": 170,
                    "x2": 190,
                    "y2": 280,
                },
            },
        ]

        self.assertEqual(evaluate_ppe_violations(detections), [])

    def test_wrist_in_danger_zone_is_hand_violation(self):
        danger_zone = {
            "zone_type": "Danger",
            "polygon": [
                {"x": 0.2, "y": 0.2},
                {"x": 0.8, "y": 0.2},
                {"x": 0.8, "y": 0.8},
                {"x": 0.2, "y": 0.8},
            ],
        }

        violations = evaluate_wrist_violations(
            [(500, 500, 0.9)],
            [danger_zone],
            1000,
            1000,
        )

        self.assertEqual(len(violations), 1)
        self.assertEqual(
            violations[0]["violation_type"],
            "Hand In Danger Zone",
        )

    def test_person_foot_in_danger_zone_is_not_hand_violation(self):
        person = {
            "class_name": "person",
            "confidence": 0.95,
            "bbox": {
                "x1": 400,
                "y1": 400,
                "x2": 600,
                "y2": 600,
            },
        }
        danger_zone = {
            "zone_type": "Danger",
            "polygon": [
                {"x": 0.2, "y": 0.2},
                {"x": 0.8, "y": 0.2},
                {"x": 0.8, "y": 0.8},
                {"x": 0.2, "y": 0.8},
            ],
        }

        self.assertEqual(
            evaluate_zone_violations(
                [person],
                [danger_zone],
                1000,
                1000,
            ),
            [],
        )

    def test_missing_helmet(self):
        person = (100, 100, 200, 400)
        items = [("vest", (110, 160, 190, 280))]
        self.assertEqual(missing_ppe(person, items), ["helmet"])

    def test_gate_persistence_and_cooldown(self):
        gate = ViolationGate(frames_needed=2, cooldown=30)
        key = {("No Helmet", 1)}
        self.assertEqual(gate.tick(key, 100), [])
        self.assertEqual(gate.tick(key, 101), [("No Helmet", 1)])
        self.assertEqual(gate.tick(key, 102), [])


if __name__ == "__main__":
    unittest.main()
