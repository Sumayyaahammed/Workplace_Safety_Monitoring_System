
import cv2

from detector import SafetyDetector
from rules import evaluate_zone_violations


# Step 1: Load the test image
image_path = "test_images/test.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        "Cannot load test image. Check test_images/test.jpg"
    )

height, width = image.shape[:2]


# Step 2: Initialize the YOLO detector
detector = SafetyDetector(confidence=0.40)


# Step 3: Detect objects
detections, output_path = detector.detect_image(image_path)

print("\nYOLO Detection Results:")

for item in detections:
    print(
        item["class_name"],
        "Confidence:",
        item["confidence"]
    )


# Step 4: Create a temporary test zone.
# This covers the entire image for testing only.
test_zones = [{
    "zone_type": "Restricted",
    "polygon": [
        {"x": 0.0, "y": 0.0},
        {"x": 1.0, "y": 0.0},
        {"x": 1.0, "y": 1.0},
        {"x": 0.0, "y": 1.0}
    ]
}]


# Step 5: Evaluate safety rules
violations = evaluate_zone_violations(
    detections,
    test_zones,
    width,
    height
)

print("\nSafety Rule Results:")

if violations:
    for violation in violations:
        print("VIOLATION:", violation)
else:
    print("No safety violations detected.")

print("\nPipeline test completed.")
print("Detection image:", output_path)
