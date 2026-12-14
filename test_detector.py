
from detector import SafetyDetector

detector = SafetyDetector(confidence=0.40)

detections, output_path = detector.detect_image(
    "test_images/test.jpg"
)

print("\nDetection Results:")

if not detections:
    print("No objects detected.")

for item in detections:
    print("\nObject:", item["class_name"])
    print("Confidence:", item["confidence"])
    print("Bounding Box:", item["bbox"])

print("\nAnnotated image:", output_path)
