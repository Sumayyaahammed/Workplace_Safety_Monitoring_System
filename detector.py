
from ultralytics import YOLO
import cv2
import os


class SafetyDetector:

    def __init__(self, model_path="yolov8n.pt", confidence=0.40):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect_image(
        self,
        image_path,
        output_path="static/detection_result.jpg"
    ):
        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Unable to read the image.")

        results = self.model(
            image,
            conf=self.confidence,
            verbose=False
        )

        annotated_image = results[0].plot()

        output_dir = os.path.dirname(output_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        cv2.imwrite(output_path, annotated_image)

        detections = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append({
                "class_id": class_id,
                "class_name": self.model.names[class_id],
                "confidence": round(confidence, 3),
                "bbox": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2)
                }
            })

        return detections, output_path


if __name__ == "__main__":

    detector = SafetyDetector()

    print("YOLOv8 model loaded successfully!")
    print("Available classes:", detector.model.names)
