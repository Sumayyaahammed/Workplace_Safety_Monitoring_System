from pathlib import Path

import cv2
from ultralytics import YOLO


MODEL_PATH = Path("models/ppe.pt")
IMAGE_SIZE = 960
CONFIDENCE = 0.25
SAMPLE_SECONDS = (0, 4, 8, 12, 15)


def main():
    video_path = input(
        "Paste the full path to the PPE video, then press Enter: "
    ).strip().strip('"')

    if not Path(video_path).is_file():
        print("I could not find that video. Check the path and try again.")
        return

    if not MODEL_PATH.is_file():
        print("I could not find the model:", MODEL_PATH)
        return

    model = YOLO(str(MODEL_PATH))
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        print("I could not open the video.")
        return

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        print("I could not read the video's length.")
        video.release()
        return

    duration = total_frames / fps
    print(f"\nVideo length: {duration:.1f} seconds")
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Confidence threshold: {CONFIDENCE:.2f}\n")

    for second in SAMPLE_SECONDS:
        if second >= duration:
            continue

        frame_number = min(
            int(second * fps),
            total_frames - 1,
        )

        video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = video.read()

        if not success:
            print(f"Could not read the frame at {second} seconds.")
            continue

        height, width = frame.shape[:2]

        result = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False,
        )[0]

        people = []
        helmets = []

        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = str(model.names[class_id]).strip().lower()
            confidence = float(box.conf[0])
            coordinates = [
                round(float(value), 1)
                for value in box.xyxy[0].tolist()
            ]

            item = {
                "box": coordinates,
                "confidence": round(confidence, 2),
            }

            if class_name == "person":
                people.append(item)
            elif class_name == "helmet":
                helmets.append(item)

        print(f"Frame near {second} seconds ({width}x{height}):")
        print(f"  People detected: {len(people)}")
        print(f"  Helmets detected: {len(helmets)}")
        print("  Helmet boxes:", helmets)

    video.release()
    print("\nCheck complete.")


if __name__ == "__main__":
    main()