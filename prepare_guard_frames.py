from pathlib import Path
import random
import cv2

source = Path(
    r"C:\Users\acer\Downloads\Video Dataset for Safe and Unsafe Behaviours"
    r"\Video Dataset for Safe and Unsafe Behaviours"
    r"\Safe and Unsafe Behaviours Dataset"
)
output = Path("guard_data")
class_folders = {
    "open": "2_opened_panel cover",
    "closed": "6_closed_panel_cover",
}

random.seed(42)

def extract_frames(video, destination):
    destination.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not cap.isOpened() or total < 3:
        cap.release()
        return 0

    saved = 0
    for index, fraction in enumerate((0.10, 0.30, 0.50, 0.70, 0.90), start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(total * fraction)))
        ok, frame = cap.read()
        if not ok:
            continue

        height, width = frame.shape[:2]
        scale = min(640 / width, 640 / height, 1)
        if scale < 1:
            frame = cv2.resize(frame, (int(width * scale), int(height * scale)))

        filename = f"{video.stem}_{index}.jpg"
        if cv2.imwrite(str(destination / filename), frame):
            saved += 1

    cap.release()
    return saved

for label, folder in class_folders.items():
    train_videos = list((source / "train" / folder).glob("*.mp4"))
    random.shuffle(train_videos)

    val_count = max(1, round(len(train_videos) * 0.20))
    splits = {
        "val": train_videos[:val_count],
        "train": train_videos[val_count:],
        "test": list((source / "test" / folder).glob("*.mp4")),
    }

    for split, videos in splits.items():
        count = sum(
            extract_frames(video, output / split / label)
            for video in videos
        )
        print(f"{split}/{label}: {len(videos)} videos, {count} frames")