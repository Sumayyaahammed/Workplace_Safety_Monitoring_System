from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "guard_crops_focus" / "test"
MODEL_PATH = PROJECT_DIR / "models" / "guard_classifier.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 32


def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    # Your training output showed this class order:
    idx_to_class = {0: "closed", 1: "open"}

    # Support either a raw state dictionary or a dictionary containing it.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(
        model.classifier[3].in_features,
        2,
    )
    model.load_state_dict(state_dict)
    model.eval()

    return model, idx_to_class


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Test data folder not found: {DATA_DIR}")

    model, idx_to_class = load_model()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    # Each extracted frame filename should begin with its original video name,
    # for example: clip_001_frame_0001.jpg
    votes = defaultdict(list)
    video_frame_count = defaultdict(int)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    for actual_class_dir in sorted(DATA_DIR.iterdir()):
        if not actual_class_dir.is_dir():
            continue

        actual_class = actual_class_dir.name

        if actual_class not in {"open", "closed"}:
            print(f"Skipping unexpected test folder: {actual_class_dir}")
            continue

        image_paths = [
            path for path in actual_class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in image_extensions
        ]

        for image_path in image_paths:
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as error:
                print(f"Skipping unreadable image {image_path}: {error}")
                continue

            image_tensor = transform(image).unsqueeze(0)

            with torch.no_grad():
                output = model(image_tensor)
                predicted_index = int(output.argmax(dim=1).item())

            predicted_class = idx_to_class[predicted_index]

            # Remove the frame suffix so frames from the same video are grouped.
            video_name = image_path.stem.rsplit("_", 1)[0]

            votes[(video_name, actual_class)].append(predicted_class)
            video_frame_count[(video_name, actual_class)] += 1

    if not votes:
        raise RuntimeError(
            f"No test images found in {DATA_DIR}. "
            "Check the test/open and test/closed folders."
        )

    correct_videos = 0
    total_videos = 0
    class_totals = Counter()
    class_correct = Counter()
    misclassified = []

    print("Per-video results:")

    for (video_name, actual_class), predictions in sorted(votes.items()):
        predicted_class, vote_count = Counter(predictions).most_common(1)[0]
        total_videos += 1
        class_totals[actual_class] += 1

        is_correct = predicted_class == actual_class
        if is_correct:
            correct_videos += 1
            class_correct[actual_class] += 1
        else:
            misclassified.append(
                (video_name, actual_class, predicted_class, predictions)
            )

        print(
            f"{video_name}: actual={actual_class}, "
            f"predicted={predicted_class}, "
            f"frames={video_frame_count[(video_name, actual_class)]}, "
            f"votes={vote_count}/{len(predictions)}"
        )

    print("\n========== VIDEO-LEVEL RESULTS ==========")
    print(f"Video-level accuracy: {correct_videos}/{total_videos} "
          f"= {correct_videos / total_videos:.3f}")

    for class_name in ("closed", "open"):
        total = class_totals[class_name]
        correct = class_correct[class_name]
        recall = correct / total if total else 0.0
        print(f"{class_name} video recall: {recall:.3f} ({correct}/{total})")

    print("\n========== MISCLASSIFIED VIDEOS ==========")
    if not misclassified:
        print("No misclassified videos.")
    else:
        for video_name, actual, predicted, predictions in misclassified:
            print(
                f"{video_name} | actual: {actual} | predicted: {predicted} "
                f"| frame predictions: {predictions}"
            )


if __name__ == "__main__":
    main()