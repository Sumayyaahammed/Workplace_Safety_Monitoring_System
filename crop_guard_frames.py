from pathlib import Path
import cv2

source = Path("guard_data")
output = Path("guard_crops_focus")

for split in ("train", "val", "test"):
    for label in ("open", "closed"):
        folder = source / split / label
        saved = 0

        for path in folder.glob("*.jpg"):
            image = cv2.imread(str(path))
            if image is None:
                continue

           # Keep the machine and its guard; reduce the floor and background area.
            crop = image[30:360, 0:320]
            destination = output / split / label
            destination.mkdir(parents=True, exist_ok=True)

            if cv2.imwrite(str(destination / path.name), crop):
                saved += 1

        print(f"{split}/{label}: {saved} crops")