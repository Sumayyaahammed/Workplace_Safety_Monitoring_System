from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

data_dir = Path("guard_crops_focus")
model_path = Path("models/guard_classifier.pth")
model_path.parent.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.MobileNet_V3_Small_Weights.DEFAULT

mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_set = datasets.ImageFolder(data_dir / "train", transform=train_transform)
val_set = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
test_set = datasets.ImageFolder(data_dir / "test", transform=eval_transform)

print("Classes:", train_set.class_to_idx)
print("Device:", device)

train_loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=0)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False, num_workers=0)

class_counts = torch.bincount(
    torch.tensor(train_set.targets), minlength=len(train_set.classes)
).float()
class_weights = len(train_set) / (len(train_set.classes) * class_counts)
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

model = models.mobilenet_v3_small(weights=weights)
for parameter in model.features.parameters():
    parameter.requires_grad = False
model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features, len(train_set.classes)
)
model = model.to(device)

optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.001)
best_val_loss = float("inf")

for epoch in range(12):
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(labels)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            val_loss += criterion(model(images), labels).item() * len(labels)

    train_loss /= len(train_set)
    val_loss /= len(val_set)
    print(
        f"Epoch {epoch + 1}/12 "
        f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(
            {
                "state_dict": model.state_dict(),
                "classes": train_set.classes,
            },
            model_path,
        )

checkpoint = torch.load(model_path, map_location=device, weights_only=True)
model.load_state_dict(checkpoint["state_dict"])
model.eval()

correct = 0
total = 0
class_correct = [0] * len(test_set.classes)
class_total = [0] * len(test_set.classes)

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        predictions = outputs.argmax(dim=1).cpu()

        correct += (predictions == labels).sum().item()
        total += len(labels)

        for label, prediction in zip(labels, predictions):
            class_total[label] += 1
            if label == prediction:
                class_correct[label] += 1

print(f"Test accuracy: {correct / total:.3f}")
for index, name in enumerate(test_set.classes):
    recall = class_correct[index] / max(1, class_total[index])
    print(f"{name} recall: {recall:.3f}")

print("Saved:", model_path)