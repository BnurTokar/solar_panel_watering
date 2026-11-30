import re
import numpy as np
import torch

from pathlib import Path
from torchvision import transforms, datasets
from torch import nn, optim
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix

# Settings
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "panel_images"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# Custom CNN model
class CustomCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, image):

        features = self.cnn(image)

        return self.classifier(features)


# Load dataset
dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=transform
)

groups = []

for path, label in dataset.samples:

    match = re.search(r"panel_(\d+)", Path(path).name)

    if match is None:
        raise ValueError(f"Panel ID not found: {path}")

    groups.append(int(match.group(1)))

groups = np.asarray(groups)

print("Classes:", dataset.classes)
print("Total images:", len(dataset))
print("Device:", DEVICE)


# Train / Validation / Test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4,
    random_state=42
)

train_val_indices, test_indices = next(
    splitter.split(dataset.samples, groups=groups)
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(
        train_val_indices,
        groups=groups[train_val_indices]
    )
)

train_indices = train_val_indices[train_idx]
val_indices = train_val_indices[val_idx]

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)

# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_indices))


# Initialize model
model = CustomCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_accuracy = -1.0


# Training
for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        train_loss += loss.item() * len(labels)

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += len(labels)

    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            val_loss += loss.item() * len(labels)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += len(labels)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    train_accuracy = train_correct / train_total
    val_accuracy = val_correct / val_total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss / train_total:.4f} | "
        f"Val Loss: {val_loss / val_total:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Val Acc: {val_accuracy:.4f}"
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    # Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": dataset.class_to_idx,
            "test_indices": test_indices.tolist()
        }, MODEL_DIR / "custom_cnn.pth")

        print("Best model saved.")

print("\nTraining completed.")
print("Best Validation Accuracy:", best_val_accuracy)