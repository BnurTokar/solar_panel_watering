import re
import numpy as np
import torch

from pathlib import Path
from PIL import Image
from torch import nn, optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, classification_report

# Settings
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 0.001
GRID_SIZE = 4
HIST_BINS = 16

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


# HSV feature extraction
def extract_hsv_features(image):

    hsv = np.asarray(image.convert("HSV"))

    rows = np.array_split(hsv, GRID_SIZE, axis=0)
    regions = []

    for row in rows:
        regions.extend(
            np.array_split(row, GRID_SIZE, axis=1)
        )

    region_features = []

    for region in regions:

        features = []

        for channel in range(3):

            values = region[:, :, channel].flatten()

            histogram, _ = np.histogram(
                values,
                bins=HIST_BINS,
                range=(0, 256)
            )

            histogram = histogram / max(histogram.sum(), 1)

            features.extend(histogram)
            features.append(np.mean(values))
            features.append(np.std(values))
            features.append(np.percentile(values, 10))
            features.append(np.percentile(values, 90))

        region_features.append(features)

    region_features = np.asarray(region_features)

    return np.concatenate([
        region_features.mean(axis=0),
        region_features.std(axis=0),
        region_features.max(axis=0),
        region_features.min(axis=0)
    ])


# Custom CNN + HSV model
class CNNHSVModel(nn.Module):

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

        # 64 CNN features + 240 HSV features
        self.classifier = nn.Sequential(
            nn.Linear(304, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, image, hsv_features):

        cnn_features = self.cnn(image)

        combined = torch.cat(
            [cnn_features, hsv_features],
            dim=1
        )

        return self.classifier(combined)


# Load dataset
dataset = datasets.ImageFolder(DATA_DIR)

images = []
hsv_features = []
labels = []
groups = []

for path, label in dataset.samples:

    with Image.open(path) as source:
        image = source.convert("RGB")

    images.append(transform(image))
    hsv_features.append(extract_hsv_features(image))
    labels.append(label)

    match = re.search(r"panel_(\d+)", Path(path).name)

    if match is None:
        raise ValueError(f"Panel ID not found: {path}")

    groups.append(int(match.group(1)))

images = torch.stack(images)
hsv_features = np.asarray(hsv_features)
labels = torch.tensor(labels, dtype=torch.long)
groups = np.asarray(groups)

print("Classes:", dataset.classes)
print("Total images:", len(images))
print("HSV features:", hsv_features.shape[1])


# Train / Validation / Test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4,
    random_state=42
)

train_val_indices, test_indices = next(
    splitter.split(images, labels, groups)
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


# Normalize HSV features
scaler = StandardScaler()

scaler.fit(hsv_features[train_indices])

hsv_features = scaler.transform(hsv_features)

hsv_features = torch.tensor(
    hsv_features,
    dtype=torch.float32
)


# Create datasets
train_dataset = TensorDataset(
    images[train_indices],
    hsv_features[train_indices],
    labels[train_indices]
)

val_dataset = TensorDataset(
    images[val_indices],
    hsv_features[val_indices],
    labels[val_indices]
)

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
model = CNNHSVModel().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_accuracy = -1.0


# Training
for epoch in range(EPOCHS):

    model.train()

    train_loss = 0
    train_correct = 0
    train_total = 0

    for images_batch, hsv_batch, labels_batch in train_loader:

        images_batch = images_batch.to(DEVICE)
        hsv_batch = hsv_batch.to(DEVICE)
        labels_batch = labels_batch.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images_batch, hsv_batch)

        loss = criterion(outputs, labels_batch)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        train_loss += loss.item() * len(labels_batch)

        train_correct += (
            predictions == labels_batch
        ).sum().item()

        train_total += len(labels_batch)


    # Validation
    model.eval()

    val_loss = 0
    val_correct = 0
    val_total = 0

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images_batch, hsv_batch, labels_batch in val_loader:

            images_batch = images_batch.to(DEVICE)
            hsv_batch = hsv_batch.to(DEVICE)
            labels_batch = labels_batch.to(DEVICE)

            outputs = model(images_batch, hsv_batch)
            loss = criterion(outputs, labels_batch)

            predictions = outputs.argmax(dim=1)

            val_loss += loss.item() * len(labels_batch)

            val_correct += (
                predictions == labels_batch
            ).sum().item()

            val_total += len(labels_batch)

            y_true.extend(labels_batch.cpu().tolist())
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

    print(
        confusion_matrix(y_true, y_pred, labels=[0, 1])
    )


    # Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": dataset.class_to_idx,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "test_indices": test_indices.tolist()
        }, MODEL_DIR / "cnn_hsv.pth")

        print("Best model saved.")


print("\nTraining completed.")
print("Best Validation Accuracy:", best_val_accuracy)