import re
import numpy as np
import joblib

from pathlib import Path
from PIL import Image
from collections import Counter

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Settings
GRID_SIZE = 4
HIST_BINS = 16
RANDOM_STATE = 42

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "panel_images"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# HSV feature extraction
def extract_features(image_path):

    image = Image.open(image_path).convert("HSV")
    hsv = np.asarray(image)

    features = []

    # Divide image into 16 regions
    rows = np.array_split(hsv, GRID_SIZE, axis=0)
    regions = []

    for row in rows:
        regions.extend(
            np.array_split(row, GRID_SIZE, axis=1)
        )

    # Color features per region
    region_features = []

    for region in regions:

        local_features = []

        for channel in range(3):

            values = region[:, :, channel].flatten()

            histogram, _ = np.histogram(
                values,
                bins=HIST_BINS,
                range=(0, 256)
            )

            histogram = histogram / max(histogram.sum(), 1)

            local_features.extend(histogram)
            local_features.append(np.mean(values))
            local_features.append(np.std(values))
            local_features.append(np.percentile(values, 10))
            local_features.append(np.percentile(values, 90))

        region_features.append(local_features)

    region_features = np.asarray(region_features)

    # Aggregate regional features
    features.extend(region_features.mean(axis=0))
    features.extend(region_features.std(axis=0))
    features.extend(region_features.max(axis=0))
    features.extend(region_features.min(axis=0))

    return np.asarray(features)


# Load dataset
X = []
y = []
groups = []

classes = {
    "clean_images": 0,
    "dirty_images": 1
}

for class_name, label in classes.items():

    folder = DATA_DIR / class_name

    for image_path in sorted(folder.iterdir()):

        if image_path.suffix.lower() not in (
            ".jpg", ".jpeg", ".png"
        ):
            continue

        match = re.search(
            r"panel_(\d+)",
            image_path.name
        )

        if match is None:
            raise ValueError(
                f"Panel ID not found: {image_path.name}"
            )

        panel_id = int(match.group(1))

        X.append(extract_features(image_path))
        y.append(label)
        groups.append(panel_id)

X = np.asarray(X)
y = np.asarray(y)
groups = np.asarray(groups)

print("Total images:", len(X))
print("Class distribution:", Counter(y))
print("Features per image:", X.shape[1])

# Train + Validation / Test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4,
    random_state=RANDOM_STATE
)

train_val_indices, test_indices = next(
    splitter.split(X, y, groups)
)

# Train / Validation split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=4,
    random_state=RANDOM_STATE
)

train_idx, val_idx = next(
    splitter.split(
        X[train_val_indices],
        y[train_val_indices],
        groups[train_val_indices]
    )
)

train_indices = train_val_indices[train_idx]
val_indices = train_val_indices[val_idx]

X_train = X[train_indices]
y_train = y[train_indices]

X_val = X[val_indices]
y_val = y[val_indices]

X_test = X[test_indices]
y_test = y[test_indices]

print("\nTraining images:", len(X_train))
print("Validation images:", len(X_val))
print("Test images:", len(X_test))

# SVM model
model = Pipeline([
    ("scaler", StandardScaler()),

    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ))
])

# Training
model.fit(X_train, y_train)

# Predictions
train_predictions = model.predict(X_train)
val_predictions = model.predict(X_val)

print("\n--- RESULTS ---")

print(
    "Training Accuracy:",
    accuracy_score(y_train, train_predictions)
)

print(
    "Validation Accuracy:",
    accuracy_score(y_val, val_predictions)
)

print("\nValidation Prediction Distribution:")
print(Counter(val_predictions))

print("\nValidation Confusion Matrix:")
print(confusion_matrix(
    y_val, val_predictions, labels=[0, 1]
))

print("\nClassification Report:")
print(classification_report(
    y_val,
    val_predictions,
    labels=[0, 1],
    target_names=["Clean", "Dirty"],
    zero_division=0
))

# Save model
joblib.dump(
    model,
    MODEL_DIR / "hsv_svm.joblib"
)

print("\nModel saved successfully.")