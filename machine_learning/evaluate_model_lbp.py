import re
import time
import numpy as np
import joblib

from pathlib import Path
from PIL import Image

from skimage.feature import local_binary_pattern
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Settings
GRID_SIZE = 4
HIST_BINS = 16

LBP_RADIUS = 1
LBP_POINTS = 8
LBP_METHOD = "uniform"

TEST_PANELS = [9, 10, 22, 26]

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "panel_images"
MODEL_PATH = BASE_DIR / "models" / "hsv_lbp_svm.joblib"


def divide_regions(image):

    rows = np.array_split(image, GRID_SIZE, axis=0)
    regions = []

    for row in rows:
        regions.extend(
            np.array_split(row, GRID_SIZE, axis=1)
        )

    return regions


def aggregate_features(region_features):

    region_features = np.asarray(region_features)

    return np.concatenate([
        region_features.mean(axis=0),
        region_features.std(axis=0),
        region_features.max(axis=0),
        region_features.min(axis=0)
    ])


# HSV feature extraction
def extract_hsv_features(image):

    hsv = np.asarray(image.convert("HSV"))
    regions = divide_regions(hsv)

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

    return aggregate_features(region_features)


# LBP feature extraction
def extract_lbp_features(image):

    grayscale = np.asarray(image.convert("L"))

    lbp = local_binary_pattern(
        grayscale,
        LBP_POINTS,
        LBP_RADIUS,
        method=LBP_METHOD
    )

    regions = divide_regions(lbp)
    region_features = []

    for region in regions:

        histogram, _ = np.histogram(
            region.flatten(),
            bins=LBP_POINTS + 2,
            range=(0, LBP_POINTS + 2)
        )

        histogram = histogram / max(histogram.sum(), 1)

        region_features.append(histogram)

    return aggregate_features(region_features)


# Combine features
def extract_features(image_path):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    return np.concatenate([
        extract_hsv_features(image),
        extract_lbp_features(image)
    ])


# Load model
model = joblib.load(MODEL_PATH)

classes = {
    "clean_images": 0,
    "dirty_images": 1
}

y_true = []
y_pred = []

feature_times = []
prediction_times = []

# Evaluate test images
for class_name, label in classes.items():

    folder = DATA_DIR / class_name

    for image_path in sorted(folder.iterdir()):

        if image_path.suffix.lower() not in (
            ".jpg", ".jpeg", ".png"
        ):
            continue

        match = re.search(r"panel_(\d+)", image_path.name)

        if match is None:
            continue

        panel_id = int(match.group(1))

        if panel_id not in TEST_PANELS:
            continue

        # Feature extraction
        start = time.perf_counter()

        features = extract_features(image_path)

        feature_times.append(
            time.perf_counter() - start
        )

        # Prediction
        start = time.perf_counter()

        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        prediction_times.append(
            time.perf_counter() - start
        )

        y_true.append(label)
        y_pred.append(prediction)


# Evaluation
if not y_true:
    raise RuntimeError("No test images found.")

print("\n--- HSV + LBP + SVM TEST RESULTS ---")

print("Test images:", len(y_true))

print(
    "Test Accuracy:",
    accuracy_score(y_true, y_pred)
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Clean", "Dirty"],
        zero_division=0
    )
)

# Computational performance
feature_ms = np.mean(feature_times) * 1000
prediction_ms = np.mean(prediction_times) * 1000

total_ms = feature_ms + prediction_ms

model_size = MODEL_PATH.stat().st_size / (1024 ** 2)

print("\n--- COMPUTATIONAL PERFORMANCE ---")

print(f"Feature Extraction: {feature_ms:.3f} ms/image")
print(f"SVM Prediction: {prediction_ms:.3f} ms/image")
print(f"Total Inference: {total_ms:.3f} ms/image")
print(f"Throughput: {1000 / total_ms:.2f} images/s")
print(f"Model Size: {model_size:.3f} MB")

print("\nEvaluation completed.")