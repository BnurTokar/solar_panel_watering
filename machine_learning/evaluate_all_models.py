import re
import time
import joblib
import torch
import numpy as np

from pathlib import Path
from PIL import Image
from torch import nn
from torchvision import transforms, models
from skimage.feature import local_binary_pattern
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Settings
GRID_SIZE = 4
HIST_BINS = 16
TEST_PANELS = [9, 10, 22, 26]

DEVICE = torch.device("cpu")

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "panel_images"
MODEL_DIR = BASE_DIR / "models"

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# Region extraction
def divide_regions(image):

    regions = []

    for row in np.array_split(image, GRID_SIZE, axis=0):
        regions.extend(
            np.array_split(row, GRID_SIZE, axis=1)
        )

    return regions


def aggregate_features(features):

    features = np.asarray(features)

    return np.concatenate([
        features.mean(axis=0),
        features.std(axis=0),
        features.max(axis=0),
        features.min(axis=0)
    ])


# HSV features
def extract_hsv_features(image):

    hsv = np.asarray(image.convert("HSV"))
    region_features = []

    for region in divide_regions(hsv):

        features = []

        for channel in range(3):

            values = region[:, :, channel].flatten()

            hist, _ = np.histogram(
                values,
                bins=HIST_BINS,
                range=(0, 256)
            )

            hist = hist / max(hist.sum(), 1)

            features.extend(hist)
            features.append(np.mean(values))
            features.append(np.std(values))
            features.append(np.percentile(values, 10))
            features.append(np.percentile(values, 90))

        region_features.append(features)

    return aggregate_features(region_features)


# LBP features
def extract_lbp_features(image):

    grayscale = np.asarray(image.convert("L"))

    lbp = local_binary_pattern(
        grayscale,
        P=8,
        R=1,
        method="uniform"
    )

    region_features = []

    for region in divide_regions(lbp):

        hist, _ = np.histogram(
            region.flatten(),
            bins=10,
            range=(0, 10)
        )

        hist = hist / max(hist.sum(), 1)
        region_features.append(hist)

    return aggregate_features(region_features)


# Common CNN architecture
def create_cnn():

    return nn.Sequential(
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


# Custom CNN
class CustomCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = create_cnn()

        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, image):

        features = self.cnn(image)

        return self.classifier(features)


# Custom CNN + HSV
class CNNHSVModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = create_cnn()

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


# Load test dataset
test_images = []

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
            continue

        panel_id = int(match.group(1))

        if panel_id in TEST_PANELS:
            test_images.append((image_path, label))

if not test_images:
    raise RuntimeError("No test images found.")

print("Total test images:", len(test_images))


# Model configurations
model_configs = [
    ("MobileNetV3-Small", "mobilenetv3_small.pth", "mobilenet"),
    ("HSV + SVM", "hsv_svm.joblib", "hsv"),
    ("HSV + LBP + SVM", "hsv_lbp_svm.joblib", "hsv_lbp"),
    ("Custom CNN", "custom_cnn.pth", "cnn"),
    ("Custom CNN + HSV", "cnn_hsv.pth", "cnn_hsv")
]

all_results = []


# Evaluate each model
for model_name, filename, model_type in model_configs:

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        print(f"Model not found: {filename}")
        continue

    print(f"\n{'=' * 60}")
    print(model_name)
    print("=" * 60)

    # Load model
    if model_type in ("hsv", "hsv_lbp"):

        model = joblib.load(model_path)

    else:

        checkpoint = torch.load(
            model_path,
            map_location=DEVICE
        )

        if model_type == "mobilenet":

            model = models.mobilenet_v3_small(
                weights=None,
                num_classes=2
            )

        elif model_type == "cnn":

            model = CustomCNN()

        elif model_type == "cnn_hsv":

            model = CNNHSVModel()

            scaler_mean = np.asarray(
                checkpoint["scaler_mean"]
            )

            scaler_scale = np.asarray(
                checkpoint["scaler_scale"]
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.to(DEVICE)
        model.eval()

    y_true = []
    y_pred = []

    preprocessing_times = []
    prediction_times = []

    for image_path, label in test_images:

        start = time.perf_counter()

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        # Preprocessing and feature extraction
        if model_type == "hsv":

            features = extract_hsv_features(image)
            features = features.reshape(1, -1)

        elif model_type == "hsv_lbp":

            features = np.concatenate([
                extract_hsv_features(image),
                extract_lbp_features(image)
            ])

            features = features.reshape(1, -1)

        else:

            image_tensor = transform(image)
            image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

            if model_type == "cnn_hsv":

                hsv_features = extract_hsv_features(image)

                hsv_features = (
                    hsv_features - scaler_mean
                ) / scaler_scale

                hsv_tensor = torch.tensor(
                    hsv_features,
                    dtype=torch.float32
                ).unsqueeze(0).to(DEVICE)

        preprocessing_times.append(
            time.perf_counter() - start
        )

        # Prediction
        start = time.perf_counter()

        if model_type in ("hsv", "hsv_lbp"):

            prediction = model.predict(features)[0]

        else:

            with torch.inference_mode():

                if model_type == "cnn_hsv":

                    outputs = model(
                        image_tensor,
                        hsv_tensor
                    )

                else:

                    outputs = model(image_tensor)

                prediction = outputs.argmax(dim=1).item()

        prediction_times.append(
            time.perf_counter() - start
        )

        y_true.append(label)
        y_pred.append(prediction)

    # Evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Clean", "Dirty"],
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    preprocessing_ms = np.mean(preprocessing_times) * 1000
    prediction_ms = np.mean(prediction_times) * 1000

    total_ms = preprocessing_ms + prediction_ms

    model_size = model_path.stat().st_size / (1024 ** 2)

    print("Test Accuracy:", accuracy)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Clean", "Dirty"],
        digits=4,
        zero_division=0
    ))

    print("\n--- COMPUTATIONAL PERFORMANCE ---")

    print(f"Preprocessing: {preprocessing_ms:.3f} ms")
    print(f"Prediction: {prediction_ms:.3f} ms")
    print(f"Total Inference: {total_ms:.3f} ms")
    print(f"Throughput: {1000 / total_ms:.2f} images/s")
    print(f"Model Size: {model_size:.3f} MB")

    all_results.append({
        "model": model_name,
        "accuracy": accuracy,
        "clean_precision": report["Clean"]["precision"],
        "clean_recall": report["Clean"]["recall"],
        "clean_f1": report["Clean"]["f1-score"],
        "dirty_precision": report["Dirty"]["precision"],
        "dirty_recall": report["Dirty"]["recall"],
        "dirty_f1": report["Dirty"]["f1-score"],
        "macro_f1": report["macro avg"]["f1-score"],
        "inference_ms": total_ms,
        "model_size": model_size
    })


# Final comparison
print("\n\n--- FINAL MODEL COMPARISON ---")

for result in all_results:

    print(f"\nModel: {result['model']}")

    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Clean Precision: {result['clean_precision']:.4f}")
    print(f"Clean Recall: {result['clean_recall']:.4f}")
    print(f"Clean F1: {result['clean_f1']:.4f}")

    print(f"Dirty Precision: {result['dirty_precision']:.4f}")
    print(f"Dirty Recall: {result['dirty_recall']:.4f}")
    print(f"Dirty F1: {result['dirty_f1']:.4f}")

    print(f"Macro F1: {result['macro_f1']:.4f}")
    print(f"Inference: {result['inference_ms']:.3f} ms")
    print(f"Model Size: {result['model_size']:.3f} MB")

print("\nAll evaluations completed.")