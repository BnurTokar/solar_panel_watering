import torch
import numpy as np

from pathlib import Path
from PIL import Image
from torch import nn
from torchvision import transforms


# Settings
DEVICE = torch.device("cpu")

GRID_SIZE = 4
HIST_BINS = 16

# Model path
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cnn_hsv.pth"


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

    region_features = []

    for row in np.array_split(hsv, GRID_SIZE, axis=0):

        for region in np.array_split(row, GRID_SIZE, axis=1):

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


# CNN + HSV architecture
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


# Load trained model
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model = CNNHSVModel().to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()


# Load HSV normalization parameters
scaler_mean = np.asarray(checkpoint["scaler_mean"])
scaler_scale = np.asarray(checkpoint["scaler_scale"])

print("CNN + HSV model loaded successfully.")


# Image prediction
def predict_image(source):

    # Accept a PIL image or a file path
    if isinstance(source, Image.Image):

        image = source.convert("RGB")

    else:

        with Image.open(source) as img:
            image = img.convert("RGB")

    # CNN preprocessing
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # HSV preprocessing
    hsv_features = extract_hsv_features(image)

    hsv_features = (
        hsv_features - scaler_mean
    ) / scaler_scale

    hsv_tensor = torch.tensor(
        hsv_features,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    # Model inference
    with torch.inference_mode():

        outputs = model(image_tensor, hsv_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        prediction = probabilities.argmax(dim=1).item()

        confidence = probabilities[0, prediction].item()

    # Classification result
    label = "Clean" if prediction == 0 else "Dirty"

    return label, confidence


# Optional independent image test
if __name__ == "__main__":

    image_path = input("Image path: ").strip()

    label, confidence = predict_image(image_path)

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2%}")