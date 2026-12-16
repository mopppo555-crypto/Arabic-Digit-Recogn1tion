
import torch
import cv2
import numpy as np

from src.models.cnn import CustomCNN


# ==========================================
# Load Best Trained Model
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL = CustomCNN(num_classes=10)

checkpoint = torch.load(
    "artifacts/cnn_augmented_best.pth",
    map_location=DEVICE,
    weights_only=False
)

if "state_dict" in checkpoint:
    MODEL.load_state_dict(checkpoint["state_dict"])
elif "model_state_dict" in checkpoint:
    MODEL.load_state_dict(checkpoint["model_state_dict"])
else:
    MODEL.load_state_dict(checkpoint)

MODEL.to(DEVICE)
MODEL.eval()


# ==========================================
# Predict One Digit
# ==========================================

def predict_digit(image):

    if image is None:
        raise ValueError("Image not found!")

    # Convert to Grayscale
    if image.ndim == 3:
        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

    # Resize
    image = cv2.resize(
        image, (28, 28),
        interpolation=cv2.INTER_AREA
    )

    # Normalize exactly like training
    image = image.astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5

    # Convert to Tensor
    image = torch.from_numpy(image)
    image = image.unsqueeze(0).unsqueeze(0)
    image = image.to(DEVICE)

    # Prediction
    with torch.no_grad():

        output = MODEL(image)

        probabilities = torch.softmax(output, dim=1)

        prediction = torch.argmax(
            probabilities, dim=1
        ).item()

        confidence = probabilities[
            0, prediction
        ].item()

    return prediction, confidence
