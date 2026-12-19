
import cv2
import torch
import numpy as np
from torchvision import transforms

from src.models.resnet import build_resnet18
from src.preprocessing.digit_extraction import extract_digit_crops, draw_detection_overlay


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "artifacts/resnet18_best.pth"

model = build_resnet18(pretrained=False)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))

model.load_state_dict(state)
model.to(DEVICE)
model.eval()

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def predict_digit(image):
    image = np.asarray(image, dtype=np.uint8)

    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = probabilities.max(dim=1)

    return int(prediction.item()), float(confidence.item())


def recognize_image(image, reading_order="ltr"):
    digits, binary = extract_digit_crops(
        image,
        reading_order=reading_order
    )

    results = []

    for digit in digits:
        label, confidence = predict_digit(digit["image"])

        results.append({
            "box": digit["box"],
            "label": label,
            "confidence": confidence
        })

    predictions = [r["label"] for r in results]

    output = draw_detection_overlay(
        image,
        digits,
        predictions
    )

    text = "".join(map(str, predictions))

    return text, results, output, binary

