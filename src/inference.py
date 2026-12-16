import cv2
import numpy as np
import torch
from torchvision import transforms

from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18
from src.preprocessing.image_ops import preprocess_image
from src.preprocessing.segmentation import segment_digits


# Set this to False only if the training images were BLACK digits on a WHITE background.
# Check one sample from your dataset: a mean above 127 means a light background.
MODEL_EXPECTS_WHITE_ON_BLACK = True

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def load_model(model_name, checkpoint_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model = CustomCNN() if model_name == "cnn" else build_resnet18(pretrained=False)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    state_dict = checkpoint.get(
        "state_dict",
        checkpoint.get("model_state_dict", checkpoint)
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, device


def prepare_for_model(digit_img):
    """
    Make a 28x28 white-on-black digit match the polarity used in training.
    """
    img = np.asarray(digit_img, dtype=np.uint8)

    if not MODEL_EXPECTS_WHITE_ON_BLACK:
        img = 255 - img

    return img


@torch.inference_mode()
def predict_array(image_array, model, device):
    """
    Predict one 28x28 uint8 digit that is already prepared for the model.
    The model outputs raw logits, so softmax is applied here.
    """
    tensor = TRANSFORM(np.asarray(image_array, dtype=np.uint8))
    tensor = tensor.unsqueeze(0).to(device)

    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0]

    confidence, label = probabilities.max(dim=0)

    return (
        int(label.item()),
        float(confidence.item()),
        probabilities.cpu().tolist()
    )


def predict_digits(image, model, device, reading_order="ltr", is_rgb=False):
    """
    Full pipeline: segment the image, then predict each digit.
    Returns (text, results, digits, binary).
    """
    digits, binary = segment_digits(
        image,
        reading_order=reading_order,
        is_rgb=is_rgb
    )

    results = []

    for item in digits:
        img = prepare_for_model(item["image"])
        label, confidence, _ = predict_array(img, model, device)

        results.append({
            "box": item["box"],
            "label": label,
            "confidence": confidence
        })

    text = "".join(str(r["label"]) for r in results)

    return text, results, digits, binary


if __name__ == "__main__":
    model, device = load_model("cnn", "path/to/checkpoint.pt")

    img = cv2.imread("path/to/image.png")  # BGR from cv2

    text, results, digits, binary = predict_digits(img, model, device, reading_order="ltr")

    print("Prediction:", text)
    for r in results:
        print(r["label"], round(r["confidence"], 3), r["box"])