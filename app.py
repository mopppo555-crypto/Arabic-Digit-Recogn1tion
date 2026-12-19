
import cv2
import torch
import numpy as np
from torchvision import transforms

from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18


TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def load_model(model_name, checkpoint_path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if model_name == "cnn":
        model = CustomCNN()
    elif model_name == "resnet18":
        model = build_resnet18(pretrained=False)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    state = checkpoint.get(
        "state_dict",
        checkpoint.get("model_state_dict", checkpoint)
    )

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    return model, device


@torch.inference_mode()
def predict_array(image_array, model, device):
    image = np.asarray(image_array, dtype=np.uint8)

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    output = model(tensor)
    probabilities = torch.softmax(output, dim=1)

    confidence, label = probabilities.max(dim=1)

    return (
        int(label.item()),
        float(confidence.item()),
        probabilities[0].cpu().tolist()
    )
