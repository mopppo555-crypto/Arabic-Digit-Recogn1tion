
import cv2
import numpy as np
import torch

from torchvision import transforms

from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18
from src.preprocessing.segmentation import segment_digits


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

# Existing training pipeline uses white foreground on black background.
MODEL_EXPECTS_WHITE_ON_BLACK = True


TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

def load_model(model_name, checkpoint_path, device=None):
    """
    Load an existing trained model.
    This function does not train or modify model weights.
    """

    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if model_name == "cnn":

        model = CustomCNN()

    elif model_name == "resnet18":

        model = build_resnet18(pretrained=False)

    else:

        raise ValueError(
            f"Unsupported model name: {model_name}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        state_dict = checkpoint.get(
            "state_dict",
            checkpoint.get("model_state_dict", checkpoint)
        )

    else:

        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print(f"[MODEL] Loaded: {model_name}")
    print(f"[MODEL] Device: {device}")

    return model, device


# ============================================================
# 3. PREPARE IMAGE FOR CNN
# ============================================================

def prepare_for_model(digit_img):
    """
    Validate the normalized digit crop and match training polarity.

    Expected:
        28x28 grayscale uint8 image.
    """

    image = np.asarray(digit_img)

    if image.ndim != 2 or image.shape != (28, 28):

        raise ValueError(
            f"Expected a 28x28 grayscale image, received {image.shape}."
        )

    image = np.clip(
        image,
        0,
        255
    ).astype(np.uint8)

    if not MODEL_EXPECTS_WHITE_ON_BLACK:

        image = 255 - image

    return image


# ============================================================
# 4. PREDICT ONE DIGIT
# ============================================================

@torch.inference_mode()
def predict_array(image_array, model, device):
    """
    Predict one already-segmented 28x28 digit.

    Returns:
        label
        confidence
        class probabilities
    """

    image = prepare_for_model(image_array)

    tensor = TRANSFORM(
        image
    ).unsqueeze(0).to(device)

    logits = model(tensor)

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    confidence, label = probabilities.max(dim=0)

    return (
        int(label.item()),
        float(confidence.item()),
        probabilities.detach().cpu().tolist()
    )


# ============================================================
# 5. PREPARE INPUT COLOR FORMAT
# ============================================================

def prepare_input_image(image, is_rgb=False):
    """
    Convert RGB/RGBA input to BGR/BGRA.

    is_rgb=True:
        Input comes from PIL or another RGB source.

    is_rgb=False:
        Input is already BGR/BGRA, or grayscale.
    """

    if image is None:
        raise ValueError("Input image is empty.")

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if is_rgb and image.ndim == 3:

        if image.shape[2] == 3:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

        elif image.shape[2] == 4:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGBA2BGRA
            )

    return image


# ============================================================
# 6. COMPLETE IMAGE RECOGNITION
# ============================================================

def predict_digits(
    image,
    model,
    device,
    reading_order="ltr",
    is_rgb=False,
    min_area=4,
):
    """
    Complete image recognition pipeline.

    Steps:
        1. Prepare image color format.
        2. Automatically detect ink and background.
        3. Segment individual digit candidates.
        4. Normalize digits to 28x28.
        5. Predict using the existing CNN.

    The automatic ink detection supports dark and colored writing.

    Returns:
        text
        results
        digits
        binary_mask
    """

    if reading_order not in ("ltr", "rtl"):

        raise ValueError(
            "reading_order must be 'ltr' or 'rtl'."
        )

    image_bgr = prepare_input_image(
        image,
        is_rgb=is_rgb
    )

    # Automatic segmentation.
    digits, binary = segment_digits(
        image_bgr,
        reading_order=reading_order,
        min_area=min_area,
        ink_mode="auto"
    )

    results = []

    # Predict each detected candidate.
    for index, item in enumerate(digits, start=1):

        label, confidence, probabilities = predict_array(
            item["image"],
            model,
            device
        )

        results.append({
            "index": index,
            "box": item["box"],
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities
        })

    text = "".join(
        str(item["label"])
        for item in results
    )

    print(
        f"[RECOGNITION] Detected: {len(digits)} | "
        f"Predicted: {text}"
    )

    return (
        text,
        results,
        digits,
        binary
    )


# ============================================================
# 7. LOCAL TEST
# ============================================================

if __name__ == "__main__":

    MODEL_NAME = "cnn"

    CHECKPOINT_PATH = (
        "artifacts/cnn_augmented_best.pth"
    )

    IMAGE_PATH = "path/to/image.png"

    READING_ORDER = "ltr"

    # Load the existing trained model.
    model, device = load_model(
        MODEL_NAME,
        CHECKPOINT_PATH
    )

    # Read image as BGR.
    image = cv2.imread(
        IMAGE_PATH
    )

    if image is None:

        raise FileNotFoundError(
            f"Could not read image: {IMAGE_PATH}"
        )

    # Run the complete pipeline.
    text, results, digits, binary = predict_digits(
        image,
        model,
        device,
        reading_order=READING_ORDER,
        is_rgb=False
    )

    print("\nRecognized classes:", text)
    print("Detected digits:", len(digits))

    for result in results:

        print(
            f"Digit {result['index']}: "
            f"Class={result['label']} | "
            f"Confidence={result['confidence']:.3f} | "
            f"Box={result['box']}"
        )

    cv2.imshow(
        "Automatic Ink Mask",
        binary
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()
