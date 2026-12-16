
import cv2
import numpy as np
import torch

from torchvision import transforms

from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18
from src.preprocessing.segmentation import segment_digits


# =====================================================
# 1. MODEL CONFIGURATION
# =====================================================

# The current CNN expects white digits on a black background.
MODEL_EXPECTS_WHITE_ON_BLACK = True


# Convert 28x28 uint8 images to the same input range used in training.
TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# =====================================================
# 2. LOAD TRAINED MODEL
# =====================================================

def load_model(model_name, checkpoint_path, device=None):
    """
    Load an existing trained CNN or ResNet18 checkpoint.
    No training or weight modification happens here.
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

    state_dict = checkpoint.get(
        "state_dict",
        checkpoint.get("model_state_dict", checkpoint)
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print(f"[MODEL] Loaded: {model_name}")
    print(f"[MODEL] Device: {device}")

    return model, device


# =====================================================
# 3. IMAGE PREPARATION
# =====================================================

def prepare_for_model(digit_img):
    """
    Prepare one normalized digit for CNN prediction.

    Expected:
        28x28 uint8
        White digit on black background.
    """

    img = np.asarray(digit_img)

    if img.ndim != 2:
        raise ValueError(
            "Digit image must be a 2D grayscale image."
        )

    if img.shape != (28, 28):
        raise ValueError(
            f"Expected 28x28 image, received {img.shape}"
        )

    img = np.clip(
        img,
        0,
        255
    ).astype(np.uint8)

    # Invert only if the trained model expects black digits
    # on a white background.
    if not MODEL_EXPECTS_WHITE_ON_BLACK:
        img = 255 - img

    return img


# =====================================================
# 4. PREDICT ONE DIGIT
# =====================================================

@torch.inference_mode()
def predict_array(image_array, model, device):
    """
    Predict one individual 28x28 digit.

    Returns:
        label
        confidence
        class probabilities
    """

    image_array = np.asarray(image_array)

    if image_array.ndim != 2:
        raise ValueError(
            "Model input must be a grayscale image."
        )

    if image_array.shape != (28, 28):
        raise ValueError(
            f"Expected 28x28 image, received {image_array.shape}"
        )

    image_array = np.clip(
        image_array,
        0,
        255
    ).astype(np.uint8)

    # Apply the same normalization used during training.
    tensor = TRANSFORM(image_array)

    tensor = tensor.unsqueeze(0).to(device)

    # CNN forward pass
    logits = model(tensor)

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    confidence, label = probabilities.max(dim=0)

    return (
        int(label.item()),
        float(confidence.item()),
        probabilities.cpu().tolist()
    )


# =====================================================
# 5. RGB / BGR CONVERSION
# =====================================================

def prepare_input_image(image, is_rgb=False):
    """
    Convert incoming image to BGR when necessary.

    is_rgb=True:
        Input is RGB or RGBA.

    is_rgb=False:
        Input is BGR, BGRA or grayscale.
    """

    if image is None:
        raise ValueError("Input image is empty.")

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if is_rgb:

        if image.ndim == 3 and image.shape[2] == 3:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

        elif image.ndim == 3 and image.shape[2] == 4:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGBA2BGRA
            )

    return image


# =====================================================
# 6. PREDICT COMPLETE IMAGE
# =====================================================

def predict_digits(
    image,
    model,
    device,
    reading_order="ltr",
    is_rgb=False,
    ink_mode="dark",
    min_area=4
):
    """
    Complete recognition pipeline.

    Steps:
        1. Prepare image color format.
        2. Extract ink using selected ink mode.
        3. Segment individual digits.
        4. Normalize each digit to 28x28.
        5. Predict using the existing CNN.

    ink_mode:
        "blue" = blue ballpoint pen.
        "dark" = black ink or printed digits.

    Returns:
        text, results, digits, binary
    """

    if reading_order not in ("ltr", "rtl"):
        raise ValueError(
            "reading_order must be 'ltr' or 'rtl'."
        )

    if ink_mode not in ("blue", "dark"):
        raise ValueError(
            "ink_mode must be 'blue' or 'dark'."
        )

    # 1. Convert image to BGR if required.
    image_bgr = prepare_input_image(
        image,
        is_rgb=is_rgb
    )

    # 2. Segment the image.
    digits, binary = segment_digits(
        image_bgr,
        reading_order=reading_order,
        min_area=min_area,
        ink_mode=ink_mode
    )

    results = []

    # 3. Recognize each detected digit.
    for index, item in enumerate(digits):

        digit_image = prepare_for_model(
            item["image"]
        )

        label, confidence, probabilities = predict_array(
            digit_image,
            model,
            device
        )

        results.append({
            "index": index + 1,
            "box": item["box"],
            "label": label,
            "confidence": confidence,
            "probabilities": probabilities
        })

    # Keep the output as class indices (0-9).
    text = "".join(
        str(result["label"])
        for result in results
    )

    print(
        f"[RECOGNITION] Detected: {len(digits)} | "
        f"Predicted: {text}"
    )

    return text, results, digits, binary


# =====================================================
# 7. TESTING
# =====================================================

if __name__ == "__main__":

    MODEL_NAME = "cnn"

    CHECKPOINT_PATH = "artifacts/cnn_augmented_best.pth"

    IMAGE_PATH = "path/to/image.png"

    # Choose:
    # "blue" for blue ballpoint pen.
    # "dark" for black ink or printed digits.
    INK_MODE = "blue"

    READING_ORDER = "ltr"

    # Load existing trained model.
    model, device = load_model(
        MODEL_NAME,
        CHECKPOINT_PATH
    )

    # Read image as BGR.
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {IMAGE_PATH}"
        )

    # Run complete recognition pipeline.
    text, results, digits, binary = predict_digits(
        image,
        model,
        device,
        reading_order=READING_ORDER,
        is_rgb=False,
        ink_mode=INK_MODE
    )

    print("\nFinal Prediction:", text)
    print("Detected Digits:", len(digits))

    for result in results:

        print(
            f"Digit {result['index']} | "
            f"Prediction: {result['label']} | "
            f"Confidence: {result['confidence']:.2%} | "
            f"Box: {result['box']}"
        )

    # Display segmentation result.
    cv2.imshow("Thresholded Image", binary)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
