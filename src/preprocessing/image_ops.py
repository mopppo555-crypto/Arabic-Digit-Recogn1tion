# image_ops.py
import cv2
import numpy as np


def normalize_digit(binary, size=28, padding=4, thin=False):
    """
    Convert one digit into a centered size x size image.
    White digit on black background, MNIST-style:
    scaled to fit inside the padded area, then centered by center of mass.
    """

    if binary is None:
        raise ValueError("Image is empty.")

    binary = np.asarray(binary)

    if binary.ndim != 2:
        raise ValueError("Expected grayscale image.")

    binary = np.where(binary > 0, 255, 0).astype(np.uint8)

    # Optional stroke thinning, useful for thick strokes such as a heavy zero
    if thin:
        binary = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)

    coords = cv2.findNonZero(binary)

    if coords is None:
        return np.zeros((size, size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    crop = binary[y:y + h, x:x + w]

    target_size = size - 2 * padding
    scale = target_size / max(w, h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=interpolation
    )

    canvas = np.zeros((size, size), dtype=np.uint8)

    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    # Center by center of mass (MNIST-style)
    m = cv2.moments(canvas, binaryImage=True)

    if m["m00"] > 0:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]

        shift_x = int(round(size / 2 - cx))
        shift_y = int(round(size / 2 - cy))

        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(
            canvas,
            M,
            (size, size),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

    return canvas


def preprocess_image(image, size=28, padding=4, thin=False):
    """
    Preprocess a single handwritten digit image.
    """

    if image is None:
        raise ValueError("Could not read image.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if gray.max() == gray.min():
        return np.zeros((size, size), dtype=np.uint8)

    # Detect background from image borders
    border = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1]
    ])

    if np.median(border) > 127:
        threshold_type = cv2.THRESH_BINARY_INV
    else:
        threshold_type = cv2.THRESH_BINARY

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        threshold_type + cv2.THRESH_OTSU
    )

    return normalize_digit(binary, size, padding, thin=thin)