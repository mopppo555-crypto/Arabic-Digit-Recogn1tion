
import cv2
import numpy as np

from .image_ops import normalize_digit


def remove_side_borders(gray):
    """
    Remove only dark vertical frame lines at the image edges.
    Preserve digits close to the edges.
    """

    height, width = gray.shape

    max_remove = int(width * 0.03)

    left = 0
    right = width

    # Remove dark columns from the left edge
    while left < max_remove and left < width - 1:
        if np.mean(gray[:, left]) < 35:
            left += 1
        else:
            break

    # Remove dark columns from the right edge
    removed_right = 0

    while removed_right < max_remove and right > left + 1:
        if np.mean(gray[:, right - 1]) < 35:
            right -= 1
            removed_right += 1
        else:
            break

    return gray[:, left:right], left


def segment_digits(image, reading_order="ltr", min_area=5):

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    # 1. Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2. Remove dark side borders
    gray, offset_x = remove_side_borders(gray)

    height, width = gray.shape

    # 3. Reduce noise
    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # 4. Detect background
    border = np.concatenate([
        blurred[0, :],
        blurred[-1, :],
        blurred[:, 0],
        blurred[:, -1]
    ])

    if np.median(border) > 127:
        threshold_type = cv2.THRESH_BINARY_INV
    else:
        threshold_type = cv2.THRESH_BINARY

    # 5. Apply Otsu thresholding
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        threshold_type + cv2.THRESH_OTSU
    )

    # 6. Detect connected components
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    boxes = []

    for i in range(1, count):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # Ignore very small noise
        if area < min_area:
            continue

        if w < 2 or h < 4:
            continue

        # Do not remove components touching image edges.
        # They may be real handwritten digits.
        boxes.append([x, y, w, h])

    if not boxes:
        return [], binary

    # 7. Sort from left to right or right to left
    boxes.sort(
        key=lambda b: b[0] + b[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 8. Crop and normalize each digit
    digits = []

    for x, y, w, h in boxes:

        pad = max(2, int(0.12 * max(w, h)))

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)

        x1 = min(width, x + w + pad)
        y1 = min(height, y + h + pad)

        crop = binary[y0:y1, x0:x1]

        normalized = normalize_digit(crop)

        digits.append({
            "box": (
                int(x + offset_x),
                int(y),
                int(w),
                int(h)
            ),
            "image": normalized
        })

    return digits, binary


def draw_boxes(image, digits):

    output = image.copy()

    if output.ndim == 2:
        output = cv2.cvtColor(
            output,
            cv2.COLOR_GRAY2BGR
        )

    for i, item in enumerate(digits):

        x, y, w, h = item["box"]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 180, 0),
            2
        )

        cv2.putText(
            output,
            str(i + 1),
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 180, 0),
            1
        )

    return output
