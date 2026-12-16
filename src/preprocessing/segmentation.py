
import cv2
import numpy as np

from .image_ops import normalize_digit


# =====================================================
# 1. IMAGE CONVERSION
# =====================================================

def to_bgr(image):
    """Convert input image to uint8 BGR."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.max() <= 1:
            image = image * 255

        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim != 3:
        raise ValueError("Unsupported image dimensions.")

    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        return np.clip(
            bgr * alpha + 255 * (1 - alpha), 0, 255
        ).astype(np.uint8)

    if image.shape[2] != 3:
        raise ValueError("Unsupported image channels.")

    return image.copy()


# =====================================================
# 2. THRESHOLD HELPER
# =====================================================

def adaptive_otsu_mask(values, minimum_threshold):
    """
    Apply Otsu with a minimum threshold to avoid
    classifying tiny background variations as ink.
    """

    values = np.clip(values, 0, 255).astype(np.uint8)

    otsu_value, _ = cv2.threshold(
        values,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    threshold = max(
        int(minimum_threshold),
        int(otsu_value)
    )

    return np.where(
        values > threshold,
        255,
        0
    ).astype(np.uint8)


# =====================================================
# 3. AUTOMATIC INK AND BACKGROUND DETECTION
# =====================================================

def get_automatic_ink_mask(image):
    """
    Automatically extract dark or colored writing.

    Handles:
        - Blue pen
        - Black pen
        - Red or other colored ink
        - Printed dark digits
        - Uneven paper illumination

    Assumption:
        The paper/background is lighter than the writing.
    """

    image = to_bgr(image)

    height, width = image.shape[:2]

    # 1. Slight noise reduction
    blurred = cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )

    # 2. Estimate smooth local background
    sigma = max(
        12.0,
        min(50.0, min(height, width) * 0.02)
    )

    background = cv2.GaussianBlur(
        blurred,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    # 3. Compare original image with estimated background in Lab
    lab = cv2.cvtColor(
        blurred,
        cv2.COLOR_BGR2LAB
    ).astype(np.float32)

    background_lab = cv2.cvtColor(
        background,
        cv2.COLOR_BGR2LAB
    ).astype(np.float32)

    color_distance = np.sqrt(
        np.sum(
            (lab - background_lab) ** 2,
            axis=2
        )
    )

    # 4. Detect dark writing relative to its local background
    gray = cv2.cvtColor(
        blurred,
        cv2.COLOR_BGR2GRAY
    )

    background_gray = cv2.cvtColor(
        background,
        cv2.COLOR_BGR2GRAY
    )

    darkness = np.clip(
        background_gray.astype(np.int16)
        - gray.astype(np.int16),
        0,
        255
    ).astype(np.uint8)

    # 5. Detect colored or dark foreground
    color_mask = adaptive_otsu_mask(
        color_distance,
        minimum_threshold=12
    )

    dark_mask = adaptive_otsu_mask(
        darkness,
        minimum_threshold=18
    )

    mask = cv2.bitwise_or(
        color_mask,
        dark_mask
    )

    # 6. Remove long horizontal ruled lines
    horizontal_length = max(
        35,
        int(width * 0.18)
    )

    horizontal_length = min(
        horizontal_length,
        max(1, width - 1)
    )

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (horizontal_length, 1)
    )

    horizontal_lines = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    mask = cv2.subtract(
        mask,
        horizontal_lines
    )

    # 7. Remove very long vertical borders only near image edges.
    # Do not remove internal vertical strokes: they may be digit ١.
    vertical_length = max(
        40,
        int(height * 0.55)
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, min(vertical_length, height))
    )

    vertical_lines = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    edge_width = max(
        3,
        int(width * 0.025)
    )

    edge_mask = np.zeros_like(mask)

    edge_mask[:, :edge_width] = 255
    edge_mask[:, width - edge_width:] = 255

    edge_lines = cv2.bitwise_and(
        vertical_lines,
        edge_mask
    )

    mask = cv2.subtract(
        mask,
        edge_lines
    )

    # 8. Repair tiny gaps in strokes after line removal
    repair_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        repair_kernel
    )

    # 9. Remove tiny isolated components
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 4:
            clean[labels == i] = 255

    # 10. Reject an implausibly large foreground mask
    ink_ratio = np.count_nonzero(clean) / clean.size

    print(
        f"[AUTO DETECTION] Ink ratio: {ink_ratio:.5f}"
    )

    if ink_ratio > 0.35:
        print(
            "[WARNING] Foreground mask too large. "
            "Check the image/background."
        )

        return np.zeros_like(clean)

    return clean


# =====================================================
# 4. INK MASK INTERFACE
# =====================================================

def get_ink_mask(image, ink_mode="auto"):
    """
    Automatic mode is the default.
    The optional argument is retained for compatibility.
    """

    if ink_mode != "auto":
        raise ValueError(
            "This version supports automatic ink detection only."
        )

    return get_automatic_ink_mask(image)


# =====================================================
# 5. MERGE SMALL HORIZONTAL GAPS
# =====================================================

def merge_close_segments(segments, max_gap):

    if not segments:
        return []

    merged = [list(segments[0])]

    for start, end in segments[1:]:

        gap = start - merged[-1][1]

        if gap <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    return merged


# =====================================================
# 6. VERTICAL PROJECTION
# =====================================================

def get_vertical_segments(mask, digit_height):

    projection = np.count_nonzero(
        mask,
        axis=0
    )

    threshold = max(
        1,
        int(round(digit_height * 0.008))
    )

    active = projection >= threshold

    segments = []
    start = None

    for x in range(len(active)):

        if active[x] and start is None:
            start = x

        elif not active[x] and start is not None:
            segments.append([start, x])
            start = None

    if start is not None:
        segments.append([
            start,
            len(active)
        ])

    # Only merge very small gaps.
    max_gap = max(
        1,
        int(round(digit_height * 0.015))
    )

    return merge_close_segments(
        segments,
        max_gap
    )


# =====================================================
# 7. VALIDATE CROPS
# =====================================================

def is_valid_crop(crop):

    if crop is None or crop.size == 0:
        return False

    ink_pixels = np.count_nonzero(crop)

    if ink_pixels < 6:
        return False

    ink_ratio = ink_pixels / crop.size

    if ink_ratio > 0.75:
        return False

    return True


# =====================================================
# 8. MAIN SEGMENTATION FUNCTION
# =====================================================

def segment_digits(
    image,
    reading_order="ltr",
    min_area=4,
    ink_mode="auto"
):

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    image_bgr = to_bgr(image)

    img_h, img_w = image_bgr.shape[:2]

    # 1. Automatically detect ink and background
    clean = get_ink_mask(
        image_bgr,
        ink_mode=ink_mode
    )

    coordinates = cv2.findNonZero(clean)

    if coordinates is None:
        print("[SEGMENTATION] No writing detected.")
        return [], clean

    # 2. Find the area containing the writing
    bx, by, bw, bh = cv2.boundingRect(
        coordinates
    )

    if bh < 5 or bw < 2:
        return [], clean

    roi = clean[
        by:by + bh,
        bx:bx + bw
    ]

    # 3. Segment using vertical projection
    segments = get_vertical_segments(
        roi,
        bh
    )

    if not segments:
        return [], clean

    boxes = []

    # 4. Extract bounding boxes
    for start, end in segments:

        region = roi[:, start:end]

        rows = np.where(
            np.any(region > 0, axis=1)
        )[0]

        if rows.size == 0:
            continue

        y0 = int(rows[0])
        y1 = int(rows[-1] + 1)

        width = end - start
        height = y1 - y0

        crop = region[y0:y1, :]

        if np.count_nonzero(crop) < min_area:
            continue

        if width < 1 or height < 3:
            continue

        boxes.append([
            bx + start,
            by + y0,
            width,
            height
        ])

    if not boxes:
        return [], clean

    # 5. Sort by reading direction
    boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 6. Crop and normalize each digit
    digits = []

    for x, y, w, h in boxes:

        crop = clean[
            y:y + h,
            x:x + w
        ]

        if not is_valid_crop(crop):
            continue

        normalized = normalize_digit(
            crop,
            size=28,
            padding=4
        )

        digits.append({
            "box": (
                int(x),
                int(y),
                int(w),
                int(h)
            ),
            "image": normalized
        })

    print(
        f"[SEGMENTATION] Detected digits: {len(digits)}"
    )

    return digits, clean


# =====================================================
# 9. DRAW BOUNDING BOXES
# =====================================================

def draw_boxes(image, digits):

    output = to_bgr(image)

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
