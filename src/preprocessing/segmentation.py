
import cv2
import numpy as np

from .image_ops import normalize_digit


# =====================================================
# 1. IMAGE CONVERSION
# =====================================================

def to_bgr(image):
    """
    Convert an input image to uint8 BGR.
    Supports grayscale, BGR and BGRA.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0:
            image = image * 255.0

        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim != 3:
        raise ValueError("Unsupported image dimensions.")

    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0

        image = (
            bgr * alpha + 255.0 * (1.0 - alpha)
        ).astype(np.uint8)

    elif image.shape[2] != 3:
        raise ValueError("Unsupported number of image channels.")

    return image.copy()


# =====================================================
# 2. NOISE REMOVAL
# =====================================================

def remove_small_components(mask, min_area=4):
    """
    Remove very small isolated components.
    Input and output are binary uint8 images (0 or 255).
    """

    mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            clean[labels == i] = 255

    return clean


# =====================================================
# 3. BLUE PEN EXTRACTION
# =====================================================

def get_blue_ink_mask(image_bgr):
    """
    Extract blue ballpoint ink.
    Excludes red ruled lines and low-saturation paper shadows.
    """

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(hsv)

    b = image_bgr[:, :, 0].astype(np.int16)
    r = image_bgr[:, :, 2].astype(np.int16)

    # Blue hue range in OpenCV HSV
    blue_hue = (
        (h >= 80) &
        (h <= 145)
    )

    # Exclude gray paper and weak color shadows
    sufficient_saturation = s >= 40

    # Exclude extremely dark noise
    sufficient_brightness = v >= 20

    # Blue channel should dominate red
    blue_dominance = (b - r) >= 8

    mask = (
        blue_hue &
        sufficient_saturation &
        sufficient_brightness &
        blue_dominance
    )

    mask = (mask.astype(np.uint8) * 255)

    return remove_small_components(
        mask,
        min_area=4
    )


# =====================================================
# 4. BLACK INK / PRINTED EXTRACTION
# =====================================================

def get_dark_ink_mask(image_bgr):
    """
    Extract black handwritten ink or printed digits.
    Assumes dark foreground on a light background.
    """

    gray = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    foreground_ratio = (
        np.count_nonzero(binary) / binary.size
    )

    # Correct accidental background inversion
    if foreground_ratio > 0.50:
        binary = cv2.bitwise_not(binary)

    # Adaptive fallback for uneven lighting
    if np.count_nonzero(binary) == 0 and (
        int(gray.max()) - int(gray.min()) > 20
    ):

        block_size = min(
            101,
            max(31, (min(gray.shape) // 15) | 1)
        )

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            10
        )

    return remove_small_components(
        binary,
        min_area=4
    )


# =====================================================
# 5. SELECT INPUT MODE
# =====================================================

def get_ink_mask(image, ink_mode="dark"):
    """
    ink_mode:
        blue = blue ballpoint pen
        dark = black ink or printed digits
    """

    image_bgr = to_bgr(image)

    if ink_mode == "blue":

        mask = get_blue_ink_mask(image_bgr)

    elif ink_mode == "dark":

        mask = get_dark_ink_mask(image_bgr)

    else:

        raise ValueError(
            "ink_mode must be 'blue' or 'dark'."
        )

    ratio = np.count_nonzero(mask) / mask.size

    print(
        f"[INPUT MODE] {ink_mode} | "
        f"Ink ratio: {ratio:.4f}"
    )

    return mask


# =====================================================
# 6. MERGE HORIZONTAL GAPS
# =====================================================

def merge_close_segments(segments, max_gap):
    """
    Merge small horizontal gaps inside a handwritten digit.
    """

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
# 7. VERTICAL PROJECTION
# =====================================================

def get_vertical_segments(mask, digit_height):
    """
    Find candidate digits using vertical projection.
    """

    projection = np.count_nonzero(
        mask,
        axis=0
    )

    threshold = max(
        1,
        int(round(digit_height * 0.01))
    )

    active_columns = projection >= threshold

    segments = []
    start = None

    for x in range(len(active_columns)):

        if active_columns[x] and start is None:

            start = x

        elif not active_columns[x] and start is not None:

            segments.append([start, x])
            start = None

    if start is not None:
        segments.append([
            start,
            len(active_columns)
        ])

    # Merge only narrow gaps.
    max_gap = max(
        2,
        int(round(digit_height * 0.02))
    )

    return merge_close_segments(
        segments,
        max_gap
    )


# =====================================================
# 8. CROP VALIDATION
# =====================================================

def is_valid_crop(crop):
    """
    Reject empty or nearly solid crops.
    Do not reject thin digits only because their ink ratio is low.
    """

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
# 9. MAIN SEGMENTATION FUNCTION
# =====================================================

def segment_digits(
    image,
    reading_order="ltr",
    min_area=4,
    ink_mode="dark"
):
    """
    Segment one horizontal row of handwritten or printed digits.

    Returns:
        digits: list of dictionaries containing:
            - box
            - image (28x28 uint8)

        clean: binary image containing extracted ink.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    image_bgr = to_bgr(image)

    img_h, img_w = image_bgr.shape[:2]

    # 1. Extract ink according to selected mode
    clean = get_ink_mask(
        image_bgr,
        ink_mode=ink_mode
    )

    # 2. Reject an almost completely filled mask
    total_ink_ratio = (
        np.count_nonzero(clean) / clean.size
    )

    if total_ink_ratio > 0.35:

        print(
            "[SEGMENTATION] Rejected: "
            "foreground mask is too large."
        )

        return [], np.zeros_like(clean)

    # 3. Find foreground area
    coordinates = cv2.findNonZero(clean)

    if coordinates is None:

        print("[SEGMENTATION] No ink detected.")

        return [], clean

    bx, by, bw, bh = cv2.boundingRect(
        coordinates
    )

    if bh < 5 or bw < 2:
        return [], clean

    # This implementation expects one horizontal text line.
    roi = clean[
        by:by + bh,
        bx:bx + bw
    ]

    # 4. Vertical projection
    segments = get_vertical_segments(
        roi,
        bh
    )

    if not segments:
        return [], clean

    boxes = []

    # 5. Build bounding boxes
    for start, end in segments:

        region = roi[:, start:end]

        rows = np.where(
            np.any(region > 0, axis=1)
        )[0]

        if rows.size == 0:
            continue

        y0 = int(rows[0])
        y1 = int(rows[-1] + 1)

        width = int(end - start)
        height = int(y1 - y0)

        crop = region[y0:y1, :]

        ink_pixels = np.count_nonzero(crop)

        if ink_pixels < min_area:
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

    # 6. Sort by reading direction
    boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 7. Crop and normalize
    digits = []

    for x, y, w, h in boxes:

        # Crop the exact detected box.
        # normalize_digit adds its own internal padding.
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
        f"[SEGMENTATION] Detected: {len(digits)}"
    )

    return digits, clean


# =====================================================
# 10. DRAW DETECTED BOXES
# =====================================================

def draw_boxes(image, digits):
    """
    Draw a bounding box around each detected digit.
    """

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
