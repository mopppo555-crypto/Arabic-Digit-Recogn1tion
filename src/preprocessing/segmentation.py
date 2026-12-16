
import cv2
import numpy as np

from .image_ops import normalize_digit


# ============================================================
# 1. IMAGE CONVERSION
# ============================================================

def to_bgr(image):
    """Return an 8-bit, three-channel BGR image."""

    if image is None:
        raise ValueError("Input image is empty.")

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Input image is empty.")

    if image.dtype != np.uint8:

        if (
            np.issubdtype(image.dtype, np.floating)
            and image.size
            and image.max() <= 1.0
        ):
            image = image * 255.0

        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR
        )

    if image.ndim != 3:
        raise ValueError(
            f"Unsupported image shape: {image.shape}"
        )

    if image.shape[2] == 4:

        # Composite transparency over white.
        bgr = image[:, :, :3].astype(np.float32)

        alpha = (
            image[:, :, 3:4].astype(np.float32) / 255.0
        )

        return np.clip(
            bgr * alpha + 255.0 * (1.0 - alpha),
            0,
            255
        ).astype(np.uint8)

    if image.shape[2] != 3:
        raise ValueError(
            f"Unsupported image channels: {image.shape[2]}"
        )

    return image.copy()


# ============================================================
# 2. AUTOMATIC THRESHOLD HELPER
# ============================================================

def otsu_threshold_from_positive(values, floor):
    """
    Estimate a threshold using positive foreground-contrast values.
    """

    values = np.asarray(
        values,
        dtype=np.uint8
    )

    positive = values[values > 0]

    if positive.size < 20:
        return int(floor)

    otsu, _ = cv2.threshold(
        positive.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return max(
        int(floor),
        int(round(otsu))
    )


# ============================================================
# 3. REMOVE LONG RULED LINES
# ============================================================

def remove_long_ruled_lines(mask):
    """
    Remove long straight notebook rules.

    Horizontal lines are removed when sufficiently long.

    Vertical lines are removed only near the page edges,
    because internal vertical strokes may be digit ١.
    """

    height, width = mask.shape

    result = mask.copy()

    # Remove long horizontal notebook rules.
    if width >= 80:

        horizontal_length = min(
            width,
            max(45, int(width * 0.18))
        )

        horizontal_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (horizontal_length, 1)
        )

        horizontal_lines = cv2.morphologyEx(
            result,
            cv2.MORPH_OPEN,
            horizontal_kernel
        )

        result = cv2.subtract(
            result,
            horizontal_lines
        )

    # Remove long vertical page borders near left/right edges only.
    if height >= 100 and width >= 40:

        vertical_length = min(
            height,
            max(60, int(height * 0.55))
        )

        vertical_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, vertical_length)
        )

        vertical_lines = cv2.morphologyEx(
            result,
            cv2.MORPH_OPEN,
            vertical_kernel
        )

        edge_band = max(
            3,
            int(width * 0.025)
        )

        edge_mask = np.zeros_like(result)

        edge_mask[:, :edge_band] = 255
        edge_mask[:, width - edge_band:] = 255

        edge_vertical_lines = cv2.bitwise_and(
            vertical_lines,
            edge_mask
        )

        result = cv2.subtract(
            result,
            edge_vertical_lines
        )

    return result


# ============================================================
# 4. AUTOMATIC INK EXTRACTION
# ============================================================

def get_automatic_ink_mask(image):
    """
    Automatically extract dark or colored ink.

    Supports:
        - Blue pen
        - Black pen
        - Red pen
        - Other colored pens
        - Printed dark digits

    No manual ink-color selection is required.

    The method compares image pixels with a locally estimated
    paper/background color and illumination.
    """

    image_bgr = to_bgr(image)

    height, width = image_bgr.shape[:2]

    # 1. Reduce small image noise.
    blurred = cv2.GaussianBlur(
        image_bgr,
        (3, 3),
        0
    )

    # 2. Estimate local background and illumination.
    sigma = max(
        12.0,
        min(
            55.0,
            min(height, width) * 0.02
        )
    )

    background = cv2.GaussianBlur(
        blurred,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    # 3. Detect dark writing relative to local background.
    gray = cv2.cvtColor(
        blurred,
        cv2.COLOR_BGR2GRAY
    ).astype(np.int16)

    background_gray = cv2.cvtColor(
        background,
        cv2.COLOR_BGR2GRAY
    ).astype(np.int16)

    darkness = np.clip(
        background_gray - gray,
        0,
        255
    ).astype(np.uint8)

    dark_threshold = otsu_threshold_from_positive(
        darkness,
        floor=18
    )

    dark_mask = np.where(
        darkness >= dark_threshold,
        255,
        0
    ).astype(np.uint8)

    # 4. Detect colored writing using Lab color difference.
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

    color_distance = np.clip(
        color_distance,
        0,
        255
    ).astype(np.uint8)

    color_threshold = otsu_threshold_from_positive(
        color_distance,
        floor=14
    )

    color_mask = np.where(
        color_distance >= color_threshold,
        255,
        0
    ).astype(np.uint8)

    # 5. Combine dark and colored foreground.
    mask = cv2.bitwise_or(
        dark_mask,
        color_mask
    )

    # 6. Remove long notebook rules and page-edge borders.
    mask = remove_long_ruled_lines(mask)

    # 7. Repair tiny gaps in pen strokes.
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=1
    )

    # 8. Remove tiny isolated speckles.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    min_component_area = max(
        3,
        int(height * width * 0.0000005)
    )

    for index in range(1, count):

        area = stats[
            index,
            cv2.CC_STAT_AREA
        ]

        if area >= min_component_area:
            clean[labels == index] = 255

    # 9. Reject implausibly large foreground masks.
    ink_ratio = (
        np.count_nonzero(clean) / float(clean.size)
    )

    print(
        f"[AUTO MASK] Foreground ratio: {ink_ratio:.5f}"
    )

    if ink_ratio > 0.35:

        print(
            "[AUTO MASK] Rejected: "
            "foreground mask is too large."
        )

        return np.zeros_like(clean)

    return clean


# ============================================================
# 5. INK MASK INTERFACE
# ============================================================

def get_ink_mask(image, ink_mode="auto"):
    """
    Automatic ink detection interface.

    ink_mode='auto' is the only supported mode.
    """

    if ink_mode != "auto":
        raise ValueError(
            "Only ink_mode='auto' is supported."
        )

    return get_automatic_ink_mask(image)


# ============================================================
# 6. MERGE SMALL HORIZONTAL GAPS
# ============================================================

def merge_close_segments(segments, max_gap):
    """
    Merge small horizontal gaps between connected parts.
    """

    if not segments:
        return []

    merged = [
        list(segments[0])
    ]

    for start, end in segments[1:]:

        gap = start - merged[-1][1]

        if gap <= max_gap:

            merged[-1][1] = end

        else:

            merged.append([
                start,
                end
            ])

    return merged


# ============================================================
# 7. VERTICAL PROJECTION SEGMENTATION
# ============================================================

def get_vertical_segments(mask, digit_height):
    """
    Find horizontal digit candidates using vertical projection.
    """

    projection = np.count_nonzero(
        mask,
        axis=0
    )

    column_threshold = max(
        1,
        int(round(digit_height * 0.004))
    )

    active = projection >= column_threshold

    segments = []
    start = None

    for x, is_active in enumerate(active):

        if is_active and start is None:

            start = x

        elif not is_active and start is not None:

            segments.append([
                start,
                x
            ])

            start = None

    if start is not None:

        segments.append([
            start,
            len(active)
        ])

    # Merge only tiny interruptions.
    max_gap = max(
        1,
        int(round(digit_height * 0.006))
    )

    return merge_close_segments(
        segments,
        max_gap
    )


# ============================================================
# 8. VALIDATE DIGIT CROP
# ============================================================

def is_valid_crop(crop):
    """
    Reject empty or almost completely filled crops.
    """

    if crop is None or crop.size == 0:
        return False

    ink_pixels = int(
        np.count_nonzero(crop)
    )

    if ink_pixels < 5:
        return False

    ink_ratio = (
        ink_pixels / float(crop.size)
    )

    if ink_ratio > 0.80:
        return False

    return True


# ============================================================
# 9. MAIN SEGMENTATION FUNCTION
# ============================================================

def segment_digits(
    image,
    reading_order="ltr",
    min_area=4,
    ink_mode="auto"
):
    """
    Segment one horizontal row of handwritten or printed digits.

    Returns:
        digits:
            List of dictionaries containing:
                box
                image (28x28 uint8)

        clean:
            Binary image containing extracted ink.

    Note:
        Touching digits may require a dedicated split algorithm.
        This projection approach does not guarantee separation
        when there is no visible gap between neighboring digits.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if reading_order not in ("ltr", "rtl"):
        raise ValueError(
            "reading_order must be 'ltr' or 'rtl'."
        )

    image_bgr = to_bgr(image)

    image_h, image_w = image_bgr.shape[:2]

    # 1. Automatic ink extraction.
    clean = get_ink_mask(
        image_bgr,
        ink_mode=ink_mode
    )

    coordinates = cv2.findNonZero(clean)

    if coordinates is None:

        print(
            "[SEGMENTATION] No foreground detected."
        )

        return [], clean

    foreground_ratio = (
        np.count_nonzero(clean) / float(clean.size)
    )

    if foreground_ratio > 0.35:

        print(
            "[SEGMENTATION] Rejected: "
            "foreground covers too much of image."
        )

        return [], np.zeros_like(clean)

    # 2. Find the writing area.
    bx, by, bw, bh = cv2.boundingRect(
        coordinates
    )

    if bh < 5 or bw < 2:
        return [], clean

    roi = clean[
        by:by + bh,
        bx:bx + bw
    ]

    # 3. Vertical projection.
    segments = get_vertical_segments(
        roi,
        bh
    )

    if not segments:
        return [], clean

    candidate_boxes = []

    # 4. Build bounding boxes.
    for start, end in segments:

        region = roi[:, start:end]

        rows = np.where(
            np.any(region > 0, axis=1)
        )[0]

        if rows.size == 0:
            continue

        y0 = int(rows[0])
        y1 = int(rows[-1] + 1)

        x0 = int(start)
        x1 = int(end)

        crop = region[
            y0:y1,
            :
        ]

        ink_pixels = int(
            np.count_nonzero(crop)
        )

        if ink_pixels < min_area:
            continue

        width = x1 - x0
        height = y1 - y0

        if width < 2 or height < 3:
            continue

        # Reject full-page-height artifacts.
        if height > 0.85 * image_h:
            continue

        # Reject a single box spanning most of the page.
        if width > 0.50 * image_w:
            continue

        candidate_boxes.append([
            bx + x0,
            by + y0,
            width,
            height
        ])

    if not candidate_boxes:
        return [], clean

    # 5. Remove tiny detached marks relative to candidate heights.
    median_height = float(
        np.median([
            box[3]
            for box in candidate_boxes
        ])
    )

    min_height = max(
        4,
        int(round(median_height * 0.30))
    )

    candidate_boxes = [
        box
        for box in candidate_boxes
        if box[3] >= min_height
    ]

    if not candidate_boxes:
        return [], clean

    # 6. Sort according to reading direction.
    candidate_boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 7. Crop and normalize.
    digits = []

    for x, y, w, h in candidate_boxes:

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

        if normalized.dtype != np.uint8:

            normalized = np.clip(
                normalized,
                0,
                255
            ).astype(np.uint8)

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


# ============================================================
# 10. DRAW DETECTED BOXES
# ============================================================

def draw_boxes(image, digits):
    """
    Draw a rectangle around every detected digit.
    """

    output = to_bgr(image)

    for index, item in enumerate(digits):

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
            str(index + 1),
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 180, 0),
            1
        )

    return output
