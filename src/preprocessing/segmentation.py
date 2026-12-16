
import cv2
import numpy as np

from .image_ops import normalize_digit


def get_ink_mask(image):
    """
    Extract blue ballpoint ink from a BGR image.
    Red ruled lines and neutral paper are excluded.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "A color BGR image is required to separate blue ink."
        )

    b = image[:, :, 0].astype(np.int16)
    r = image[:, :, 2].astype(np.int16)

    # Blue ink has a stronger blue channel than red.
    blue_difference = b - r

    # Keep blue-dominant pixels only.
    mask = np.where(
        blue_difference >= 10,
        255,
        0
    ).astype(np.uint8)

    # Remove tiny color noise without deleting thin digit strokes.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 3:
            clean[labels == i] = 255

    print(
        "[BLUE MASK]",
        "B-R range:",
        int(blue_difference.min()),
        int(blue_difference.max()),
        "| Ink pixels:",
        int(np.count_nonzero(clean))
    )

    return clean


def merge_close_segments(segments, max_gap):
    """Merge small horizontal gaps inside the same handwritten digit."""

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


def get_vertical_segments(mask, digit_height):
    """Find digit regions using vertical projection."""

    projection = np.count_nonzero(mask, axis=0)

    active = projection > 0

    segments = []
    start = None

    for x in range(len(active)):

        if active[x] and start is None:
            start = x

        elif not active[x] and start is not None:
            segments.append([start, x])
            start = None

    if start is not None:
        segments.append([start, len(active)])

    # Merge only very small gaps.
    max_gap = max(2, int(digit_height * 0.015))

    return merge_close_segments(segments, max_gap)


def segment_digits(image, reading_order="ltr", min_area=3):

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    img_h, img_w = image.shape[:2]

    # 1. Extract blue ink directly from the original color image.
    clean = get_ink_mask(image)

    # 2. Check whether any blue ink was detected.
    coordinates = cv2.findNonZero(clean)

    if coordinates is None:
        print("[SEGMENTATION] No blue ink detected.")
        return [], clean

    # 3. Find the area containing the writing.
    bx, by, bw, bh = cv2.boundingRect(coordinates)

    roi = clean[
        by:by + bh,
        bx:bx + bw
    ]

    if bh < 5 or bw < 2:
        return [], clean

    # 4. Vertical projection.
    segments = get_vertical_segments(roi, bh)

    if not segments:
        return [], clean

    boxes = []

    # 5. Build one bounding box per horizontal segment.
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

        crop = region[y0:y1, :]

        ink_pixels = int(np.count_nonzero(crop))

        if ink_pixels < min_area:
            continue

        width = x1 - x0
        height = y1 - y0

        if width < 1 or height < 3:
            continue

        boxes.append([
            bx + x0,
            by + y0,
            width,
            height
        ])

    if not boxes:
        return [], clean

    # 6. Sort according to the selected reading order.
    boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 7. Crop and normalize each digit.
    digits = []

    for x, y, w, h in boxes:

        pad = max(
            3,
            int(0.12 * max(w, h))
        )

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)

        x1 = min(img_w, x + w + pad)
        y1 = min(img_h, y + h + pad)

        crop = clean[y0:y1, x0:x1]

        if crop.size == 0:
            continue

        # Diagnostic information for each crop.
        print(
            "[RAW CROP]",
            "dtype:", crop.dtype,
            "min:", int(crop.min()),
            "max:", int(crop.max()),
            "ink pixels:", int(np.count_nonzero(crop)),
            "ink ratio:", round(float(np.mean(crop > 127)), 4)
        )

        normalized = normalize_digit(
            crop,
            size=28,
            padding=4
        )

        print(
            "[NORMALIZED]",
            "min:", int(normalized.min()),
            "max:", int(normalized.max()),
            "ink ratio:", round(float(np.mean(normalized > 127)), 4)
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

    print("[SEGMENTATION] Total:", len(digits))

    return digits, clean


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
