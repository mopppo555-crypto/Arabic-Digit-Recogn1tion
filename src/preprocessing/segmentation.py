
import cv2
import numpy as np

from .image_ops import normalize_digit


def get_ink_mask(image):
    """
    Extract blue ballpoint ink from an original BGR image.
    Excludes red rules and low-saturation gray/blue paper shadows.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A color BGR image is required.")

    # Extract HSV channels
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Extract BGR channels
    b = image[:, :, 0].astype(np.int16)
    r = image[:, :, 2].astype(np.int16)

    blue_difference = b - r

    # Blue hue range in OpenCV HSV (0-179)
    blue_hue = (
        (h >= 80) &
        (h <= 145)
    )

    # Real blue ink is usually more saturated than paper shadows.
    sufficient_saturation = s >= 40

    # Exclude very dark sensor noise.
    sufficient_brightness = v >= 20

    # Confirm blue dominance over red.
    blue_dominance = blue_difference >= 8

    mask = (
        blue_hue &
        sufficient_saturation &
        sufficient_brightness &
        blue_dominance
    )

    mask = (mask.astype(np.uint8) * 255)

    # Remove very small isolated color noise.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= 4:
            clean[labels == i] = 255

    ink_ratio = np.count_nonzero(clean) / clean.size

    print(
        f"[BLUE MASK] Ink ratio: {ink_ratio:.4f} "
        f"| Ink pixels: {np.count_nonzero(clean)}"
    )

    return clean


def merge_close_segments(segments, max_gap):
    """Merge small horizontal gaps inside a handwritten digit."""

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

    # Ignore isolated pixels in a column.
    threshold = max(
        1,
        int(digit_height * 0.01)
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
        segments.append([start, len(active)])

    # Merge small gaps within the same digit.
    max_gap = max(
        2,
        int(digit_height * 0.02)
    )

    return merge_close_segments(segments, max_gap)


def is_valid_crop(crop):
    """
    Reject empty crops and large solid mask artifacts.
    Keep thin handwritten digits such as ١.
    """

    if crop is None or crop.size == 0:
        return False

    ink_pixels = np.count_nonzero(crop)

    if ink_pixels < 6:
        return False

    ink_ratio = ink_pixels / crop.size

    if ink_ratio > 0.60:
        return False

    return True


def segment_digits(image, reading_order="ltr", min_area=4):

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    img_h, img_w = image.shape[:2]

    # 1. Extract blue ink only.
    clean = get_ink_mask(image)

    # 2. Find all remaining ink pixels.
    coordinates = cv2.findNonZero(clean)

    if coordinates is None:
        return [], clean

    # 3. Find the writing region.
    bx, by, bw, bh = cv2.boundingRect(coordinates)

    # Reject a mask that covers an unusually large part of the page.
    # This prevents sending a paper-sized artifact to the CNN.
    total_ink_ratio = np.count_nonzero(clean) / clean.size

    if total_ink_ratio > 0.18:
        print("[SEGMENTATION] Mask rejected: too much foreground.")
        return [], np.zeros_like(clean)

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

    # 5. Create bounding boxes.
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

        # Reject lines extending over most of the page height.
        if height > 0.65 * img_h:
            continue

        # Reject unusually wide regions.
        if width > 0.35 * img_w:
            continue

        boxes.append([
            bx + start,
            by + y0,
            width,
            height
        ])

    if not boxes:
        return [], clean

    # 6. Sort according to reading order.
    boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 7. Crop, validate and normalize.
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

    print(f"[SEGMENTATION] Detected: {len(digits)}")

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

def get_ink_mask_auto(image):
    """
    Automatically select the correct preprocessing method:
    Blue pen -> Blue color mask.
    Black ink / printed digits -> Grayscale + Otsu.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    # Handle grayscale images
    if image.ndim == 2:
        gray = image.copy()
        blue_ratio = 0.0

    else:
        if image.shape[2] == 4:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

        # Try blue ink extraction
        blue_mask = get_ink_mask(image)

        blue_ratio = (
            np.count_nonzero(blue_mask) / blue_mask.size
        )

        # Use blue mask only when the detected amount is plausible.
        if 0.0002 <= blue_ratio <= 0.08:
            print("[INPUT MODE] Blue pen")
            return blue_mask

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    # Fallback for black handwriting and printed digits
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

    print("[INPUT MODE] Black ink / Printed")

    return binary

    return output
