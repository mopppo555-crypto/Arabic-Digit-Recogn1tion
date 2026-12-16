import cv2
import numpy as np

from .image_ops import normalize_digit


def get_blue_ink_mask(image):
    """
    Extract blue ballpoint ink from a BGR image.
    Excludes red ruled lines and low-saturation paper shadows.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A 3-channel BGR image is required.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    b = image[:, :, 0].astype(np.int16)
    r = image[:, :, 2].astype(np.int16)

    blue_hue = (h >= 80) & (h <= 145)
    saturated = s >= 40
    not_too_dark = v >= 20
    blue_dominant = (b - r) >= 8

    mask = (blue_hue & saturated & not_too_dark & blue_dominant)
    mask = mask.astype(np.uint8) * 255

    return remove_small_components(mask, min_area=4)


def get_dark_ink_mask(image):
    """
    Extract black ink or printed digits from a BGR or grayscale image.
    Uses Otsu thresholding on a lightly blurred grayscale image.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return remove_small_components(binary, min_area=4)


def remove_small_components(mask, min_area=4):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255

    return clean


def get_ink_mask(image, ink_mode="auto"):
    """
    Select the preprocessing method.

    ink_mode:
        "blue"  -> blue pen on paper (the ruled notebook)
        "dark"  -> black ink or printed digits
        "auto"  -> choose by blue-ink ratio (fallback only)
    """

    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if ink_mode == "blue":
        mask = get_blue_ink_mask(image)
        print("[INPUT MODE] Blue pen")
        return mask

    if ink_mode == "dark":
        mask = get_dark_ink_mask(image)
        print("[INPUT MODE] Dark / printed")
        return mask

    # auto: fallback only
    blue_mask = get_blue_ink_mask(image)
    blue_ratio = np.count_nonzero(blue_mask) / blue_mask.size

    if 0.0002 <= blue_ratio <= 0.08:
        print("[INPUT MODE] Auto -> Blue pen")
        return blue_mask

    print("[INPUT MODE] Auto -> Dark / printed")
    return get_dark_ink_mask(image)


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


def get_vertical_segments(mask, digit_height):
    projection = np.count_nonzero(mask, axis=0)
    threshold = max(1, int(digit_height * 0.01))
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

    max_gap = max(2, int(digit_height * 0.02))

    return merge_close_segments(segments, max_gap)


def is_valid_crop(crop):
    if crop is None or crop.size == 0:
        return False

    ink_pixels = np.count_nonzero(crop)

    if ink_pixels < 6:
        return False

    if ink_pixels / crop.size > 0.60:
        return False

    return True


def segment_digits(image, reading_order="ltr", min_area=4, ink_mode="auto"):
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    img_h, img_w = image.shape[:2]

    clean = get_ink_mask(image, ink_mode=ink_mode)

    coordinates = cv2.findNonZero(clean)

    if coordinates is None:
        print("[SEGMENTATION] No ink found.")
        return [], clean

    bx, by, bw, bh = cv2.boundingRect(coordinates)

    total_ink_ratio = np.count_nonzero(clean) / clean.size

    if total_ink_ratio > 0.18:
        print("[SEGMENTATION] Mask rejected: too much foreground.")
        return [], np.zeros_like(clean)

    if bh < 5 or bw < 2:
        return [], clean

    roi = clean[by:by + bh, bx:bx + bw]

    segments = get_vertical_segments(roi, bh)

    if not segments:
        return [], clean

    boxes = []

    for start, end in segments:
        region = roi[:, start:end]

        rows = np.where(np.any(region > 0, axis=1))[0]

        if rows.size == 0:
            continue

        y0 = int(rows[0])
        y1 = int(rows[-1] + 1)

        width = end - start
        height = y1 - y0

        crop = region[y0:y1, :]

        if np.count_nonzero(crop) < min_area:
            continue

        if height > 0.65 * img_h:
            continue

        if width > 0.35 * img_w:
            continue

        boxes.append([bx + start, by + y0, width, height])

    if not boxes:
        return [], clean

    boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    digits = []

    for x, y, w, h in boxes:
        pad = max(3, int(0.12 * max(w, h)))

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(img_w, x + w + pad)
        y1 = min(img_h, y + h + pad)

        crop = clean[y0:y1, x0:x1]

        if not is_valid_crop(crop):
            continue

        normalized = normalize_digit(crop, size=28, padding=4)

        digits.append({
            "box": (int(x), int(y), int(w), int(h)),
            "image": normalized
        })

    print(f"[SEGMENTATION] Detected: {len(digits)}")

    return digits, clean


def draw_boxes(image, digits):
    output = image.copy()

    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    for i, item in enumerate(digits):
        x, y, w, h = item["box"]

        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 180, 0), 2)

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
