
import cv2
import numpy as np

from .image_ops import normalize_digit


def prepare_ink_image(image):
    """
    تجهيز الصورة وإزالة الخطوط الحمراء من الورقة.
    الصورة الداخلة من app.py بنظام BGR.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 2:
        return image.copy()

    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Unsupported image format.")

    # تحويل الصورة إلى Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # تحويل الصورة إلى HSV لاكتشاف اللون الأحمر
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0, 18, 40])
    upper_red1 = np.array([12, 255, 255])

    lower_red2 = np.array([168, 18, 40])
    upper_red2 = np.array([180, 255, 255])

    red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = cv2.bitwise_or(red1, red2)

    # اكتشاف البكسلات التي يغلب عليها اللون الأحمر
    b, g, r = cv2.split(image)

    red_dominance = (
        (r.astype(np.int16) -
         np.maximum(g, b).astype(np.int16) > 8)
        & (r > 60)
    )

    red_dominance = (
        red_dominance.astype(np.uint8) * 255
    )

    red_mask = cv2.bitwise_or(
        red_mask,
        red_dominance
    )

    # توسيع بسيط للقناع لإزالة حواف الخطوط الحمراء
    kernel = np.ones((3, 3), np.uint8)

    red_mask = cv2.dilate(
        red_mask,
        kernel,
        iterations=1
    )

    # تحويل الخطوط الحمراء إلى خلفية بيضاء
    gray[red_mask > 0] = 255

    return gray


def remove_small_noise(binary, min_area=12):
    """
    إزالة الأجزاء الصغيرة جدًا.
    """

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    clean = np.zeros_like(binary)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            clean[labels == i] = 255

    return clean


def merge_close_segments(segments, max_gap):
    """
    دمج أجزاء الرقم الواحد عندما تكون بينها فجوة صغيرة.
    """

    if not segments:
        return []

    merged = [list(segments[0])]

    for start, end in segments[1:]:

        previous_end = merged[-1][1]

        if start - previous_end <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])

    return merged


def get_vertical_segments(binary):
    """
    استخراج الأرقام باستخدام Vertical Projection.
    """

    height, width = binary.shape

    # عدد نقاط الحبر في كل عمود
    projection = np.count_nonzero(binary, axis=0)

    active_columns = projection > 0

    segments = []
    start = None

    for x in range(width):

        if active_columns[x] and start is None:
            start = x

        elif not active_columns[x] and start is not None:
            segments.append([start, x])
            start = None

    if start is not None:
        segments.append([start, width])

    # دمج الفجوات الصغيرة داخل الرقم الواحد
    max_gap = max(2, int(height * 0.04))

    segments = merge_close_segments(
        segments,
        max_gap
    )

    return segments


def segment_digits(image, reading_order="ltr", min_area=12):

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    img_h, img_w = image.shape[:2]

    # 1. تجهيز الحبر وإزالة الخطوط الحمراء
    gray = prepare_ink_image(image)

    # 2. تقليل التشويش
    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    # 3. معالجة اختلاف الإضاءة
    sigma = max(
        10.0,
        min(40.0, min(img_h, img_w) * 0.015)
    )

    background = cv2.GaussianBlur(
        blurred,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    background = np.maximum(background, 1)

    normalized = cv2.divide(
        blurred,
        background,
        scale=255
    )

    # 4. Otsu Thresholding
    _, binary = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 5. استخدام Adaptive Threshold عند الحاجة
    foreground_ratio = (
        np.count_nonzero(binary) / binary.size
    )

    if foreground_ratio < 0.0002 or foreground_ratio > 0.30:

        block_size = int(min(img_h, img_w) * 0.05)
        block_size = max(31, min(101, block_size))

        if block_size % 2 == 0:
            block_size += 1

        binary = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            8
        )

    # 6. إزالة التشويش
    clean = remove_small_noise(
        binary,
        min_area=min_area
    )

    # 7. تحديد منطقة الكتابة
    coordinates = cv2.findNonZero(clean)

    if coordinates is None:
        return [], clean

    bx, by, bw, bh = cv2.boundingRect(coordinates)

    roi = clean[
        by:by + bh,
        bx:bx + bw
    ]

    if bh < 5 or bw < 2:
        return [], clean

    # 8. تقسيم الأرقام باستخدام Vertical Projection
    segments = get_vertical_segments(roi)

    if not segments:
        return [], clean

    boxes = []

    # 9. استخراج Bounding Boxes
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

        w = x1 - x0
        h = y1 - y0

        # استبعاد الأجزاء الصغيرة جدًا
        if h < max(5, int(0.30 * bh)):
            continue

        if w < 2:
            continue

        boxes.append([
            bx + x0,
            by + y0,
            w,
            h
        ])

    if not boxes:
        return [], clean

    # 10. ترتيب الأرقام حسب اتجاه القراءة
    boxes.sort(
        key=lambda box: box[0] + box[2] / 2,
        reverse=(reading_order == "rtl")
    )

    # 11. Crop and Normalize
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

        normalized_digit = normalize_digit(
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
            "image": normalized_digit
        })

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
