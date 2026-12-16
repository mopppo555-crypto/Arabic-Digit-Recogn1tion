
import cv2
import numpy as np

from .image_ops import normalize_digit


def get_ink_image(image):
    """
    تجهيز الصورة واستخراج الحبر.
    التطبيق الحالي يرسل الصورة بنظام BGR.
    القناة الحمراء مناسبة لإظهار الحبر الأزرق بلون داكن.
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 2:
        ink = image.copy()

    elif image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        if image.shape[2] != 3:
            raise ValueError("Unsupported image format.")

        # التطبيق يحول صورة RGB إلى BGR قبل إرسالها هنا.
        # لذلك نستخدم قناة الأحمر لإبراز القلم الأزرق.
        ink = image[:, :, 2].copy()

    else:
        raise ValueError("Unsupported image dimensions.")

    return ink.astype(np.uint8)


def remove_small_noise(binary, min_area=15):
    """
    حذف المكونات الصغيرة جدًا مع الحفاظ على أجزاء الأرقام.
    """

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    clean = np.zeros_like(binary)

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]
        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]

        if area >= min_area and width >= 2 and height >= 3:
            clean[labels == i] = 255

    return clean


def get_column_segments(binary, content_height):
    """
    استخدام Vertical Projection لتحديد مجموعات الأرقام.
    """

    # عدد نقاط الحبر في كل عمود
    projection = np.count_nonzero(binary, axis=0)

    # عتبة مرتبطة بارتفاع الأرقام، وليست ارتفاع الصورة كلها
    column_threshold = max(
        1,
        int(round(content_height * 0.008))
    )

    active = projection >= column_threshold

    # استخراج المناطق المتصلة أفقيًا
    indexes = np.flatnonzero(active)

    if len(indexes) == 0:
        return [], projection

    runs = []

    start = indexes[0]
    previous = indexes[0]

    for x in indexes[1:]:

        if x - previous > 1:
            runs.append([int(start), int(previous + 1)])
            start = x

        previous = x

    runs.append([int(start), int(previous + 1)])

    # دمج الفجوات الصغيرة داخل الرقم الواحد
    max_gap = max(
        2,
        int(round(content_height * 0.035))
    )

    merged = []

    for start, end in runs:

        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = end

        else:
            merged.append([start, end])

    return merged, projection


def split_wide_segments(segments, projection):
    """
    محاولة فصل الأرقام المتلامسة عند وجود فجوة واضحة بينهما.
    لا نقسم الرقم بالتساوي؛ نبحث عن Valley حقيقية في الإسقاط.
    """

    if len(segments) < 2:
        return segments

    widths = [end - start for start, end in segments]
    median_width = float(np.median(widths))

    if median_width <= 0:
        return segments

    # تنعيم الإسقاط لتقليل تأثير الاختلافات البسيطة
    smooth = np.convolve(
        projection.astype(np.float32),
        np.ones(5, dtype=np.float32) / 5,
        mode="same"
    )

    result = []

    for start, end in segments:

        current = [(start, end)]

        # نكرر الفصل فقط لو العرض كبير ووجدنا Valley واضحة
        changed = True

        while changed:

            changed = False
            new_parts = []

            for left, right in current:

                width = right - left

                if width < 1.75 * median_width:
                    new_parts.append((left, right))
                    continue

                min_part_width = max(
                    3,
                    int(0.55 * median_width)
                )

                search_start = left + min_part_width
                search_end = right - min_part_width

                if search_end <= search_start:
                    new_parts.append((left, right))
                    continue

                valley = search_start + int(
                    np.argmin(smooth[search_start:search_end])
                )

                left_peak = np.max(smooth[left:valley])
                right_peak = np.max(smooth[valley:right])

                valley_value = smooth[valley]
                reference_peak = min(left_peak, right_peak)

                # لا نفصل إلا عند وجود انخفاض واضح جدًا
                if (
                    reference_peak > 0
                    and valley_value <= 0.25 * reference_peak
                ):
                    new_parts.append((left, valley))
                    new_parts.append((valley, right))
                    changed = True

                else:
                    new_parts.append((left, right))

            current = new_parts

        result.extend(current)

    return [[int(s), int(e)] for s, e in result]


def segment_digits(image, reading_order="ltr", min_area=15):

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    # 1. استخراج الحبر
    ink = get_ink_image(image)

    img_h, img_w = ink.shape

    # 2. تقليل الضوضاء وتنعيم الصورة
    blurred = cv2.GaussianBlur(
        ink,
        (3, 3),
        0
    )

    # 3. معالجة اختلاف الإضاءة
    sigma = max(
        8.0,
        min(img_h, img_w) * 0.015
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

    # 4. تحويل الصورة إلى Binary
    _, binary = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 5. حذف الأجزاء الصغيرة جدًا
    clean = remove_small_noise(
        binary,
        min_area=min_area
    )

    # 6. تحديد حدود منطقة الكتابة
    coords = cv2.findNonZero(clean)

    if coords is None:
        return [], clean

    bx, by, bw, bh = cv2.boundingRect(coords)

    # قص منطقة الأرقام فقط
    roi = clean[
        by:by + bh,
        bx:bx + bw
    ]

    if bh < 5 or bw < 2:
        return [], clean

    # 7. استخراج الأجزاء باستخدام Vertical Projection
    segments, projection = get_column_segments(
        roi,
        bh
    )

    if not segments:
        return [], clean

    # 8. فصل الأرقام المتلامسة عند وجود مسافة واضحة
    segments = split_wide_segments(
        segments,
        projection
    )

    # 9. استخراج Bounding Boxes
    boxes = []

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

        width = x1 - x0
        height = y1 - y0

        # استبعاد الأجزاء القصيرة جدًا مقارنة بارتفاع الكتابة
        if height < 0.35 * bh:
            continue

        if width < 2:
            continue

        # تحويل الإحداثيات إلى الصورة الأصلية
        boxes.append([
            bx + x0,
            by + y0,
            width,
            height
        ])

    if not boxes:
        return [], clean

    # 10. ترتيب الأرقام حسب اتجاه القراءة
    boxes.sort(
        key=lambda b: b[0] + b[2] / 2,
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

        normalized_digit = normalize_digit(crop)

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
    """
    رسم مستطيل حول كل رقم تم اكتشافه.
    """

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
