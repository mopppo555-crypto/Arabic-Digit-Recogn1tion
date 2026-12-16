WESTERN_TO_INDEX = {str(i): i for i in range(10)}
ARABIC_INDIC_TO_INDEX = {ch: i for i, ch in enumerate("٠١٢٣٤٥٦٧٨٩")}
PERSIAN_TO_INDEX = {ch: i for i, ch in enumerate("۰۱۲۳۴۵۶۷۸۹")}

def normalize_label(value):
    value = str(value).strip()
    mapping = {**WESTERN_TO_INDEX, **ARABIC_INDIC_TO_INDEX, **PERSIAN_TO_INDEX}
    if value in mapping:
        return mapping[value]
    if value.isdigit() and len(value) == 1 and int(value) in range(10):
        return int(value)
    raise ValueError(f"Unsupported class label: {value!r}")

def display_digit(index):
    return "٠١٢٣٤٥٦٧٨٩"[int(index)]
