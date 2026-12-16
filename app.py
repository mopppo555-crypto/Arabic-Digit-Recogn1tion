
import hashlib
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from PIL import Image, ImageOps

from src.preprocessing.segmentation import (
    segment_digits,
    draw_boxes
)

from src.inference import (
    load_model,
    predict_array
)

from src.data.labels import display_digit

from memory_db import (
    initialize_database,
    save_prediction,
    get_all_predictions,
    delete_prediction
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Arabic AI | Digit Recognition",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL_OPTIONS = {
    "Custom CNN": (
        "cnn",
        "artifacts/cnn_best.pth"
    ),

    "Augmented CNN": (
        "cnn",
        "artifacts/cnn_augmented_best.pth"
    ),

    "ResNet18": (
        "resnet18",
        "artifacts/resnet18_best.pth"
    ),
}


@st.cache_resource(show_spinner=False)
def get_cached_model(model_name, model_path):
    """
    Load the selected model once and reuse it
    across Streamlit reruns.
    """

    return load_model(
        model_name,
        model_path
    )


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Cairo', sans-serif;
}

.stApp {
    background-color: #F3F6FB;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #10243E 0%,
        #1D4772 100%
    );
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #B9CBE0;
    border-radius: 9px;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] * {
    color: #17365D !important;
}

div[data-baseweb="popover"] ul {
    background-color: #FFFFFF;
}

div[data-baseweb="popover"] li {
    color: #17365D !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background-color: rgba(255,255,255,0.07);
    border-radius: 9px;
    padding: 8px 12px;
    margin-bottom: 6px;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #17365D;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #17365D;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #DFE7F1;
    box-shadow: 0 4px 14px rgba(23,54,93,0.06);
    min-height: 125px;
}

.metric-label {
    color: #718096;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #17365D;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.result-box {
    background: linear-gradient(
        135deg,
        #17365D,
        #2878C8
    );
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    color: white;
    margin-top: 15px;
}

.result-number {
    font-size: 45px;
    font-weight: 800;
    letter-spacing: 8px;
    color: #FFFFFF;
}

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 2px dashed #A9C2DF;
    border-radius: 15px;
    padding: 15px;
}

.stButton button {
    background: #2463A6;
    color: #FFFFFF;
    border-radius: 10px;
    border: none;
}

.stButton button:hover {
    background: #17365D;
    color: #FFFFFF;
}

hr {
    border-color: #DCE5F0;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("# 🔢 Arabic AI")

    st.caption(
        "Handwritten Digit Recognition"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠  Dashboard",
            "🔍  Recognition",
            "🧠  Memory Center",
            "📊  Model Evaluation",
            "ℹ️  About Project",
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    model_choice = st.selectbox(
        "Recognition Model",
        list(MODEL_OPTIONS.keys()),
        index=1,
        key="selected_model"
    )

    direction = st.radio(
        "Reading Order",
        [
            "Left to Right",
            "Right to Left"
        ],
        index=0,
        key="reading_direction"
    )

    st.divider()

    st.caption("AI Graduation Project")
    st.caption("Built with PyTorch & OpenCV")


# ============================================================
# 5. SELECTED MODEL AND SETTINGS
# ============================================================

model_key, checkpoint_path = MODEL_OPTIONS[
    model_choice
]

checkpoint = Path(checkpoint_path)

reading_order = (
    "ltr"
    if direction == "Left to Right"
    else "rtl"
)


# ============================================================
# 6. DASHBOARD PAGE
# ============================================================

if page == "🏠  Dashboard":

    st.markdown(
        '<div class="main-title">Arabic AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Welcome to Arabic-Indic Handwritten Digit Recognition System.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    metrics = [
        ("🔢", "10", "Digit Classes"),
        ("🧠", "3", "Recognition Models"),
        ("⚡", "28 × 28", "Input Image Size"),
    ]

    for col, metric in zip(
        (col1, col2, col3),
        metrics
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">
                        {metric[0]} {metric[2]}
                    </div>
                    <div class="metric-value">
                        {metric[1]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">Recognition Pipeline</div>',
        unsafe_allow_html=True
    )

    pipeline_cols = st.columns(4)

    pipeline = [
        (
            "01",
            "Image Upload",
            "Upload handwritten digits"
        ),
        (
            "02",
            "Automatic Preprocessing",
            "Detect ink and background"
        ),
        (
            "03",
            "Segmentation",
            "Extract individual digits"
        ),
        (
            "04",
            "CNN Prediction",
            "Recognize Arabic digits"
        ),
    ]

    for col, item in zip(
        pipeline_cols,
        pipeline
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{item[0]}</div>
                    <h4 style="color:#17365D">{item[1]}</h4>
                    <p style="color:#718096;font-size:13px">
                        {item[2]}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.info(
        "Go to Recognition to upload an image and test the AI model."
    )


# ============================================================
# 7. RECOGNITION PAGE
# ============================================================

elif page == "🔍  Recognition":

    st.markdown(
        '<div class="main-title">Digit Recognition</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload an image containing handwritten or printed digits. '
        'Ink detection is automatic.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        f"Model: {model_choice} | "
        f"Reading Order: {direction} | "
        "Ink Detection: Automatic"
    )

    # --------------------------------------------------------
    # CHECK MODEL CHECKPOINT
    # --------------------------------------------------------

    if not checkpoint.exists():

        st.error(
            f"Model checkpoint not found: {checkpoint}"
        )

        st.stop()

    # --------------------------------------------------------
    # IMAGE UPLOAD
    # --------------------------------------------------------

    uploaded = st.file_uploader(
        "Upload your image",
        type=[
            "png",
            "jpg",
            "jpeg",
            "bmp",
            "tif",
            "tiff"
        ],
        key="recognition_upload"
    )

    if uploaded is not None:

        # ----------------------------------------------------
        # READ IMAGE
        # ----------------------------------------------------

        try:

            pil_image = ImageOps.exif_transpose(
                Image.open(uploaded)
            ).convert("RGB")

            image_rgb = np.asarray(
                pil_image
            )

            image_bgr = cv2.cvtColor(
                image_rgb,
                cv2.COLOR_RGB2BGR
            )

        except Exception as error:

            st.error(
                f"Could not read uploaded image: {error}"
            )

            st.stop()

        # ----------------------------------------------------
        # AUTOMATIC SEGMENTATION
        # ----------------------------------------------------

        try:

            with st.spinner(
                "Detecting ink and segmenting digits..."
            ):

                digits, binary = segment_digits(
                    image_bgr,
                    reading_order=reading_order,
                    min_area=4,
                    ink_mode="auto"
                )

        except Exception as error:

            st.error(
                f"Image processing failed: {error}"
            )

            st.stop()

        annotated = draw_boxes(
            image_bgr,
            digits
        )

        # ----------------------------------------------------
        # DISPLAY IMAGE PROCESSING
        # ----------------------------------------------------

        st.markdown(
            '<div class="section-title">'
            'Image Processing Results'
            '</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                pil_image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:

            st.image(
                binary,
                caption="Automatic Ink Mask",
                clamp=True,
                use_container_width=True
            )

        with col3:

            annotated_rgb = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )

            st.image(
                annotated_rgb,
                caption="Detected Digits",
                use_container_width=True
            )

        st.metric(
            "Detected Digits",
            len(digits)
        )

        # ----------------------------------------------------
        # HANDLE EMPTY SEGMENTATION RESULT
        # ----------------------------------------------------

        if not digits:

            st.error(
                "No digits were detected. "
                "Check the Automatic Ink Mask and upload a clearer image."
            )

            st.stop()

        # ----------------------------------------------------
        # LOAD MODEL
        # ----------------------------------------------------

        try:

            with st.spinner(
                "Loading recognition model..."
            ):

                model, device = get_cached_model(
                    model_key,
                    str(checkpoint)
                )

        except Exception as error:

            st.error(
                f"Could not load model: {error}"
            )

            st.stop()

        # ----------------------------------------------------
        # PREDICT INDIVIDUAL DIGITS
        # ----------------------------------------------------

        results = []
        predictions = []

        st.markdown(
            '<div class="section-title">'
            'Individual Digit Predictions'
            '</div>',
            unsafe_allow_html=True
        )

        cols = st.columns(5)

        for index, item in enumerate(digits):

            try:

                label, confidence, probabilities = predict_array(
                    item["image"],
                    model,
                    device
                )

            except Exception as error:

                st.error(
                    f"Prediction failed for digit {index + 1}: {error}"
                )

                continue

            predicted_digit = display_digit(label)

            prediction = {
                "digit": predicted_digit,
                "confidence": confidence,
            }

            predictions.append(prediction)
            results.append(predicted_digit)

            with cols[index % 5]:

                st.image(
                    item["image"],
                    caption=f"Digit {index + 1}",
                    clamp=True,
                    use_container_width=True
                )

                st.markdown(
                    f"**Prediction: {predicted_digit}**"
                )

                st.progress(
                    max(
                        0.0,
                        min(1.0, confidence)
                    )
                )

                st.caption(
                    f"Confidence: {confidence:.2%}"
                )

        # ----------------------------------------------------
        # FINAL RECOGNITION RESULT
        # ----------------------------------------------------

        if not results:

            st.error(
                "The model could not produce any predictions."
            )

            st.stop()

        final_result = "".join(results)

        st.markdown(
            '<div class="section-title">'
            'Final Recognition Result'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-box">
                <div style="font-size:17px">
                    Recognized Sequence
                </div>
                <div class="result-number">
                    {final_result}
                </div>
                <div>
                    Detected Digits: {len(digits)}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(
            f"Selected Model: {model_choice}"
        )

        st.caption(
            "Ink Detection: Automatic (dark and colored ink)"
        )

        st.caption(
            f"Reading Order: {direction}"
        )

        st.caption(
            f"Processing Device: {device}"
        )

        # ----------------------------------------------------
        # RECOGNITION DETAILS
        # ----------------------------------------------------

        with st.expander("View Recognition Details"):

            for index, result in enumerate(
                predictions,
                start=1
            ):

                st.write(
                    f"Digit {index}: {result['digit']} | "
                    f"Confidence: {result['confidence']:.2%}"
                )

        # ----------------------------------------------------
        # SAVE PREDICTION
        # ----------------------------------------------------

        image_bytes = uploaded.getvalue()

        fingerprint = hashlib.sha256(
            image_bytes
            + model_choice.encode("utf-8")
            + direction.encode("utf-8")
            + b"automatic-ink-v1"
        ).hexdigest()

        try:

            saved = save_prediction(
                fingerprint=fingerprint,
                image_bytes=image_bytes,
                result=final_result,
                predictions=predictions,
                model=model_choice,
                direction=direction
            )

            if saved:

                st.success(
                    "✅ Prediction saved successfully in Memory Center!"
                )

            else:

                st.info(
                    "This image, model, and reading order are already saved."
                )

        except Exception as error:

            st.warning(
                f"Prediction was completed, but saving failed: {error}"
            )


# ============================================================
# 8. MEMORY CENTER PAGE
# ============================================================

elif page == "🧠  Memory Center":

    st.markdown(
        '<div class="main-title">Memory Center</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Browse and manage your saved recognition history.'
        '</div>',
        unsafe_allow_html=True
    )

    history = get_all_predictions()

    if not history:

        st.info(
            "No saved predictions yet. "
            "Go to Recognition and upload an image."
        )

    else:

        st.metric(
            "Total Saved Predictions",
            len(history)
        )

        st.divider()

        for record in history:

            with st.container(border=True):

                col1, col2 = st.columns([1, 2])

                with col1:

                    st.image(
                        BytesIO(record["image"]),
                        caption="Original Uploaded Image",
                        use_container_width=True
                    )

                with col2:

                    st.markdown(
                        f"### Result: {record['result']}"
                    )

                    st.write(
                        f"**Model:** {record['model']}"
                    )

                    st.write(
                        f"**Reading Order:** {record['direction']}"
                    )

                    st.write(
                        f"**Saved At:** {record['created_at']}"
                    )

                    details = json.loads(
                        record["predictions"]
                    )

                    with st.expander(
                        "View Prediction Details"
                    ):

                        for index, item in enumerate(
                            details,
                            start=1
                        ):

                            st.write(
                                f"Digit {index}: {item['digit']} | "
                                f"Confidence: {item['confidence']:.2%}"
                            )

                    if st.button(
                        "🗑️ Delete Record",
                        key=f"delete_record_{record['id']}"
                    ):

                        delete_prediction(
                            record["id"]
                        )

                        st.rerun()


# ============================================================
# 9. MODEL EVALUATION PAGE
# ============================================================

elif page == "📊  Model Evaluation":

    st.markdown(
        '<div class="main-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Recorded evaluation results on the held-out test dataset.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">'
        'Augmented CNN Performance'
        '</div>',
        unsafe_allow_html=True
    )

    metric_data = [
        ("99.37%", "Accuracy"),
        ("99.37%", "Precision"),
        ("99.37%", "Recall"),
        ("99.37%", "F1-Score"),
    ]

    cols = st.columns(4)

    for col, item in zip(
        cols,
        metric_data
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{item[1]}</div>
                    <div class="metric-value">{item[0]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-title">'
        'Testing Information'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">
                    🗂️ Test Samples
                </div>
                <div class="metric-value">
                    9,999
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">
                    ⚡ Inference Time / Image
                </div>
                <div class="metric-value">
                    0.135 ms
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">'
        'Model Comparison'
        '</div>',
        unsafe_allow_html=True
    )

    st.bar_chart(
        {
            "Custom CNN": 99.25,
            "Augmented CNN": 99.37
        },
        y_label="Accuracy (%)"
    )

    st.caption(
        "These are previously recorded test results. "
        "They measure the original test dataset, "
        "not generalization to newly photographed notebook pages."
    )


# ============================================================
# 10. ABOUT PROJECT PAGE
# ============================================================

elif page == "ℹ️  About Project":

    st.markdown(
        '<div class="main-title">About The Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Arabic-Indic Handwritten Digit Recognition using Deep Learning.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">'
        'Project Objective'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "This project recognizes handwritten Arabic-Indic digits "
        "from uploaded images using automatic ink extraction, "
        "image segmentation and deep-learning models."
    )

    st.markdown(
        '<div class="section-title">'
        'Technologies Used'
        '</div>',
        unsafe_allow_html=True
    )

    technologies = [
        ("Python", "Main programming language"),
        ("PyTorch", "Deep Learning framework"),
        ("OpenCV", "Automatic image processing and segmentation"),
        ("Streamlit", "Interactive web application"),
        ("NumPy", "Numerical computation"),
        ("CNN", "Handwritten digit classification"),
    ]

    for tech, description in technologies:

        st.markdown(
            f"""
            <div class="metric-card"
                 style="margin-bottom:10px;min-height:80px">

                <b style="color:#17365D">
                    {tech}
                </b>

                <p style="color:#718096;margin:4px 0">
                    {description}
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        '<div class="section-title">'
        'System Workflow'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "1. Upload an image.\n"
        "2. Automatically estimate paper/background illumination.\n"
        "3. Extract dark or colored ink.\n"
        "4. Remove long straight page rules where detectable.\n"
        "5. Segment a horizontal row into individual digit candidates.\n"
        "6. Normalize each candidate to 28 × 28 pixels.\n"
        "7. Predict digit classes using the selected CNN model.\n"
        "8. Display the recognized sequence and confidence scores.\n"
        "9. Save recognition history in Memory Center."
    )

    st.success(
        "Arabic AI - Intelligent Handwritten Digit Recognition"
    )
