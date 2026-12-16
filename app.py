
import streamlit as st
import numpy as np
import cv2
import hashlib
import json

from io import BytesIO
from PIL import Image
from pathlib import Path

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


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Arabic AI | Digit Recognition",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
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
    background: linear-gradient(180deg, #10243E 0%, #1D4772 100%);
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
    background: linear-gradient(135deg, #17365D, #2878C8);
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
""", unsafe_allow_html=True)


# ==========================================
# 3. MODEL CONFIGURATION
# ==========================================

model_options = {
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
    )
}


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🔢 Arabic AI")
    st.caption("Handwritten Digit Recognition")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠  Dashboard",
            "🔍  Recognition",
            "🧠  Memory Center",
            "📊  Model Evaluation",
            "ℹ️  About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    model_choice = st.selectbox(
        "Recognition Model",
        list(model_options.keys()),
        index=1,
        key="selected_model"
    )

    direction = st.radio(
        "Reading Order",
        ["Left to Right", "Right to Left"],
        index=0,
        key="reading_direction"
    )

    st.divider()

    st.caption("AI Graduation Project")
    st.caption("Built with PyTorch & OpenCV")


# ==========================================
# 5. SELECTED MODEL
# ==========================================

model_key, checkpoint_path = model_options[model_choice]

checkpoint = Path(checkpoint_path)


# ==========================================
# 6. DASHBOARD PAGE
# ==========================================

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
        ("⚡", "28 × 28", "Input Image Size")
    ]

    for col, metric in zip(
        [col1, col2, col3],
        metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">
                    {metric[0]} {metric[2]}
                </div>
                <div class="metric-value">
                    {metric[1]}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Recognition Pipeline</div>',
        unsafe_allow_html=True
    )

    steps = st.columns(4)

    pipeline = [
        ("01", "Image Upload", "Upload handwritten digits"),
        ("02", "Preprocessing", "Extract ink and remove noise"),
        ("03", "Segmentation", "Extract individual digits"),
        ("04", "CNN Prediction", "Recognize Arabic digits")
    ]

    for col, item in zip(steps, pipeline):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{item[0]}</div>
                <h4 style="color:#17365D">{item[1]}</h4>
                <p style="color:#718096;font-size:13px">
                    {item[2]}
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.info(
        "Go to Recognition to upload an image and test the AI model."
    )


# ==========================================
# 7. RECOGNITION PAGE
# ==========================================

elif page == "🔍  Recognition":

    st.markdown(
        '<div class="main-title">Digit Recognition</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload an image containing handwritten Arabic-Indic digits.'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------
    # INK TYPE SELECTION
    # --------------------------------------

    st.markdown(
        '<div class="section-title">Image Settings</div>',
        unsafe_allow_html=True
    )

    ink_choice = st.selectbox(
        "Select Ink Type",
        [
            "Blue Pen",
            "Black Ink / Printed"
        ],
        index=0,
        key="ink_type"
    )

    # Convert UI selection to segmentation mode
    ink_mode = (
        "blue"
        if ink_choice == "Blue Pen"
        else "dark"
    )

    reading_order = (
        "ltr"
        if direction == "Left to Right"
        else "rtl"
    )

    st.info(
        f"Model: {model_choice} | "
        f"Reading Order: {direction} | "
        f"Ink Type: {ink_choice}"
    )

    # --------------------------------------
    # CHECK MODEL FILE
    # --------------------------------------

    if not checkpoint.exists():

        st.error(
            f"Model checkpoint not found: {checkpoint}"
        )

        st.stop()

    # --------------------------------------
    # IMAGE UPLOAD
    # --------------------------------------

    uploaded = st.file_uploader(
        "Upload your handwritten image",
        type=["png", "jpg", "jpeg", "bmp"],
        key="recognition_upload"
    )

    if uploaded:

        try:

            pil_image = Image.open(
                uploaded
            ).convert("RGB")

            # Convert RGB to BGR for OpenCV
            image = cv2.cvtColor(
                np.array(pil_image),
                cv2.COLOR_RGB2BGR
            )

        except Exception as error:

            st.error(
                f"Could not read uploaded image: {error}"
            )

            st.stop()

        # ----------------------------------
        # SEGMENTATION
        # ----------------------------------

        try:

            with st.spinner("Processing image..."):

                digits, binary = segment_digits(
                    image,
                    reading_order=reading_order,
                    min_area=4,
                    ink_mode=ink_mode
                )

        except Exception as error:

            st.error(
                f"Image processing failed: {error}"
            )

            st.stop()

        annotated = draw_boxes(
            image,
            digits
        )

        # ----------------------------------
        # DISPLAY IMAGE PROCESSING
        # ----------------------------------

        st.markdown(
            '<div class="section-title">Image Processing Results</div>',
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
                caption=f"Thresholded Image - {ink_choice}",
                clamp=True,
                use_container_width=True
            )

        with col3:

            st.image(
                cv2.cvtColor(
                    annotated,
                    cv2.COLOR_BGR2RGB
                ),
                caption="Detected Digits",
                use_container_width=True
            )

        st.metric(
            "Detected Digits",
            len(digits)
        )

        # ----------------------------------
        # HANDLE EMPTY RESULT
        # ----------------------------------

        if not digits:

            st.error(
                "No digits detected. "
                "Check the selected ink type or upload a clearer image."
            )

            st.stop()

        # ----------------------------------
        # LOAD MODEL
        # ----------------------------------

        try:

            with st.spinner("Loading recognition model..."):

                model, device = load_model(
                    model_key,
                    str(checkpoint)
                )

        except Exception as error:

            st.error(
                f"Could not load model: {error}"
            )

            st.stop()

        # ----------------------------------
        # PREDICT INDIVIDUAL DIGITS
        # ----------------------------------

        results = []
        predictions = []

        st.markdown(
            '<div class="section-title">'
            'Individual Digit Predictions'
            '</div>',
            unsafe_allow_html=True
        )

        cols = st.columns(5)

        for i, item in enumerate(digits):

            digit_image = item["image"]

            try:

                label, confidence, probabilities = predict_array(
                    digit_image,
                    model,
                    device
                )

            except Exception as error:

                st.error(
                    f"Prediction failed for digit {i + 1}: {error}"
                )

                continue

            predicted_digit = display_digit(label)

            results.append(predicted_digit)

            predictions.append({
                "digit": predicted_digit,
                "confidence": confidence
            })

            with cols[i % 5]:

                st.image(
                    digit_image,
                    caption=f"Digit {i + 1}",
                    clamp=True,
                    use_container_width=True
                )

                st.markdown(
                    f"**Prediction: {predicted_digit}**"
                )

                st.progress(
                    max(0.0, min(1.0, confidence))
                )

                st.caption(
                    f"Confidence: {confidence:.2%}"
                )

        # ----------------------------------
        # FINAL RESULT
        # ----------------------------------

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

        st.markdown(f"""
        <div class="result-box">
            <div style="font-size:17px">
                Recognized Sequence
            </div>
            <div class="result-number">
                {final_result}
            </div>
            <div>Detected Digits: {len(digits)}</div>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            f"Selected Model: {model_choice}"
        )

        st.caption(
            f"Selected Ink Type: {ink_choice}"
        )

        st.caption(
            f"Reading Order: {direction}"
        )

        st.caption(
            f"Processing Device: {device}"
        )

        # ----------------------------------
        # RECOGNITION DETAILS
        # ----------------------------------

        with st.expander("View Recognition Details"):

            for i, result in enumerate(predictions):

                st.write(
                    f"Digit {i + 1}: "
                    f"{result['digit']} | "
                    f"Confidence: {result['confidence']:.2%}"
                )

        # ----------------------------------
        # SAVE PREDICTION
        # ----------------------------------

        image_bytes = uploaded.getvalue()

        fingerprint = hashlib.sha256(
            image_bytes
            + model_choice.encode("utf-8")
            + direction.encode("utf-8")
            + ink_mode.encode("utf-8")
        ).hexdigest()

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
                "This image, model, reading order, "
                "and ink type are already saved."
            )


# ==========================================
# 8. MEMORY CENTER PAGE
# ==========================================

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

                    with st.expander("View Prediction Details"):

                        for i, item in enumerate(details):

                            st.write(
                                f"Digit {i + 1}: "
                                f"{item['digit']} | "
                                f"Confidence: {item['confidence']:.2%}"
                            )

                    if st.button(
                        "🗑️ Delete Record",
                        key=f"delete_record_{record['id']}"
                    ):

                        delete_prediction(record["id"])

                        st.rerun()


# ==========================================
# 9. MODEL EVALUATION PAGE
# ==========================================

elif page == "📊  Model Evaluation":

    st.markdown(
        '<div class="main-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Evaluation results on the held-out test dataset.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Augmented CNN Performance</div>',
        unsafe_allow_html=True
    )

    metric_data = [
        ("99.37%", "Accuracy"),
        ("99.37%", "Precision"),
        ("99.37%", "Recall"),
        ("99.37%", "F1-Score")
    ]

    cols = st.columns(4)

    for col, item in zip(cols, metric_data):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{item[1]}</div>
                <div class="metric-value">{item[0]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Testing Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">🗂️ Test Samples</div>
            <div class="metric-value">9,999</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">⚡ Inference Time / Image</div>
            <div class="metric-value">0.135 ms</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Model Comparison</div>',
        unsafe_allow_html=True
    )

    comparison = {
        "Custom CNN": 99.25,
        "Augmented CNN": 99.37
    }

    st.bar_chart(
        comparison,
        y_label="Accuracy (%)"
    )

    st.caption(
        "Evaluation values are based on the recorded test results. "
        "ResNet18 comparison is omitted until its measured accuracy is available."
    )


# ==========================================
# 10. ABOUT PROJECT PAGE
# ==========================================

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
        '<div class="section-title">Project Objective</div>',
        unsafe_allow_html=True
    )

    st.write("""
    This project aims to build an intelligent system that can recognize
    handwritten Arabic-Indic digits from uploaded images.

    The system uses image preprocessing, digit segmentation,
    and deep learning models to identify individual digits.
    """)

    st.markdown(
        '<div class="section-title">Technologies Used</div>',
        unsafe_allow_html=True
    )

    technologies = [
        ("Python", "Main programming language"),
        ("PyTorch", "Deep Learning framework"),
        ("OpenCV", "Image processing and segmentation"),
        ("Streamlit", "Interactive web application"),
        ("NumPy", "Numerical computation"),
        ("CNN", "Handwritten digit classification")
    ]

    for tech, description in technologies:

        st.markdown(f"""
        <div class="metric-card"
             style="margin-bottom:10px;min-height:80px">
            <b style="color:#17365D">{tech}</b>
            <p style="color:#718096;margin:4px 0">
                {description}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">System Workflow</div>',
        unsafe_allow_html=True
    )

    st.write("""
    1. Upload handwritten image.
    2. Select the ink type (Blue or Black).
    3. Extract the ink using the selected preprocessing method.
    4. Detect and segment individual digits.
    5. Normalize each digit to 28 × 28 pixels.
    6. Predict digit classes using the selected CNN model.
    7. Display recognized sequence and confidence scores.
    8. Save recognition history in Memory Center.
    """)

    st.success(
        "Arabic AI - Intelligent Handwritten Digit Recognition"
    )
