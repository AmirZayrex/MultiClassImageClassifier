import streamlit as st
from PIL import Image
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predictor import get_predictor
from src.preprocessing.encoder import create_class_mapping
from src.data.loader import load_data_paths

st.set_page_config(
    page_title="Image Classifier",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main background - dark blue #020B71 */
    .stApp {
        background: linear-gradient(135deg, #020B71 0%, #0a1a8c 50%, #1425a8 100%);
    }

    /* Main content container */
    .main > div {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 20px;
        margin: 10px;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }

    /* Card containers - glass morphism */
    .css-1r6slb0, .element-container {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    }

    /* Headers - white */
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: white !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
    }

    /* Regular text - light gray/white */
    p, li, .stMarkdown, .stText {
        color: rgba(255, 255, 255, 0.9) !important;
        font-size: 15px !important;
        line-height: 1.5 !important;
    }

    /* Sidebar */
    .sidebar .sidebar-content {
        background: rgba(2, 11, 113, 0.7);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Sidebar text */
    .sidebar .sidebar-content p, 
    .sidebar .sidebar-content li,
    .sidebar .sidebar-content .stMarkdown {
        color: rgba(255, 255, 255, 0.85) !important;
    }

    /* Progress bar container */
    .stProgress > div > div {
        background-color: rgba(255, 255, 255, 0.2) !important;
        border-radius: 8px !important;
    }

    /* Progress bar fill - cyan gradient */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00d2ff, #3a7bd5) !important;
        border-radius: 8px !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #00d2ff, #3a7bd5) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 8px 20px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(0,210,255,0.3);
    }

    /* Success message */
    .stSuccess {
        background: rgba(0, 210, 255, 0.15) !important;
        backdrop-filter: blur(10px);
        color: white !important;
        border-radius: 12px !important;
        border: 1px solid rgba(0, 210, 255, 0.5) !important;
        padding: 12px !important;
    }

    /* Info box */
    .stInfo {
        background: rgba(58, 123, 213, 0.15) !important;
        backdrop-filter: blur(10px);
        border-radius: 12px !important;
        border: 1px solid rgba(58, 123, 213, 0.4) !important;
        color: white !important;
    }

    /* Metric value */
    .stMetric > div > div:first-child {
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem !important;
        font-weight: bold !important;
    }

    /* Metric label */
    .stMetric > div > div:last-child {
        color: rgba(255, 255, 255, 0.8) !important;
    }

    /* Labels */
    label {
        color: white !important;
        font-weight: 500 !important;
    }

    /* Slider labels */
    .stSlider label {
        color: white !important;
    }

    /* Prediction card */
    .prediction-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 15px;
        margin: 10px 0;
        border: 1px solid rgba(255, 255, 255, 0.15);
        transition: all 0.3s ease;
    }

    .prediction-card:hover {
        background: rgba(255, 255, 255, 0.12);
        border-color: rgba(0, 210, 255, 0.5);
    }

    /* Class name */
    .class-name {
        font-weight: bold;
        color: white;
        font-size: 15px;
    }

    /* Confidence percentage */
    .confidence-pct {
        font-weight: bold;
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* File uploader */
    .stFileUploader > div > div > div > div {
        color: white !important;
    }

    /* File uploader border */
    .stFileUploader > div > div {
        border-color: rgba(255, 255, 255, 0.3) !important;
    }

    /* Number input */
    .stNumberInput input {
        background: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 8px !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        background: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
    }

    /* Footer */
    footer {
        color: rgba(255, 255, 255, 0.6) !important;
    }

    /* Custom confidence card */
    .confidence-card {
        text-align: center;
        padding: 20px;
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        margin: 10px 0;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
</style>
""", unsafe_allow_html=True)

st.title("📷 Image Classifier")
st.markdown("Upload an image and the model will predict the category.")


# Load class names once
@st.cache_resource
def load_model_and_classes():
    with st.spinner("Loading model..."):
        _, labels = load_data_paths("data/Dataset")
        _, idx_to_class, _ = create_class_mapping(labels)
        class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

        predictor = get_predictor()
        predictor.load_model("artifacts/best_model.keras")
        predictor.set_class_names(class_names)

        return predictor, class_names


with st.sidebar:
    st.header("About:")
    st.info(
        "**11 Categories:**\n\n"
        "206 - bird - carpet - cat\n"
        "- cellphone - dog - fish\n"
        "- horse - labtop - perfume - sheap"
    )

    st.header("⚙️ Settings:")
    top_k = st.slider("Top predictions", 1, 10, 5)
    confidence_threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.1)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("📤 Upload")
    uploaded_file = st.file_uploader("Choose image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded", use_container_width=True)
        temp_path = "temp_image.jpg"
        image.save(temp_path)

with col2:
    st.subheader("Results")

    if uploaded_file is not None:
        with st.spinner("Analyzing..."):
            predictor, class_names = load_model_and_classes()

            try:
                result = predictor.predict(temp_path, top_k=top_k)

                st.success(f"🎯 **{result['predicted_class']}**")

                # Confidence
                conf = result['confidence'] * 100
                st.markdown(f"""
                <div class='confidence-card'>
                    <span style='font-size: 13px; color: rgba(255,255,255,0.7);'>CONFIDENCE</span><br>
                    <span style='font-size: 2.2rem; font-weight: bold; background: linear-gradient(135deg, #00d2ff, #3a7bd5); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>{conf:.2f}%</span>
                </div>
                """, unsafe_allow_html=True)

                st.subheader("📊 Top Predictions")

                for class_name, prob in result['top_k_predictions']:
                    if prob >= confidence_threshold:
                        st.markdown(f"""
                        <div class='prediction-card'>
                            <div style='display: flex; justify-content: space-between; margin-bottom: 8px;'>
                                <span class='class-name'>{class_name}</span>
                                <span class='confidence-pct'>{prob * 100:.2f}%</span>
                            </div>
                            <div style='background: rgba(255,255,255,0.15); border-radius: 8px; height: 24px;'>
                                <div style='width: {prob * 100}%; background: linear-gradient(90deg, #00d2ff, #3a7bd5); border-radius: 8px; height: 100%;'></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                os.remove(temp_path)

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.info("⬅️ Upload an image")

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: rgba(255,255,255,0.6);'>CNN Model | ~68% Accuracy | Streamlit</div>",
    unsafe_allow_html=True)