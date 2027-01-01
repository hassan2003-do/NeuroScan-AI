import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from huggingface_hub import hf_hub_download

# =====================================
# CONFIGURATION
# =====================================

st.set_page_config(
    page_title="MRI Classification | NeuroScan AI",
    page_icon="🔬",
    layout="wide"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
CLS_MEAN = 0.1651
CLS_STD = 0.1806

REPO_ID = "hassan2003-do/NeuroScan-Models"

CLASSES = [
    "glioma",
    "meningioma",
    "pituitary",
    "no_tumor"
]

MRI_IMAGE = (
    "https://upload.wikimedia.org/wikipedia/commons/thumb/"
    "7/72/Mri_Brain_Flair_Axial_%286%29.jpg/"
    "500px-Mri_Brain_Flair_Axial_%286%29.jpg"
)

# =====================================
# DARK PREMIUM STYLE
# =====================================

st.markdown("""
<style>
.stApp {
    background: #07111F;
    color: #EAF4FF;
}

h1, h2, h3 {
    color: #EAF4FF !important;
}

p, label {
    color: #B9CBDD;
}

.page-subtitle {
    color: #91AEC5;
    font-size: 15px;
    margin-bottom: 20px;
}

.classification-hero {
    background: linear-gradient(120deg, #102B46, #073B55);
    border: 1px solid #17617A;
    border-radius: 18px;
    padding: 25px;
    margin: 15px 0 25px 0;
}

.classification-hero h2 {
    color: #45D5F5 !important;
}

.classification-hero p {
    color: #C5E7F4;
    line-height: 1.7;
}

.result-card {
    background: #102238;
    border: 1px solid #17617A;
    border-radius: 15px;
    padding: 20px;
    margin: 10px 0;
}

.result-label {
    color: #91AEC5;
    font-size: 13px;
}

.result-value {
    color: #45D5F5;
    font-size: 25px;
    font-weight: 800;
}

[data-testid="stFileUploader"] {
    background: #102238;
    border: 1px dashed #2586A6;
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid #24516D;
}

div.stButton > button {
    background: #08A6C9;
    color: white;
    border-radius: 9px;
    border: none;
}

div.stProgress > div > div > div {
    background-color: #08BBD9;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# PAGE HEADER
# =====================================

st.markdown("# 🔬 MRI Classification")

st.markdown(
    '<div class="page-subtitle">'
    'AI-powered Brain Tumor Recognition | Custom CNN | 4 Classes'
    '</div>',
    unsafe_allow_html=True
)

# =====================================
# HERO SECTION
# =====================================

hero_col1, hero_col2 = st.columns([1.2, 1])

with hero_col1:
    st.markdown("""
    <div class="classification-hero">
        <h2>Brain MRI Intelligence</h2>
        <p>
        Analyze brain MRI images using our custom
        Convolutional Neural Network.
        </p>
        <p>
        The model predicts one of four categories:
        Glioma, Meningioma, Pituitary Tumor or No Tumor.
        </p>
        <h4 style="color:#45D5F5;">
            ✦ Deep Learning Analysis
        </h4>
    </div>
    """, unsafe_allow_html=True)

with hero_col2:
    st.image(
        MRI_IMAGE,
        caption="Brain MRI — Illustrative Image",
        use_container_width=True
    )

st.divider()

# =====================================
# CNN ARCHITECTURE
# =====================================

def conv_block(in_channels, out_channels):

    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),

        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),

        nn.MaxPool2d(2)
    )


class CustomCNN(nn.Module):

    def __init__(self, n_classes=4, dropout=0.4):

        super().__init__()

        channels = [1, 32, 64, 128, 256, 512]

        self.features = nn.Sequential(
            *[
                conv_block(i, o)
                for i, o in zip(channels[:-1], channels[1:])
            ]
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


# =====================================
# LOAD MODEL FROM HUGGING FACE
# =====================================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="cnn.pt"
    )

    model = CustomCNN(n_classes=4, dropout=0.4)

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    if isinstance(checkpoint, dict):
        for key in ["model_state_dict", "state_dict"]:
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# =====================================
# PREPROCESSING
# =====================================

def preprocess_image(image):

    image = np.array(image.convert("L"))

    height, width = image.shape

    scale = IMG_SIZE / max(height, width)

    new_h = int(round(height * scale))
    new_w = int(round(width * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    padded = np.zeros(
        (IMG_SIZE, IMG_SIZE),
        dtype=np.uint8
    )

    top = (IMG_SIZE - new_h) // 2
    left = (IMG_SIZE - new_w) // 2

    padded[top:top + new_h, left:left + new_w] = resized

    x = padded.astype(np.float32) / 255.0
    x = (x - CLS_MEAN) / CLS_STD

    x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)

    return x


# =====================================
# PREDICTION
# =====================================

def predict(image, model):

    x = preprocess_image(image).to(DEVICE)

    with torch.no_grad():

        logits = model(x)
        probabilities = F.softmax(logits, dim=1)[0]

    predicted_index = torch.argmax(probabilities).item()

    predicted_class = CLASSES[predicted_index]
    confidence = probabilities[predicted_index].item() * 100

    return predicted_class, confidence, probabilities.cpu().numpy()


# =====================================
# UPLOAD MRI
# =====================================

st.markdown("## Upload MRI Image")

st.markdown(
    "Choose a brain MRI image to start the classification process."
)

uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Uploaded Image")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(
                image,
                caption="Your MRI Image",
                use_container_width=True
            )

        with st.spinner("Loading CNN model from Hugging Face..."):
            model = load_model()

        with st.spinner("Analyzing MRI image..."):

            predicted_class, confidence, probabilities = predict(
                image,
                model
            )

        st.divider()

        st.markdown("## Classification Results")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">PREDICTED CLASS</div>
                <div class="result-value">
                    {predicted_class.replace('_', ' ').title()}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with result_col2:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">PREDICTION CONFIDENCE</div>
                <div class="result-value">{confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Class Probabilities")

        for class_name, probability in zip(CLASSES, probabilities):

            percentage = float(probability) * 100

            st.write(f"**{class_name.replace('_', ' ').title()}**")
            st.progress(float(probability))
            st.caption(f"{percentage:.2f}%")

        st.info(
            "Research and educational use only. "
            "This prediction is not a medical diagnosis."
        )

    except Exception as e:
        st.error(f"Classification error: {e}")

else:

    st.info("Upload an MRI image to start classification.")

    st.caption(
        "Supported formats: PNG, JPG and JPEG."
    )

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "NeuroScan AI | Brain MRI Intelligence Platform | "
    "Powered by Custom CNN and Deep Learning"
)
