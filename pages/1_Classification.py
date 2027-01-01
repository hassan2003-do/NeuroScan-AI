
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image
from pathlib import Path


# =====================================
# CONFIGURATION
# =====================================

st.title("🔬 Brain MRI Classification")
st.markdown("### Custom CNN — 4 Classes")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "cnn.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224

# Values obtained from the training notebook
CLS_MEAN = 0.1651
CLS_STD = 0.1806

CLASSES = [
    "glioma",
    "meningioma",
    "pituitary",
    "no_tumor"
]


# =====================================
# CNN ARCHITECTURE
# Same architecture as training
# =====================================

def conv_block(in_channels, out_channels):

    return nn.Sequential(
        nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, padding=1, bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),

        nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, padding=1, bias=False
        ),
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
# LOAD MODEL
# =====================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = CustomCNN(
        n_classes=4,
        dropout=0.4
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# =====================================
# IMAGE PREPROCESSING
# Same as training notebook
# =====================================

def preprocess_image(image):

    image = np.array(image.convert("L"))

    height, width = image.shape

    # Resize while preserving aspect ratio
    scale = IMG_SIZE / max(height, width)

    new_h = int(round(height * scale))
    new_w = int(round(width * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR
    )

    # Pad to 224 x 224
    padded = np.zeros(
        (IMG_SIZE, IMG_SIZE),
        dtype=np.uint8
    )

    top = (IMG_SIZE - new_h) // 2
    left = (IMG_SIZE - new_w) // 2

    padded[
        top:top + new_h,
        left:left + new_w
    ] = resized

    # Normalize using training statistics
    x = padded.astype(np.float32) / 255.0

    x = (x - CLS_MEAN) / CLS_STD

    # Shape: (1, 1, 224, 224)
    x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)

    return x


# =====================================
# PREDICTION
# =====================================

def predict(image, model):

    x = preprocess_image(image).to(DEVICE)

    with torch.no_grad():

        logits = model(x)

        probabilities = F.softmax(
            logits,
            dim=1
        )[0]

    predicted_index = torch.argmax(probabilities).item()

    predicted_class = CLASSES[predicted_index]

    confidence = probabilities[predicted_index].item() * 100

    return predicted_class, confidence, probabilities.cpu().numpy()


# =====================================
# UPLOAD IMAGE
# =====================================

st.markdown(
    "Upload a brain MRI image to classify it into one of four categories."
)

uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            image,
            caption="Uploaded MRI",
            use_container_width=True
        )

    try:

        with st.spinner("Loading CNN model..."):
            model = load_model()

        with st.spinner("Analyzing MRI image..."):

            predicted_class, confidence, probabilities = predict(
                image,
                model
            )

        # =====================================
        # DISPLAY PREDICTION
        # =====================================

        st.divider()

        st.subheader("Classification Result")

        st.success(
            f"Predicted class: {predicted_class.replace('_', ' ').title()}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # =====================================
        # PROBABILITIES
        # =====================================

        st.subheader("Class Probabilities")

        for class_name, probability in zip(CLASSES, probabilities):

            percentage = float(probability) * 100

            st.write(
                f"**{class_name.replace('_', ' ').title()}**"
            )

            st.progress(
                min(max(float(probability), 0.0), 1.0)
            )

            st.caption(f"{percentage:.2f}%")

        st.caption(
            "The result is generated by a research CNN model "
            "and must not be considered a medical diagnosis."
        )

    except Exception as e:

        st.error(f"Classification error: {e}")

else:

    st.info("Please upload an MRI image to start classification.")
