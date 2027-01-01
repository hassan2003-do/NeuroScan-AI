
import streamlit as st
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import numpy as np
import cv2

from PIL import Image
from pathlib import Path
from albumentations.pytorch import ToTensorV2
import albumentations as A


# =========================
# PAGE CONFIGURATION
# =========================

st.title("Brain Tumor Segmentation")
st.markdown("### U-Net with ResNet34 Encoder")

st.write(
    "Upload a brain MRI image to generate a predicted tumor segmentation mask."
)


# =========================
# CONFIGURATION
# =========================

IMG_SIZE = 256
THRESHOLD = 0.5

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "unet.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# IMAGE TRANSFORMATION
# Same preprocessing as training
# =========================

transform = A.Compose([
    A.LongestMaxSize(
        max_size=IMG_SIZE,
        interpolation=cv2.INTER_LINEAR
    ),
    A.PadIfNeeded(
        min_height=IMG_SIZE,
        min_width=IMG_SIZE,
        border_mode=cv2.BORDER_CONSTANT
    ),
    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        max_pixel_value=255.0
    ),
    ToTensorV2()
])


# =========================
# LOAD U-NET MODEL
# =========================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        classes=1
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# =========================
# RESTORE ORIGINAL SIZE
# =========================

def restore_mask(prob, height, width):

    scale = IMG_SIZE / max(height, width)

    new_h = int(round(height * scale))
    new_w = int(round(width * scale))

    top = (IMG_SIZE - new_h) // 2
    left = (IMG_SIZE - new_w) // 2

    cropped = prob[
        top:top + new_h,
        left:left + new_w
    ]

    return cv2.resize(
        cropped,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )


# =========================
# PREDICTION
# =========================

def predict(image, model):

    original = np.array(image.convert("L"))

    height, width = original.shape

    rgb_image = cv2.cvtColor(
        original,
        cv2.COLOR_GRAY2RGB
    )

    processed = transform(
        image=rgb_image
    )["image"]

    x = processed.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        logits = model(x)

        probability = torch.sigmoid(logits)[0, 0]
        probability = probability.cpu().numpy()

    probability = restore_mask(
        probability,
        height,
        width
    )

    mask = probability > THRESHOLD

    return original, probability, mask


# =========================
# UPLOAD MRI
# =========================

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    try:

        with st.spinner("Loading U-Net model..."):
            model = load_model()

        with st.spinner("Analyzing MRI image..."):

            original, probability, mask = predict(
                image,
                model
            )

        # Create red overlay
        overlay = cv2.cvtColor(
            original,
            cv2.COLOR_GRAY2RGB
        )

        overlay[mask] = (
            255,
            0,
            0
        )

        result = cv2.addWeighted(
            cv2.cvtColor(original, cv2.COLOR_GRAY2RGB),
            0.65,
            overlay,
            0.35,
            0
        )

        # =========================
        # DISPLAY RESULTS
        # =========================

        st.success("Segmentation completed successfully!")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                original,
                caption="Original MRI",
                use_container_width=True
            )

        with col2:
            st.image(
                mask.astype(np.uint8) * 255,
                caption="Predicted Tumor Mask",
                use_container_width=True
            )

        with col3:
            st.image(
                result,
                caption="MRI with Tumor Overlay",
                use_container_width=True
            )

        # =========================
        # RESULTS
        # =========================

        tumor_percentage = (
            np.sum(mask) / mask.size
        ) * 100

        st.subheader("Segmentation Results")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Tumor Pixels",
                f"{np.sum(mask):,}"
            )

        with c2:
            st.metric(
                "Mask Area",
                f"{tumor_percentage:.2f}%"
            )

        st.caption(
            "Results are predictions from the trained U-Net model. "
            "They are not a medical diagnosis."
        )

    except Exception as e:

        st.error(f"Segmentation error: {e}")

else:

    st.info("Please upload a brain MRI image to start segmentation.")
