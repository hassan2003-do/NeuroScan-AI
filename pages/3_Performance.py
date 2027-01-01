
import streamlit as st
import pandas as pd

st.title("📊 Model Performance")
st.subheader("Experimental Results")

st.markdown("### Segmentation Models Comparison")

data = {
    "Model": ["U-Net", "U-Net++", "DeepLabV3+", "SegFormer"],
    "Dice": [0.8661, 0.8656, 0.8582, 0.8578],
    "IoU": [0.7949, 0.7935, 0.7810, 0.7787],
    "Precision": [0.8764, 0.8738, 0.8660, 0.8599],
    "Recall": [0.8835, 0.8841, 0.8793, 0.8826]
}

df = pd.DataFrame(data)

st.dataframe(
    df.style.format({
        "Dice": "{:.4f}",
        "IoU": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}"
    }),
    use_container_width=True
)

st.markdown("### Dice Score Comparison")
st.bar_chart(
    df.set_index("Model")[["Dice"]]
)

st.markdown("### Selected Model")

st.success("U-Net — ResNet34")

st.write("""
- Dice: 86.61%
- IoU: 79.49%
- Precision: 87.64%
- Recall: 88.35%
""")

st.caption(
    "Results are from the experimental evaluation on the test dataset."
)
