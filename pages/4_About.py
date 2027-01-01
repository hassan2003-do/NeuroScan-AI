
import streamlit as st

st.title("ℹ️ About NeuroScan AI")

st.subheader("Brain MRI Intelligence Platform")

st.markdown("""
### Project Overview

NeuroScan AI is an academic project based on Deep Learning
for brain MRI image analysis.

### Main Features

**1. MRI Classification**

A Custom CNN model classifies MRI images into four categories:
- Glioma
- Meningioma
- Pituitary
- No Tumor

**2. Tumor Segmentation**

A U-Net architecture with ResNet34 encoder predicts
the tumor region in MRI images.

### Technologies

- Python
- PyTorch
- Streamlit
- OpenCV
- Segmentation Models PyTorch

### Project Objective

To explore the application of Deep Learning in brain MRI
classification and tumor segmentation.

---

**Disclaimer:** This application is intended for academic
and research purposes only. It is not a medical diagnostic tool.
""")
