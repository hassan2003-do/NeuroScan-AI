
import streamlit as st
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# MEDICAL BLUE THEME
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F8FC;
    color: #18324B;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102E50 0%, #174B70 100%);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.sidebar-title {
    font-size: 25px;
    font-weight: 800;
    color: white;
    text-align: center;
    padding: 15px 0 5px 0;
}

.sidebar-subtitle {
    text-align: center;
    color: #B8D9EC;
    font-size: 12px;
    margin-bottom: 25px;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #123B5D;
    margin-bottom: 5px;
}

.main-subtitle {
    color: #62819A;
    font-size: 16px;
}

.hero {
    background: linear-gradient(120deg, #123B5D, #087EAA);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin: 20px 0;
}

.hero h2 {
    color: white;
    font-size: 30px;
}

.hero p {
    color: #D9EFF9;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DCEAF3;
    box-shadow: 0 4px 15px rgba(25, 75, 110, 0.06);
}

.metric-label {
    color: #66839A;
    font-size: 14px;
}

.metric-value {
    color: #087EAA;
    font-size: 25px;
    font-weight: 800;
}

div.stButton > button {
    background: #087EAA;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #075B80;
    color: white;
}

h1, h2, h3 {
    color: #123B5D;
}

hr {
    border-color: #DCEAF3;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-title">🧠 NeuroScan AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">BRAIN MRI INTELLIGENCE PLATFORM</div>',
        unsafe_allow_html=True
    )

    st.divider()

# ==========================================
# HOME PAGE
# ==========================================
def home():

    st.markdown(
        '<div class="main-title">Welcome to NeuroScan AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-subtitle">Artificial Intelligence for Brain MRI Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <h2>Advanced Brain MRI Analysis</h2>
        <p>
        An AI-powered platform designed for brain tumor
        classification and segmentation using deep learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Module 01</div>
            <div class="metric-value">Classification</div>
            <p>Brain tumor recognition from MRI images.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Module 02</div>
            <div class="metric-value">Segmentation</div>
            <p>Detection and visualization of tumor regions.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Module 03</div>
            <div class="metric-value">Performance</div>
            <p>Evaluation of deep learning models.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Deep Learning Technology")

    st.write(
        "NeuroScan AI integrates Convolutional Neural Networks "
        "(CNN) and U-Net architecture for medical image analysis."
    )

    st.info(
        "This platform is intended for research and educational "
        "purposes only. It does not replace professional medical diagnosis."
    )

# ==========================================
# NAVIGATION
# ==========================================
home_page = st.Page(
    home,
    title="Home",
    icon="🏠",
    default=True
)

classification_page = st.Page(
    str(BASE_DIR / "pages" / "1_Classification.py"),
    title="MRI Classification",
    icon="🔬"
)

segmentation_page = st.Page(
    str(BASE_DIR / "pages" / "2_Segmentation.py"),
    title="Tumor Segmentation",
    icon="🎯"
)

performance_page = st.Page(
    str(BASE_DIR / "pages" / "3_Performance.py"),
    title="Model Performance",
    icon="📊"
)

about_page = st.Page(
    str(BASE_DIR / "pages" / "4_About.py"),
    title="About",
    icon="ℹ️"
)

pg = st.navigation({
    "MAIN MENU": [
        home_page,
        classification_page,
        segmentation_page
    ],
    "ANALYSIS": [
        performance_page,
        about_page
    ]
})

pg.run()

