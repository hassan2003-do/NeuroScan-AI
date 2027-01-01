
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
# IMAGE URL
# ==========================================
BRAIN_IMAGE = (
    "https://cloudfront-ap-southeast-2.images.arcpublishing.com/nzme/QYGMIIUMQ23PHC2N33NB4CWCYI.jpg"
)

# ==========================================
# DARK PREMIUM THEME
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #07111F;
    color: #EAF4FF;
}

[data-testid="stHeader"] {
    background: rgba(7,17,31,0.95);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1B30, #102B46);
    border-right: 1px solid #193B59;
}

[data-testid="stSidebar"] * {
    color: #EAF4FF !important;
}

.sidebar-title {
    font-size: 25px;
    font-weight: 800;
    color: #45D5F5;
    text-align: center;
    padding: 15px 0 5px 0;
}

.sidebar-subtitle {
    text-align: center;
    color: #91AEC5;
    font-size: 11px;
    margin-bottom: 25px;
    letter-spacing: 1px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #F1F7FF;
    margin-bottom: 5px;
}

.main-subtitle {
    color: #91AEC5;
    font-size: 16px;
}

.hero {
    background: linear-gradient(120deg, #102B46, #07516A);
    padding: 30px;
    border: 1px solid #17617A;
    border-radius: 18px;
    color: white;
    margin: 20px 0;
}

.hero h2 {
    color: #FFFFFF;
    font-size: 28px;
}

.hero p {
    color: #C5E7F4;
    font-size: 15px;
    line-height: 1.7;
}

.metric-card {
    background: #102238;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #1C405B;
    min-height: 150px;
}

.metric-label {
    color: #91AEC5;
    font-size: 13px;
}

.metric-value {
    color: #45D5F5;
    font-size: 22px;
    font-weight: 800;
}

.metric-card p {
    color: #C1D3E1;
    font-size: 14px;
}

div.stButton > button {
    background: #08A6C9;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #087D9C;
    color: white;
}

h1, h2, h3 {
    color: #EAF4FF;
}

p, label {
    color: #C1D3E1;
}

hr {
    border-color: #1C405B;
}

[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid #24516D;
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

    st.caption("AI-POWERED MEDICAL IMAGE ANALYSIS")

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

    st.markdown("")

    # HERO SECTION
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("""
        <div class="hero">
            <h2>Advanced Brain MRI Analysis</h2>
            <p>
            An AI-powered platform designed for brain tumor
            classification and segmentation using deep learning.
            </p>
            <p>
            Explore intelligent medical image analysis
            through CNN and U-Net architectures.
            </p>
            <h4>✦ Powered by Deep Learning</h4>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.image(
            BRAIN_IMAGE,
            use_container_width=True,
            caption="3D Medical Brain Anatomy"
        )

    # PLATFORM MODULES
    st.subheader("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MODULE 01</div>
            <div class="metric-value">🔬 Classification</div>
            <p>Brain tumor recognition from MRI images.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MODULE 02</div>
            <div class="metric-value">🎯 Segmentation</div>
            <p>Detection and visualization of tumor regions.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MODULE 03</div>
            <div class="metric-value">📊 Performance</div>
            <p>Evaluation of deep learning models.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Deep Learning Technology")

    st.markdown("""
    NeuroScan AI integrates Convolutional Neural Networks
    (CNN) and U-Net architecture for medical image analysis.
    """)

    st.info(
        "Research and educational use only. "
        "This platform does not replace professional medical diagnosis."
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
