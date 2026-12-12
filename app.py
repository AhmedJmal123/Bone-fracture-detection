import streamlit as st

st.set_page_config(page_title="FracAtlas · Fracture Detection", page_icon="🦴", layout="wide")

nav = st.navigation([
    st.Page("pages/0_Home.py", title="Home", icon="🏠", url_path="home", default=True),
    st.Page("pages/1_Fracture_Detection.py", title="Fracture Detection", icon="🩻", url_path="Fracture_Detection"),
    st.Page("pages/2_Mathematical_Morphology.py", title="Mathematical Morphology", icon="🔬",
            url_path="Mathematical_Morphology"),
    st.Page("pages/3_Model_Performance.py", title="Model Performance", icon="📊", url_path="Model_Performance"),
    st.Page("pages/4_About.py", title="About", icon="ℹ️", url_path="About"),
])
nav.run()
