```python
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Finova | Loan Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fc;
}

.block-container {
    max-width: 1200px;
    padding: 1.5rem 2rem 3rem 2rem;
}

/* Hide Streamlit Branding */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

/* Navigation */

.navbar {
    background: #ffffff;
    padding: 17px 25px;
    border-radius: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 25px;
    border: 1px solid #e8edf5;
}

.brand {
    color: #12376a;
    font-size: 23px;
    font-weight: 800;
}

.brand span {
    color: #3485e8;
}

.nav-text {
    color: #64748b;
    font-size: 13px;
}

/* Hero Section */

.hero {
    background: linear-gradient(115deg, #102f5c, #1766b5);
    padding: 40px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    position: relative;
}

.hero h1 {
    font-size: 34px;
    font-weight: 800;
    color: white;
    margin-bottom: 12px;
}

.hero p {
    color: #dceaff;
    font-size: 15px;
    line-height: 1.7;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    padding: 7px 14px;
    border-radius: 20px;
    font-size: 12px;
    margin-bottom: 12px;
}

/* Section Heading */

.section-heading {
    color: #18365f;
    font-size: 21px;
    font-weight: 800;
    margin-top: 28px;
    margin-bottom: 5px;
}

.section-description {
    color: #8491a5;
    font-size: 13px;
    margin-bottom: 20px;
}

/* Cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid #e6ebf3;
    border-radius: 15px;
    padding: 18px;
}

/* Labels */

label {
    color: #334968 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

/* Input fields */

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    border-radius: 9px;
    border-color: #dce4ef;
    background: #fbfcfe;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    width: 100%;
    height: 49px;
    border-radius: 10px;
    border: none;
    background: linear-gradient(100deg, #1766b5, #3288e8);
    color: white;
    font-size: 15px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #104b8a;
    color: white;
    border: none;
}

/* Result Cards */

.success-card {
    background: #edfbf3;
    border: 1px solid #a9e8c2;
    border-radius: 16px;
    padding: 30px;
    text-align: center;
}

.failure-card {
    background: #fff1f1;
    border: 1px solid #ffc5c5;
    border-radius: 16px;
    padding: 30px;
    text-align: center;
}

.result-heading {
    font-size: 29px;
    font-weight: 800;
    margin-bottom: 10px;
}

.result-description {
    font-size: 14px;
    line-height: 1.7;
}

/* Footer */

.footer {
    text-align: center;
    color: #8b98aa


