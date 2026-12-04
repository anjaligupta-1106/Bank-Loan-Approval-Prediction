```python
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="LoanWise - Bank Loan Prediction",
    page_icon="🏦",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background-color: #121212;
    color: white;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3, h4, p, label, span {
    color: white !important;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #60A5FA !important;
}

.subtitle {
    text-align: center;
    color: #D1D5DB !important;
    font-size: 16px;
    margin-bottom: 25px;
}

.section {
    color: #60A5FA !important;
    font-size: 22px;
    font-weight: bold;
    margin-top: 15px;
}

div[data-baseweb="select"] > div {
    background-color: #252525;
    color: white;
    border: 1px solid #444444;
}

input {
    background-color: #252525 !important;
    color: white !important;
}

.stNumberInput input {
    color: white !important;
}

.stButton > button {
    background-color: #2563EB;
    color: white !important;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-size: 16px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    border: 1px solid #60A5FA;
}

div[data-testid="stForm"] {
    background-color: #1E1E1E;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #333333;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #444444;
}

</style>
""", unsafe_allow_html=True)


# Load Model
@st.cache_resource
def load_model():
    artifacts = joblib.load("loan_approval_model.pkl")
    return artifacts

artifacts = load_model()

preprocessor = artifacts["preprocessor"]
model = artifacts["model"]


# Header
st.markdown(
    '<div class="title">🏦 LoanWise</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Bank Loan Approval Prediction System</div>',
    unsafe_allow_html=True
)

st.info("Welcome! Enter your details below to predict your loan application status.")


# Applicant Form
with st.form("loan_application"):

    st.markdown(
        '<div class="section">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Married",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["0", "1", "2", "3+"]
        )

    with col2:
        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed",
            ["Yes", "No"]
        )

        property_area = st.selectbox(
            "Property Area",
            ["Urban", "Semiurban", "Rural"]
        )

    st.markdown(
        '<div class="section">💰 Financial Information</div>',
        unsafe_allow_html=True
    )

    col3, col4 = st.columns(2)

    with col3:
        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0,
            value=150
        )

    with col4:
        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0,
            value=0
        )

        loan_term = st.number_input(
            "Loan Term (Days)",
            min_value=1,
            value=360
        )

    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0]
    )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status"
    )


# Prediction
if submitted:

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    try:
        processed_data = preprocessor.transform(input_data)

        prediction = model.predict(processed_data)[0]

        st.markdown(
            '<div class="section">📊 Prediction Result</div>',
            unsafe_allow_html=True
        )

        if prediction == "Y":

            st.success("✅ Loan Approved!")

            st.write(
                "The model predicts that this loan application "
                "is likely to be approved."
            )

        else:

            st.error("❌ Loan Not Approved")

            st.write(
                "The model predicts that this loan application "
                "is likely to be rejected."
            )

    except Exception as e:

        st.error("Something went wrong during prediction.")
        st.exception(e)


# Footer
st.divider()

st.markdown(
    "<center>🏦 LoanWise | Machine Learning Project</center>",
    unsafe_allow_html=True
)

st.caption(
    "Educational project only. Predictions are not actual bank lending decisions."
)
```
