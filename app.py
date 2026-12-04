
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="LoanWise | Loan Prediction",
    page_icon="🏦",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #F3F7FC;
    color: #183B63
}

h1, h2, h3, p, label, span{
    color: #183B63
}
.main-title {
    color: #183B63;
    font-size: 36px;
    font-weight: 700;
    text-align: center;
}
.subtitle {
    color: #64748B;
    text-align: center;
    font-size: 16px;
}
.section-title {
    color: #183B63;
    font-size: 21px;
    font-weight: 600;
}
.result-card {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    background-color: white;
    border: 1px solid #DCE6F1;
}
.stButton > button {
    background-color: #245B91;
    color: white;
    border-radius: 8px;
    width: 100%;
    height: 48px;
    font-weight: bold;
    border: none;
}
.stButton > button:hover {
    background-color: #183B63;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("loan_approval_model.pkl")

artifacts = load_model()
preprocessor = artifacts["preprocessor"]
model = artifacts["model"]

# Header
st.markdown(
    '<div class="main-title">🏦 LoanWise</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Bank Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.write("")
st.info(
    "Enter applicant details below to get an ML-based loan prediction."
)

# Application form
with st.form("loan_form"):

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox(
            "Dependents", ["0", "1", "2", "3+"]
        )

    with col2:
        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )
        self_employed = st.selectbox(
            "Self Employed", ["Yes", "No"]
        )
        property_area = st.selectbox(
            "Property Area", ["Urban", "Semiurban", "Rural"]
        )

    st.divider()

    st.markdown(
        '<div class="section-title">💰 Financial Information</div>',
        unsafe_allow_html=True
    )

    col3, col4 = st.columns(2)

    with col3:
        applicant_income = st.number_input(
            "Applicant Income", min_value=0, value=5000
        )
        loan_amount = st.number_input(
            "Loan Amount", min_value=0, value=150
        )

    with col4:
        coapplicant_income = st.number_input(
            "Coapplicant Income", min_value=0, value=0
        )
        loan_term = st.number_input(
            "Loan Term (Days)", min_value=1, value=360
        )

    credit_history = st.selectbox(
        "Credit History", [1.0, 0.0]
    )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )

# Prediction result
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

        st.write("")
        st.markdown("### 📊 Prediction Result")

        if prediction == "Y":
            st.success("✅ Loan Approved!")
            st.write(
                "The model predicts that this application "
                "is likely to be approved."
            )
        else:
            st.error("❌ Loan Not Approved")
            st.write(
                "The model predicts that this application "
                "is likely to be rejected."
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()

st.caption(
    "LoanWise | Machine Learning Project | "
    "For educational purposes only."
)

