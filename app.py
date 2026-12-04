import streamlit as st
import pandas as pd
import joblib

# Load saved model and preprocessor
artifacts = joblib.load("loan_approval_model.pkl")
preprocessor = artifacts["preprocessor"]
model = artifacts["model"]

# Page settings
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Bank Loan Approval Prediction")
st.write("Enter applicant details to predict loan approval.")

# Input form
with st.form("loan_form"):

    st.subheader("Applicant Information")

    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox(
        "Education", ["Graduate", "Not Graduate"]
    )
    self_employed = st.selectbox(
        "Self Employed", ["Yes", "No"]
    )

    applicant_income = st.number_input(
        "Applicant Income", min_value=0, value=5000
    )
    coapplicant_income = st.number_input(
        "Coapplicant Income", min_value=0, value=0
    )
    loan_amount = st.number_input(
        "Loan Amount", min_value=0, value=150
    )
    loan_term = st.number_input(
        "Loan Amount Term (days)", min_value=1, value=360
    )

    credit_history = st.selectbox(
        "Credit History", [1.0, 0.0]
    )
    property_area = st.selectbox(
        "Property Area", ["Urban", "Semiurban", "Rural"]
    )

    submitted = st.form_submit_button("Predict Loan Status")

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

    processed_data = preprocessor.transform(input_data)
    prediction = model.predict(processed_data)[0]

    st.subheader("Prediction Result")

    if prediction == "Y":
        st.success("Loan Approved ✅")
    else:
        st.error("Loan Not Approved ❌")

    st.caption(
        "This is an educational ML prediction, not an actual lending decision."
    )