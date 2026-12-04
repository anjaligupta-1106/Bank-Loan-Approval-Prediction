import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Loan Approval System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1100px;
}

.main-title {
    text-align: center;
    color: #12345a;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    color: #12345a;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

.info-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e2e8f0;
    margin-bottom: 20px;
}

.result-success {
    background: #e8f8ef;
    border: 2px solid #22c55e;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
}

.result-failure {
    background: #fff0f0;
    border: 2px solid #ef4444;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
}

.result-title {
    font-size: 28px;
    font-weight: bold;
}

.stButton > button {
    width: 100%;
    height: 50px;
    background: linear-gradient(90deg, #1456a0, #2878ce);
    color: white;
    font-size: 17px;
    font-weight: bold;
    border-radius: 10px;
    border: none;
}

.stButton > button:hover {
    background: #0d3f78;
    color: white;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# LOAD MODEL
# -----------------------------------

@st.cache_resource
def load_model():
    artifacts = joblib.load("loan_approval_model.pkl")

    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]

    return preprocessor, model


try:
    preprocessor, model = load_model()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# -----------------------------------
# HEADER
# -----------------------------------

st.markdown(
    '<div class="main-title">🏦 Bank Loan Approval System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Machine Learning Based Loan Eligibility Prediction</div>',
    unsafe_allow_html=True
)

st.divider()

st.markdown("""
<div class="info-card">
    <h3 style="color:#12345a;">Welcome to Loan Prediction Portal 👋</h3>
    <p style="color:#64748b;">
    Enter the applicant's personal, financial and property details.
    Our Machine Learning model will analyze the information
    and predict whether the loan is likely to be approved.
    </p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------
# INPUT FORM
# -----------------------------------

st.markdown(
    '<div class="section-title">👤 Applicant Information</div>',
    unsafe_allow_html=True
)

with st.form("loan_form"):

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Personal Details")

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        married = st.selectbox(
            "Marital Status",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Number of Dependents",
            ["0", "1", "2", "3+"]
        )

        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

        self_employed = st.selectbox(
            "Self Employed",
            ["Yes", "No"]
        )

    with col2:

        st.subheader("Financial Details")

        applicant_income = st.number_input(
            "Applicant Income",
            min_value=0,
            value=5000,
            step=500
        )

        coapplicant_income = st.number_input(
            "Coapplicant Income",
            min_value=0,
            value=0,
            step=500
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0,
            value=150,
            step=10
        )

        loan_term = st.number_input(
            "Loan Term (Days)",
            min_value=1,
            value=360
        )

        credit_history = st.selectbox(
            "Credit History",
            [1.0, 0.0],
            format_func=lambda x: "Good" if x == 1.0 else "Poor"
        )

    st.divider()

    st.subheader("🏠 Property Information")

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status"
    )


# -----------------------------------
# PREDICTION
# -----------------------------------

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

        st.divider()

        st.markdown(
            '<div class="section-title">📊 Prediction Result</div>',
            unsafe_allow_html=True
        )

        if prediction == "Y":

            st.markdown("""
            <div class="result-success">
                <div class="result-title" style="color:#15803d;">
                    ✅ Loan Approved!
                </div>
                <p style="color:#166534; font-size:16px;">
                    Congratulations! Based on the provided information,
                    the model predicts that this loan application
                    is likely to be approved.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-failure">
                <div class="result-title" style="color:#dc2626;">
                    ❌ Loan Not Approved
                </div>
                <p style="color:#991b1b; font-size:16px;">
                    Based on the provided information,
                    the model predicts that this loan application
                    is unlikely to be approved.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Prediction probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(processed_data)[0]

            approved_index = list(model.classes_).index("Y")

            confidence = probabilities[approved_index] * 100

            st.write("")

            st.metric(
                "Loan Approval Probability",
                f"{confidence:.2f}%"
            )

            st.progress(float(confidence / 100))

        st.caption(
            "Note: This is a machine learning prediction, "
            "not an official bank loan approval decision."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("""
<div class="footer">
    🏦 Bank Loan Approval Prediction System |
    Powered by Machine Learning & Streamlit
</div>
""", unsafe_allow_html=True)
