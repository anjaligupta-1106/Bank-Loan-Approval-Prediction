import streamlit as st
import pandas as pd
import joblib

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Bank Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #101820;
    color: #FFFFFF;
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
}

h1, h2, h3, h4, p, label {
    color: #FFFFFF !important;
}

.brand {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #60A5FA;
}

.tagline {
    text-align: center;
    font-size: 16px;
    color: #CBD5E1;
    margin-bottom: 30px;
}

.section-title {
    color: #60A5FA;
    font-size: 22px;
    font-weight: bold;
    margin-top: 15px;
    margin-bottom: 15px;
}

div[data-testid="stForm"] {
    background-color: #1C2935;
    border: 1px solid #334155;
    padding: 25px;
    border-radius: 15px;
}

div[data-baseweb="select"] > div {
    background-color: #253746;
    color: white;
}

div[data-testid="stNumberInput"] input {
    background-color: #253746;
    color: white;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563EB;
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-size: 16px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #1D4ED8;
    border: 1px solid #60A5FA;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# LOAD TRAINED MODEL
# ---------------------------------

@st.cache_resource
def load_artifacts():

    artifacts = joblib.load("loan_approval_model.pkl")

    return artifacts


try:

    artifacts = load_artifacts()

    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]

except Exception as e:

    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()


# ---------------------------------
# HEADER
# ---------------------------------

st.markdown(
    '<div class="brand">🏦 Bank Loan Approval Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="tagline">'
    'Enter applicant details to predict loan approval.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Welcome! Enter applicant information below "
    "to get a machine learning prediction."
)


# ---------------------------------
# APPLICATION FORM
# ---------------------------------

with st.form("loan_application"):

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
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
        '<div class="section-title">💰 Financial Information</div>',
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
        [1.0, 0.0],
        format_func=lambda x: "Good (1)" if x == 1.0 else "Poor (0)"
    )

    st.write("")

    submitted = st.form_submit_button(
        "🔍 Predict Loan Status",
        use_container_width=True
    )


# ---------------------------------
# PREDICTION
# ---------------------------------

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

        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Prediction Result</div>',
            unsafe_allow_html=True
        )

        if prediction == "Y":

            st.success("✅ Loan Approved!")

            st.write(
                "The model predicts that this application "
                "is likely to be approved."
            )

        elif prediction == "N":

            st.error("❌ Loan Not Approved")

            st.write(
                "The model predicts that this application "
                "is likely to be rejected."
            )

        else:

            st.warning("Unexpected prediction result.")

    except Exception as e:

        st.error("Prediction failed. Please check the application inputs.")
        st.exception(e)


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")

st.markdown(
    '<div class="footer">'
    '🏦 LoanWise | Machine Learning Project'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "For educational purposes only. "
    "This prediction is not an actual bank lending decision."
)
