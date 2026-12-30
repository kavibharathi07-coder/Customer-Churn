
from turtle import color

import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

project_root = Path(__file__).resolve().parent.parent

model_path = project_root / "models" / "final_churn_model.pkl"

dataset_path = project_root / "data" / "cleaned_customer_churn.csv"


# ============================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 3. CUSTOM CSS
# ============================================================


st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0E1117;
    color: #FFFFFF;
}

/* Main headings */
h1, h2, h3 {
    color: #FFFFFF !important;
}

/* Metric containers */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D1D5DB !important;
    padding: 20px !important;
    border-radius: 14px !important;
}

/* Metric labels */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
    color: #111827 !important;
    font-weight: 600 !important;
}

/* Metric values */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #000000 !important;
    font-weight: 700 !important;
}

/* Metric delta text */
div[data-testid="stMetricDelta"] {
    color: #111827 !important;
}

/* General text */
.stMarkdown p,
.stMarkdown label {
    color: #E5E7EB;
}

/* Input labels */
div[data-testid="stWidgetLabel"] p {
    color: #FFFFFF !important;
}

/* Input containers */
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #0D9488 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
}

/* Button hover */
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #0F766E !important;
    color: #FFFFFF !important;
}

/* Metric spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

</style>
""", unsafe_allow_html=True)



# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    bundle = joblib.load(model_path)

    return bundle


try:

    model_bundle = load_model()

    model = model_bundle["model"]

    threshold = model_bundle["threshold"]

    feature_columns = model_bundle["feature_columns"]

except FileNotFoundError:

    st.error(
        "Model file not found. Please run "
        "src/final_model_validation.py first."
    )

    st.stop()


# ============================================================
# 5. LOAD DATASET FOR DASHBOARD
# ============================================================

@st.cache_data
def load_dataset():

    return pd.read_csv(dataset_path)


try:

    df = load_dataset()

except FileNotFoundError:

    df = None


# ============================================================
# 6. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">AI Customer Churn Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Customer Retention and Churn Analytics'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ============================================================
# 7. NAVIGATION TABS
# ============================================================

dashboard_tab, prediction_tab, about_tab = st.tabs([
    "📊 Dashboard",
    "🔍 Customer Prediction",
    "ℹ️ About Model"
])


# ============================================================
# 8. DASHBOARD
# ============================================================

with dashboard_tab:

    st.subheader("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    if df is not None:

        total_customers = len(df)

        churn_count = (df["Churn"] == "Yes").sum()

        churn_percentage = (
            churn_count / total_customers
        ) * 100

        retention_count = total_customers - churn_count

    else:

        total_customers = 0
        churn_count = 0
        churn_percentage = 0
        retention_count = 0

    with col1:

        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

    with col2:

        st.metric(
            "Churned Customers",
            f"{churn_count:,}"
        )

    with col3:

        st.metric(
            "Retained Customers",
            f"{retention_count:,}"
        )

    with col4:

        st.metric(
            "Churn Rate",
            f"{churn_percentage:.2f}%"
        )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Customer Churn Distribution")

        if df is not None:

            churn_counts = df["Churn"].value_counts()

            st.bar_chart(churn_counts)

        else:

            st.info("Dataset is unavailable.")

    with right:

        st.subheader("Churn by Contract Type")

        if df is not None:

            contract_churn = pd.crosstab(
                df["Contract"],
                df["Churn"]
            )

            st.bar_chart(contract_churn)

        else:

            st.info("Dataset is unavailable.")

    st.divider()

    st.subheader("Model Performance")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Test F1 Score",
            f"{model_bundle['test_f1'] * 100:.2f}%"
        )

    with metric2:

        st.metric(
            "Test ROC-AUC",
            f"{model_bundle['roc_auc'] * 100:.2f}%"
        )

    with metric3:

        st.metric(
            "Decision Threshold",
            f"{threshold:.2f}"
        )


# ============================================================
# 9. CUSTOMER PREDICTION
# ============================================================

with prediction_tab:

    st.subheader("Predict Customer Churn")

    st.write(
        "Enter the customer details below to estimate "
        "their probability of leaving the service."
    )

    with st.form("customer_prediction_form"):

        st.markdown("### Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior_citizen_label = st.selectbox(
                "Senior Citizen",
                ["No", "Yes"]
            )

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

        with col2:

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        st.divider()

        st.markdown("### Service Information")

        col1, col2 = st.columns(2)

        with col1:

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()

        st.markdown("### Billing Information")

        col1, col2 = st.columns(2)

        with col1:

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        with col2:

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=0.5
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=20000.0,
                value=500.0,
                step=10.0
            )

        st.divider()

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True,
            type="primary"
        )


    # ========================================================
    # 10. PROCESS CUSTOMER PREDICTION
    # ========================================================

    if submitted:

        customer = {

            "gender": gender,

            "SeniorCitizen": (
                1 if senior_citizen_label == "Yes" else 0
            ),

            "Partner": partner,

            "Dependents": dependents,

            "tenure": tenure,

            "PhoneService": phone_service,

            "MultipleLines": multiple_lines,

            "InternetService": internet_service,

            "OnlineSecurity": online_security,

            "OnlineBackup": online_backup,

            "DeviceProtection": device_protection,

            "TechSupport": tech_support,

            "StreamingTV": streaming_tv,

            "StreamingMovies": streaming_movies,

            "Contract": contract,

            "PaperlessBilling": paperless_billing,

            "PaymentMethod": payment_method,

            "MonthlyCharges": monthly_charges,

            "TotalCharges": total_charges
        }

        customer_df = pd.DataFrame([customer])

        # Keep the same feature order used during training

        customer_df = customer_df[feature_columns]

        # Get churn probability

        probability = model.predict_proba(
            customer_df
        )[0][1]

        probability_percentage = probability * 100

        # Apply saved threshold

        if probability >= threshold:

            prediction = "Yes"

        else:

            prediction = "No"

        # Determine business risk category

        if probability >= 0.70:

            risk = "HIGH"

            risk_color = "red"

        elif probability >= 0.40:

            risk = "MEDIUM"

            risk_color = "orange"

        else:

            risk = "LOW"

            risk_color = "green"


        # ====================================================
        # 11. DISPLAY PREDICTION RESULT
        # ====================================================

        st.divider()

        st.subheader("Prediction Result")

        result1, result2, result3 = st.columns(3)

        with result1:

            st.metric(
                "Churn Probability",
                f"{probability_percentage:.2f}%"
            )

        with result2:

            st.metric(
                "Prediction",
                prediction
            )

        with result3:

            st.metric(
                "Risk Level",
                risk
            )

        st.write("### Churn Probability")

        st.progress(float(probability))

        st.caption(
            f"Decision threshold: {threshold:.2f} "
            f"({threshold * 100:.0f}%)"
        )

        if prediction == "Yes":

            st.warning(
                "This customer is predicted to churn."
            )

        else:

            st.success(
                "This customer is predicted to stay."
            )


        # ====================================================
        # 12. BUSINESS RECOMMENDATIONS
        # ====================================================

        st.subheader("Retention Recommendations")

        if risk == "HIGH":

            st.error(
                "High churn risk: immediate attention recommended."
            )

            st.write("""
            - Contact the customer.
            - Review service complaints.
            - Consider a personalized retention offer.
            - Identify possible reasons for dissatisfaction.
            """)

        elif risk == "MEDIUM":

            st.warning(
                "Medium churn risk: proactive engagement recommended."
            )

            st.write("""
            - Monitor customer activity.
            - Check customer satisfaction.
            - Offer suitable service upgrades or discounts.
            - Review contract and billing preferences.
            """)

        else:

            st.success(
                "Low churn risk: maintain customer engagement."
            )

            st.write("""
            - Maintain service quality.
            - Continue customer engagement.
            - Encourage customer loyalty.
            """)


# ============================================================
# 13. ABOUT MODEL
# ============================================================

with about_tab:

    st.subheader("About This Machine Learning Model")

    st.write("""
    This application uses a Logistic Regression model
    developed using the IBM Telco Customer Churn dataset.

    The model predicts whether a telecom customer is likely
    to leave the service based on customer information,
    service usage and billing details.
    """)

    st.divider()

    st.markdown("### Model Details")

    st.write("**Algorithm:** Logistic Regression")

    st.write("**Preprocessing:** StandardScaler + OneHotEncoder")

    st.write("**Decision Threshold:**", threshold)

    st.write("**Target Classes:**")

    st.write("- 0: Customer will stay")

    st.write("- 1: Customer will churn")

    st.divider()

    st.markdown("### Final Test Performance")

    st.write(
        "**F1 Score:**",
        f"{model_bundle['test_f1']:.4f}"
    )

    st.write(
        "**ROC-AUC:**",
        f"{model_bundle['roc_auc']:.4f}"
    )

    st.info(
        "Predictions are estimates from a machine-learning model. "
        "They should support, not replace, business decisions."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Customer Churn Prediction System | "
    "Machine Learning Project"
)
