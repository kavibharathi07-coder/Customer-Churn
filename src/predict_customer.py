
import joblib
import pandas as pd

from pathlib import Path


# ============================================================
# 1. LOAD SAVED MODEL
# ============================================================

project_root = Path(__file__).resolve().parent.parent

model_path = project_root / "models" / "final_churn_model.pkl"

model_bundle = joblib.load(model_path)

model = model_bundle["model"]
threshold = model_bundle["threshold"]
feature_columns = model_bundle["feature_columns"]

print("=" * 60)
print("AI CUSTOMER CHURN PREDICTION SYSTEM")
print("=" * 60)

print("\nModel loaded successfully!")
print("Selected threshold:", threshold)


# ============================================================
# 2. GET CUSTOMER DETAILS
# ============================================================

print("\nEnter Customer Details")
print("-" * 60)

customer = {}

# Numerical inputs

customer["SeniorCitizen"] = int(
    input("Senior Citizen (0 = No, 1 = Yes): ")
)

customer["tenure"] = int(
    input("Tenure (months): ")
)

customer["MonthlyCharges"] = float(
    input("Monthly Charges: ")
)

customer["TotalCharges"] = float(
    input("Total Charges: ")
)


# Categorical inputs

customer["gender"] = input("Gender (Male/Female): ")

customer["Partner"] = input("Partner (Yes/No): ")

customer["Dependents"] = input("Dependents (Yes/No): ")

customer["PhoneService"] = input("Phone Service (Yes/No): ")

customer["MultipleLines"] = input(
    "Multiple Lines (Yes/No/No phone service): "
)

customer["InternetService"] = input(
    "Internet Service (DSL/Fiber optic/No): "
)

customer["OnlineSecurity"] = input(
    "Online Security (Yes/No/No internet service): "
)

customer["OnlineBackup"] = input(
    "Online Backup (Yes/No/No internet service): "
)

customer["DeviceProtection"] = input(
    "Device Protection (Yes/No/No internet service): "
)

customer["TechSupport"] = input(
    "Tech Support (Yes/No/No internet service): "
)

customer["StreamingTV"] = input(
    "Streaming TV (Yes/No/No internet service): "
)

customer["StreamingMovies"] = input(
    "Streaming Movies (Yes/No/No internet service): "
)

customer["Contract"] = input(
    "Contract (Month-to-month/One year/Two year): "
)

customer["PaperlessBilling"] = input(
    "Paperless Billing (Yes/No): "
)

customer["PaymentMethod"] = input(
    "Payment Method (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic)): "
)


# ============================================================
# 3. CONVERT CUSTOMER DATA INTO DATAFRAME
# ============================================================

customer_df = pd.DataFrame([customer])

# Ensure columns are in the same order used during training
customer_df = customer_df[feature_columns]

print("\nCustomer details received successfully!")


# ============================================================
# 4. PREDICT CHURN PROBABILITY
# ============================================================

churn_probability = model.predict_proba(customer_df)[0][1]

churn_percentage = churn_probability * 100


# ============================================================
# 5. PREDICT CHURN USING SELECTED THRESHOLD
# ============================================================

if churn_probability >= threshold:

    prediction = "Yes"

else:

    prediction = "No"


# ============================================================
# 6. IDENTIFY CUSTOMER RISK LEVEL
# ============================================================

if churn_probability >= 0.70:

    risk_level = "HIGH"

elif churn_probability >= 0.40:

    risk_level = "MEDIUM"

else:

    risk_level = "LOW"


# ============================================================
# 7. DISPLAY FINAL PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("CUSTOMER CHURN PREDICTION RESULT")
print("=" * 60)

print("Churn Probability :", round(churn_percentage, 2), "%")

print("Selected Threshold:", threshold)

print("Churn Prediction  :", prediction)

print("Customer Risk     :", risk_level)

print("=" * 60)


# ============================================================
# 8. DISPLAY BUSINESS RECOMMENDATION
# ============================================================

print("\nBUSINESS RECOMMENDATION")
print("-" * 60)

if risk_level == "HIGH":

    print("Customer has a high probability of leaving.")

    print("Suggested Actions:")
    print("- Contact the customer immediately.")
    print("- Offer a suitable retention discount.")
    print("- Review customer complaints and service issues.")

elif risk_level == "MEDIUM":

    print("Customer shows a moderate churn risk.")

    print("Suggested Actions:")
    print("- Monitor customer activity.")
    print("- Provide personalized offers.")
    print("- Check customer satisfaction.")

else:

    print("Customer currently has a low churn risk.")

    print("Suggested Actions:")
    print("- Continue regular customer engagement.")
    print("- Maintain service quality.")
    print("- Encourage customer loyalty.")

print("=" * 60)
