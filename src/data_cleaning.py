import pandas as pd
from pathlib import Path


# =====================================================
# 1. PROJECT PATH
# =====================================================

project_root = Path(__file__).resolve().parent.parent

dataset_path = (
    project_root
    / "data"
    / "Telco-Customer-Churn.csv"
)


# =====================================================
# 2. LOAD DATA
# =====================================================

df = pd.read_csv(dataset_path)

print("=" * 60)
print("DATA CLEANING")
print("=" * 60)

print("\nOriginal dataset shape:")
print(df.shape)


# =====================================================
# 3. CHECK TOTALCHARGES
# =====================================================

print("\nTotalCharges data type BEFORE cleaning:")
print(df["TotalCharges"].dtype)

print("\nBlank TotalCharges:")
print(
    df["TotalCharges"].astype(str).str.strip().eq("").sum()
)


# =====================================================
# 4. CONVERT TOTALCHARGES TO NUMERIC
# =====================================================

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print("\nTotalCharges data type AFTER cleaning:")
print(df["TotalCharges"].dtype)


# =====================================================
# 5. CHECK MISSING VALUES
# =====================================================

print("\nMissing values after conversion:")
print(df.isnull().sum())


# =====================================================
# 6. REMOVE MISSING TOTALCHARGES
# =====================================================

df = df.dropna(subset=["TotalCharges"])

print("\nShape after removing missing TotalCharges:")
print(df.shape)


# =====================================================
# 7. REMOVE CUSTOMER ID
# =====================================================

df = df.drop("customerID", axis=1)

print("\ncustomerID removed.")


# =====================================================
# 8. FINAL CHECK
# =====================================================

print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal missing values:")
print(df.isnull().sum())


print("\nFinal data types:")
print(df.dtypes)


# =====================================================
# 9. SAVE CLEANED DATASET
# =====================================================

cleaned_path = (
    project_root
    / "data"
    / "cleaned_customer_churn.csv"
)

df.to_csv(cleaned_path, index=False)

print("\n" + "=" * 60)
print("CLEANING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nCleaned dataset saved at:")
print(cleaned_path)