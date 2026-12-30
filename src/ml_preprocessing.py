import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split


# =====================================================
# 1. PROJECT PATH
# =====================================================

project_root = Path(__file__).resolve().parent.parent

dataset_path = (
    project_root
    / "data"
    / "cleaned_customer_churn.csv"
)


# =====================================================
# 2. LOAD CLEANED DATA
# =====================================================

df = pd.read_csv(dataset_path)

print("=" * 60)
print("ML PREPROCESSING")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)


# =====================================================
# 3. CONVERT TARGET
# =====================================================

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# =====================================================
# 4. SEPARATE FEATURES AND TARGET
# =====================================================

X = df.drop("Churn", axis=1)

y = df["Churn"]


# =====================================================
# 5. IDENTIFY COLUMNS
# =====================================================

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()


print("\nNumerical columns:")
print(numerical_columns)

print("\nCategorical columns:")
print(categorical_columns)


# =====================================================
# 6. TRAIN / TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =====================================================
# 7. DISPLAY SPLIT INFORMATION
# =====================================================

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT")
print("=" * 60)

print("\nTraining features:")
print(X_train.shape)

print("\nTesting features:")
print(X_test.shape)

print("\nTraining target:")
print(y_train.shape)

print("\nTesting target:")
print(y_test.shape)


# =====================================================
# 8. CHECK CHURN DISTRIBUTION
# =====================================================

print("\nChurn distribution in full dataset:")
print(y.value_counts(normalize=True))

print("\nChurn distribution in training data:")
print(y_train.value_counts(normalize=True))

print("\nChurn distribution in testing data:")
print(y_test.value_counts(normalize=True))


# =====================================================
# 9. FINAL CHECK
# =====================================================

print("\nMissing values in X_train:")
print(X_train.isnull().sum().sum())

print("\nMissing values in X_test:")
print(X_test.isnull().sum().sum())

print("\nMissing values in y_train:")
print(y_train.isnull().sum())

print("\nMissing values in y_test:")
print(y_test.isnull().sum())

print("\n" + "=" * 60)
print("TRAIN / TEST SPLIT COMPLETED")
print("=" * 60)