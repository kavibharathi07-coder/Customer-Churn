import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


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
# 2. LOAD DATA
# =====================================================

df = pd.read_csv(dataset_path)

print("=" * 60)
print("LOGISTIC REGRESSION MODEL")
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
# 5. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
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
# 7. CREATE PREPROCESSOR
# =====================================================

preprocessor = ColumnTransformer(
    transformers=[
        
        (
            "num",
            StandardScaler(),
            numerical_columns
        ),

        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ]
)


# =====================================================
# 8. CREATE LOGISTIC REGRESSION PIPELINE
# =====================================================

model = Pipeline(
    steps=[
        
        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000
            )
        )
    ]
)


# =====================================================
# 9. TRAIN MODEL
# =====================================================

print("\nTraining Logistic Regression...")

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# =====================================================
# 10. MAKE PREDICTIONS
# =====================================================

y_pred = model.predict(X_test)


# =====================================================
# 11. EVALUATE MODEL
# =====================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)


# =====================================================
# 12. DISPLAY METRICS
# =====================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# =====================================================
# 13. CLASSIFICATION REPORT
# =====================================================

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)


# =====================================================
# 14. CONFUSION MATRIX
# =====================================================

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)


print("\n" + "=" * 60)
print("LOGISTIC REGRESSION COMPLETED")
print("=" * 60)