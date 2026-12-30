
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. LOAD CLEANED DATASET
# ============================================================

project_root = Path(__file__).resolve().parent.parent

dataset_path = project_root / "data" / "cleaned_customer_churn.csv"

df = pd.read_csv(dataset_path)

print("=" * 60)
print("FINAL MODEL VALIDATION")
print("=" * 60)

print("\nDataset shape:")
print(df.shape)


# ============================================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================================

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# ============================================================
# 3. SPLIT DATA INTO TRAIN, VALIDATION AND TEST
# ============================================================

# First: separate final test data (20%)

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second: divide remaining 80% into training and validation

X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    random_state=42,
    stratify=y_dev
)

print("\nDataset splitting:")
print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 4. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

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


# ============================================================
# 5. CREATE PREPROCESSING PIPELINE
# ============================================================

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


# ============================================================
# 6. CREATE LOGISTIC REGRESSION MODEL
# ============================================================

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ]
)


# ============================================================
# 7. TRAIN MODEL USING TRAINING DATA ONLY
# ============================================================

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Model training completed!")


# ============================================================
# 8. FIND BEST THRESHOLD USING VALIDATION DATA
# ============================================================

validation_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.30, 0.71, 0.01)

validation_results = []

for threshold in thresholds:

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_val,
        validation_predictions
    )

    precision = precision_score(
        y_val,
        validation_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        validation_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        validation_predictions,
        zero_division=0
    )

    validation_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


validation_df = pd.DataFrame(validation_results)

print("\n" + "=" * 60)
print("VALIDATION THRESHOLD RESULTS")
print("=" * 60)

print(
    validation_df.to_string(
        index=False,
        formatters={
            "Threshold": "{:.2f}".format,
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format
        }
    )
)


# ============================================================
# 9. SELECT BEST VALIDATION THRESHOLD
# ============================================================

best_row = validation_df.loc[
    validation_df["F1"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\nBest Validation Threshold:", round(best_threshold, 2))

print("Validation Accuracy :", round(best_row["Accuracy"], 4))
print("Validation Precision:", round(best_row["Precision"], 4))
print("Validation Recall   :", round(best_row["Recall"], 4))
print("Validation F1 Score :", round(best_row["F1"], 4))


# ============================================================
# 10. FINAL EVALUATION USING UNTOUCHED TEST DATA
# ============================================================

test_probabilities = model.predict_proba(X_test)[:, 1]

# Predictions using selected validation threshold

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# Predictions using default threshold 0.50 for comparison

default_predictions = (
    test_probabilities >= 0.50
).astype(int)


# ============================================================
# 11. EVALUATION FUNCTION
# ============================================================

def evaluate_model(y_true, predictions, probabilities, title):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print("Accuracy :", round(
        accuracy_score(y_true, predictions), 4
    ))

    print("Precision:", round(
        precision_score(y_true, predictions, zero_division=0), 4
    ))

    print("Recall   :", round(
        recall_score(y_true, predictions, zero_division=0), 4
    ))

    print("F1 Score :", round(
        f1_score(y_true, predictions, zero_division=0), 4
    ))

    print("ROC-AUC  :", round(
        roc_auc_score(y_true, probabilities), 4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        predictions,
        zero_division=0
    ))


# ============================================================
# 12. COMPARE DEFAULT AND SELECTED THRESHOLD ON TEST DATA
# ============================================================

evaluate_model(
    y_test,
    default_predictions,
    test_probabilities,
    "TEST RESULTS - DEFAULT THRESHOLD (0.50)"
)

evaluate_model(
    y_test,
    test_predictions,
    test_probabilities,
    "FINAL TEST RESULTS - VALIDATION SELECTED THRESHOLD"
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL MODEL VALIDATION SUMMARY")
print("=" * 60)

print("Selected Threshold:", round(best_threshold, 2))

print(
    "Default Test F1:",
    round(f1_score(y_test, default_predictions), 4)
)

print(
    "Final Test F1:",
    round(f1_score(y_test, test_predictions), 4)
)

print(
    "Final Test Recall:",
    round(recall_score(y_test, test_predictions), 4)
)

print("\nFinal validation completed!")


# ============================================================
# 14. SAVE FINAL VALIDATED MODEL
# ============================================================

models_path = project_root / "models"

# Create models folder if it does not exist
models_path.mkdir(parents=True, exist_ok=True)

# Store model and related information together
model_bundle = {
    "model": model,
    "threshold": best_threshold,
    "feature_columns": X.columns.tolist(),
    "model_name": "Logistic Regression",
    "roc_auc": roc_auc_score(y_test, test_probabilities),
    "test_f1": f1_score(y_test, test_predictions)
}

# Save model bundle
model_path = models_path / "final_churn_model.pkl"

joblib.dump(model_bundle, model_path)

print("\n" + "=" * 60)
print("MODEL SAVING")
print("=" * 60)

print("Model saved successfully!")
print("Location:", model_path)
print("Selected threshold:", best_threshold)
print("Model name:", model_bundle["model_name"])
