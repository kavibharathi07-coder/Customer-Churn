
import pandas as pd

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
    roc_auc_score
)


# ==============================================================
# CLASSIFICATION THRESHOLD TUNING
# ==============================================================

print("=" * 70)
print("CLASSIFICATION THRESHOLD TUNING")
print("=" * 70)


# --------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

dataset_path = (
    project_root / "data" / "cleaned_customer_churn.csv"
)

df = pd.read_csv(dataset_path)

print("\nDataset shape:")
print(df.shape)


# --------------------------------------------------------------
# 2. CONVERT TARGET
# --------------------------------------------------------------

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# --------------------------------------------------------------
# 3. FEATURES AND TARGET
# --------------------------------------------------------------

X = df.drop("Churn", axis=1)

y = df["Churn"]


# --------------------------------------------------------------
# 4. IDENTIFY COLUMNS
# --------------------------------------------------------------

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()


# --------------------------------------------------------------
# 5. TRAIN / TEST SPLIT
# --------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------------------
# 6. PREPROCESSING
# --------------------------------------------------------------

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


# --------------------------------------------------------------
# 7. ORIGINAL LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])


# --------------------------------------------------------------
# 8. TRAIN MODEL
# --------------------------------------------------------------

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)


# --------------------------------------------------------------
# 9. GET CHURN PROBABILITIES
# --------------------------------------------------------------

y_probability = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------------------
# 10. TEST DIFFERENT THRESHOLDS
# --------------------------------------------------------------

thresholds = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]

results = []

print("\n")
print("=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

for threshold in thresholds:

    # Convert probabilities into predictions
    y_pred = (
        y_probability >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })


# --------------------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------------------

results_df = pd.DataFrame(results)

print(
    results_df.to_string(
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


# --------------------------------------------------------------
# 12. FIND BEST THRESHOLD
# --------------------------------------------------------------

best_index = results_df["F1"].idxmax()

best_result = results_df.loc[best_index]

best_threshold = best_result["Threshold"]


print("\n")
print("=" * 70)
print("BEST THRESHOLD")
print("=" * 70)

print(f"\nBest Threshold: {best_threshold:.2f}")

print(f"Accuracy : {best_result['Accuracy']:.4f}")
print(f"Precision: {best_result['Precision']:.4f}")
print(f"Recall   : {best_result['Recall']:.4f}")
print(f"F1 Score : {best_result['F1']:.4f}")


# --------------------------------------------------------------
# 13. COMPARE WITH DEFAULT THRESHOLD
# --------------------------------------------------------------

default_result = results_df[
    results_df["Threshold"] == 0.50
].iloc[0]


print("\n")
print("=" * 70)
print("DEFAULT VS BEST THRESHOLD")
print("=" * 70)

print("\nF1 Score:")

print(
    f"Default (0.50): "
    f"{default_result['F1']:.4f}"
)

print(
    f"Best ({best_threshold:.2f}): "
    f"{best_result['F1']:.4f}"
)

print("\nRecall:")

print(
    f"Default (0.50): "
    f"{default_result['Recall']:.4f}"
)

print(
    f"Best ({best_threshold:.2f}): "
    f"{best_result['Recall']:.4f}"
)


# --------------------------------------------------------------
# 14. ROC-AUC
# --------------------------------------------------------------

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

print("\nROC-AUC:", round(roc_auc, 4))


print("\n")
print("=" * 70)
print("THRESHOLD TUNING COMPLETED")
print("=" * 70)
