import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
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
# HYPERPARAMETER TUNING - LOGISTIC REGRESSION
# ==============================================================

print("=" * 70)
print("HYPERPARAMETER TUNING")
print("=" * 70)


# --------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

dataset_path = project_root / "data" / "cleaned_customer_churn.csv"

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
# 3. SEPARATE FEATURES AND TARGET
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


print("\nNumerical columns:")
print(numerical_columns)

print("\nCategorical columns:")
print(categorical_columns)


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


print("\nTraining data:")
print(X_train.shape)

print("\nTesting data:")
print(X_test.shape)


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
# 7. CREATE LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------------------

pipeline = Pipeline([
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
])


# --------------------------------------------------------------
# 8. DEFINE PARAMETERS TO TEST
# --------------------------------------------------------------

param_grid = {
    "classifier__C": [
        0.01,
        0.1,
        1,
        10,
        100
    ]
}


print("\nParameters being tested:")
print(param_grid)


# --------------------------------------------------------------
# 9. GRID SEARCH
# --------------------------------------------------------------

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)


print("\n")
print("=" * 70)
print("STARTING GRID SEARCH")
print("=" * 70)

grid_search.fit(X_train, y_train)


# --------------------------------------------------------------
# 10. BEST PARAMETERS
# --------------------------------------------------------------

print("\n")
print("=" * 70)
print("BEST PARAMETERS")
print("=" * 70)

print("\nBest parameters:")
print(grid_search.best_params_)

print("\nBest Cross Validation F1 Score:")
print(round(grid_search.best_score_, 4))


# --------------------------------------------------------------
# 11. BEST MODEL
# --------------------------------------------------------------

best_model = grid_search.best_estimator_


# --------------------------------------------------------------
# 12. PREDICTION
# --------------------------------------------------------------

y_pred = best_model.predict(X_test)

y_probability = best_model.predict_proba(X_test)[:, 1]


# --------------------------------------------------------------
# 13. FINAL TEST EVALUATION
# --------------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


print("\n")
print("=" * 70)
print("TUNED MODEL - TEST SET RESULTS")
print("=" * 70)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")


# --------------------------------------------------------------
# 14. COMPARE WITH BASELINE
# --------------------------------------------------------------

baseline_f1 = 0.6080
baseline_roc_auc = 0.8359

print("\n")
print("=" * 70)
print("BASELINE VS TUNED MODEL")
print("=" * 70)

print("\nF1 Score:")
print(f"Baseline : {baseline_f1:.4f}")
print(f"Tuned    : {f1:.4f}")

print("\nROC-AUC:")
print(f"Baseline : {baseline_roc_auc:.4f}")
print(f"Tuned    : {roc_auc:.4f}")


# --------------------------------------------------------------
# 15. IMPROVEMENT
# --------------------------------------------------------------

f1_improvement = f1 - baseline_f1

roc_auc_improvement = roc_auc - baseline_roc_auc

print("\n")
print("=" * 70)
print("IMPROVEMENT")
print("=" * 70)

print(f"\nF1 improvement     : {f1_improvement:+.4f}")

print(f"ROC-AUC improvement: {roc_auc_improvement:+.4f}")


print("\n")
print("=" * 70)
print("HYPERPARAMETER TUNING COMPLETED")
print("=" * 70)