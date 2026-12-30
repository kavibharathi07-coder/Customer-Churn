import pandas as pd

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
# LOGISTIC REGRESSION - CLASS WEIGHT TUNING
# ==============================================================

print("=" * 70)
print("LOGISTIC REGRESSION - CLASS IMBALANCE")
print("=" * 70)


# --------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

dataset_path = (
    project_root / "data" / "cleaned_customer_churn.csv"
)

df = pd.read_csv(dataset_path)


# --------------------------------------------------------------
# 2. TARGET CONVERSION
# --------------------------------------------------------------

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# --------------------------------------------------------------
# 3. FEATURES / TARGET
# --------------------------------------------------------------

X = df.drop("Churn", axis=1)

y = df["Churn"]


# --------------------------------------------------------------
# 4. COLUMNS
# --------------------------------------------------------------

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()


# --------------------------------------------------------------
# 5. TRAIN TEST SPLIT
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
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_columns
        )
    ]
)


# --------------------------------------------------------------
# 7. PIPELINE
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
# 8. PARAMETERS
# --------------------------------------------------------------

param_grid = {

    "classifier__C": [
        0.01,
        0.1,
        1,
        10,
        100
    ],

    "classifier__class_weight": [
        None,
        "balanced"
    ]
}


print("\nParameters being tested:")
print(param_grid)


# --------------------------------------------------------------
# 9. GRID SEARCH
# --------------------------------------------------------------

grid_search = GridSearchCV(

    pipeline,

    param_grid,

    cv=5,

    scoring="f1",

    n_jobs=-1,

    verbose=1
)


print("\n")
print("=" * 70)
print("STARTING GRID SEARCH")
print("=" * 70)


grid_search.fit(
    X_train,
    y_train
)


# --------------------------------------------------------------
# 10. BEST PARAMETERS
# --------------------------------------------------------------

print("\n")
print("=" * 70)
print("BEST PARAMETERS")
print("=" * 70)

print("\nBest parameters:")

print(
    grid_search.best_params_
)

print("\nBest CV F1:")

print(
    round(
        grid_search.best_score_,
        4
    )
)


# --------------------------------------------------------------
# 11. BEST MODEL
# --------------------------------------------------------------

best_model = grid_search.best_estimator_


# --------------------------------------------------------------
# 12. TEST PREDICTION
# --------------------------------------------------------------

y_pred = best_model.predict(X_test)

y_probability = (
    best_model.predict_proba(X_test)[:, 1]
)


# --------------------------------------------------------------
# 13. METRICS
# --------------------------------------------------------------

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

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# --------------------------------------------------------------
# 14. RESULTS
# --------------------------------------------------------------

print("\n")
print("=" * 70)
print("CLASS-BALANCED MODEL - TEST RESULTS")
print("=" * 70)

print(f"\nAccuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")


# --------------------------------------------------------------
# 15. COMPARE WITH CURRENT BEST
# --------------------------------------------------------------

baseline_f1 = 0.6080
baseline_recall = 0.5722
baseline_roc_auc = 0.8359

print("\n")
print("=" * 70)
print("CURRENT BEST VS CLASS-BALANCED MODEL")
print("=" * 70)

print("\nF1:")
print(f"Current Best : {baseline_f1:.4f}")
print(f"Balanced     : {f1:.4f}")

print("\nRecall:")
print(f"Current Best : {baseline_recall:.4f}")
print(f"Balanced     : {recall:.4f}")

print("\nROC-AUC:")
print(f"Current Best : {baseline_roc_auc:.4f}")
print(f"Balanced     : {roc_auc:.4f}")


print("\n")
print("=" * 70)
print("CLASS IMBALANCE TUNING COMPLETED")
print("=" * 70)