import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    StratifiedKFold
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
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

print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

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
# 4. FEATURES AND TARGET
# =====================================================

X = df.drop("Churn", axis=1)

y = df["Churn"]


# =====================================================
# 5. COLUMN IDENTIFICATION
# =====================================================

numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()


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
# 7. PREPROCESSOR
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
# 8. DEFINE MODELS
# =====================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# =====================================================
# 9. CROSS VALIDATION
# =====================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# =====================================================
# 10. CROSS VALIDATION SCORING
# =====================================================

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}


print("\n" + "=" * 70)
print("5-FOLD CROSS VALIDATION")
print("=" * 70)


cv_results = []


for name, classifier in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    result = {
        "Model": name,
        "CV Accuracy": scores["test_accuracy"].mean(),
        "CV Precision": scores["test_precision"].mean(),
        "CV Recall": scores["test_recall"].mean(),
        "CV F1": scores["test_f1"].mean(),
        "CV ROC-AUC": scores["test_roc_auc"].mean()
    }

    cv_results.append(result)


# =====================================================
# 11. DISPLAY CROSS VALIDATION RESULTS
# =====================================================

results_df = pd.DataFrame(cv_results)

print("\nCross Validation Results:")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# =====================================================
# 12. TEST SET EVALUATION
# =====================================================

print("\n" + "=" * 70)
print("FINAL TEST SET EVALUATION")
print("=" * 70)


test_results = []


for name, classifier in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    y_pred = pipeline.predict(X_test)

    y_probability = pipeline.predict_proba(
        X_test
    )[:, 1]

    result = {
        "Model": name,
        "Accuracy": accuracy_score(
            y_test,
            y_pred
        ),

        "Precision": precision_score(
            y_test,
            y_pred
        ),

        "Recall": recall_score(
            y_test,
            y_pred
        ),

        "F1": f1_score(
            y_test,
            y_pred
        ),

        "ROC-AUC": roc_auc_score(
            y_test,
            y_probability
        )
    }

    test_results.append(result)


# =====================================================
# 13. DISPLAY TEST RESULTS
# =====================================================

test_results_df = pd.DataFrame(
    test_results
)

print("\nTest Set Results:")

print(
    test_results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# =====================================================
# 14. BEST MODEL
# =====================================================

best_model = test_results_df.loc[
    test_results_df["F1"].idxmax()
]

print("\n" + "=" * 70)
print("BEST MODEL BASED ON F1 SCORE")
print("=" * 70)

print("\nModel:")
print(best_model["Model"])

print(f"\nAccuracy : {best_model['Accuracy']:.4f}")
print(f"Precision: {best_model['Precision']:.4f}")
print(f"Recall   : {best_model['Recall']:.4f}")
print(f"F1 Score : {best_model['F1']:.4f}")
print(f"ROC-AUC  : {best_model['ROC-AUC']:.4f}")


print("\n" + "=" * 70)
print("MODEL EVALUATION COMPLETED")
print("=" * 70)