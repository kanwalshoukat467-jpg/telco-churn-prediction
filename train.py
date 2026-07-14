"""
Train and compare multiple churn-prediction models.

Compares Logistic Regression, Random Forest, and XGBoost using a shared
preprocessing pipeline, class-imbalance handling via RandomOverSampler,
and 5-fold cross-validated hyperparameter search. Saves the best overall
model to outputs/best_model.joblib.
"""

import json
import os

import joblib
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier

from preprocess import TARGET, build_preprocessor, get_feature_lists, load_data

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42


MODEL_GRID = {
    "logistic_regression": {
        "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "param_grid": {
            "classifier__C": [0.01, 0.1, 1, 10],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
    },
    "random_forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10, None],
        },
    },
    "xgboost": {
        "estimator": XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE
        ),
        "param_grid": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5, 7],
            "classifier__learning_rate": [0.01, 0.1],
        },
    },
}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    num_features, cat_features = get_feature_lists(df)
    X = df[num_features + cat_features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(num_features, cat_features)

    results = {}
    best_overall = {"name": None, "score": -1, "estimator": None}

    for name, cfg in MODEL_GRID.items():
        print(f"\n=== Training {name} ===")

        pipe = ImbPipeline(steps=[
            ("preprocessor", preprocessor),
            ("oversample", RandomOverSampler(random_state=RANDOM_STATE)),
            ("classifier", cfg["estimator"]),
        ])

        search = GridSearchCV(
            pipe,
            cfg["param_grid"],
            cv=5,
            scoring="roc_auc",  # more meaningful than accuracy on imbalanced data
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        print(f"Best params: {search.best_params_}")
        print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

        results[name] = {
            "best_params": search.best_params_,
            "cv_roc_auc": search.best_score_,
        }

        if search.best_score_ > best_overall["score"]:
            best_overall = {
                "name": name,
                "score": search.best_score_,
                "estimator": search.best_estimator_,
            }

    # Persist everything needed for evaluate.py
    joblib.dump(best_overall["estimator"], os.path.join(OUTPUT_DIR, "best_model.joblib"))
    X_test.to_csv(os.path.join(OUTPUT_DIR, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), index=False)

    with open(os.path.join(OUTPUT_DIR, "cv_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBest model overall: {best_overall['name']} "
          f"(CV ROC-AUC = {best_overall['score']:.4f})")
    print(f"Saved to {OUTPUT_DIR}/best_model.joblib")


if __name__ == "__main__":
    main()
