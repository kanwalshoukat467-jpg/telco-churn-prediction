"""
Data loading and preprocessing utilities for the Telco Customer Churn project.

Handles the two real data-quality issues in the raw IBM Telco dataset:
  1. `TotalCharges` is read as an object/string column because 11 rows contain
     blank strings (new customers with 0 tenure) instead of numeric values.
  2. `customerID` is a unique identifier that should never be used as a model
     feature.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COL = "customerID"


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV and fix known data-quality issues."""
    df = pd.read_csv(path)

    # TotalCharges has blank strings for customers with 0 tenure; coerce to
    # numeric and fill with 0 (no tenure -> no charges yet), which is more
    # defensible than imputing with the median of unrelated customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Encode the target as 0/1 for sklearn metrics (roc_auc_score, etc.)
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    return df


def get_feature_lists(df: pd.DataFrame):
    """Split columns into numeric and categorical feature lists."""
    features = [c for c in df.columns if c not in (ID_COL, TARGET)]
    num_features = df[features].select_dtypes(include="number").columns.tolist()
    cat_features = [c for c in features if c not in num_features]
    return num_features, cat_features


def build_preprocessor(num_features, cat_features) -> ColumnTransformer:
    """Build the numeric + categorical preprocessing pipeline."""
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features),
    ])

    return preprocessor
