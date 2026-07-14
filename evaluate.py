"""
Evaluate the saved best model on the held-out test set.

Produces:
  - outputs/classification_report.txt
  - outputs/confusion_matrix.png
  - outputs/roc_curve.png
  - outputs/feature_importance.png (for tree-based models)
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

OUTPUT_DIR = "outputs"


def main():
    model = joblib.load(os.path.join(OUTPUT_DIR, "best_model.joblib"))
    X_test = pd.read_csv(os.path.join(OUTPUT_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(OUTPUT_DIR, "y_test.csv")).iloc[:, 0]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # --- Classification report ---
    report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])
    auc = roc_auc_score(y_test, y_proba)
    print(report)
    print(f"Test ROC-AUC: {auc:.4f}")

    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
        f.write(f"\nTest ROC-AUC: {auc:.4f}\n")

    # --- Confusion matrix ---
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    plt.title("Confusion Matrix — Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # --- ROC curve ---
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    plt.title(f"ROC Curve (AUC = {auc:.3f})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # --- Feature importance (tree-based models only) ---
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        preprocessor = model.named_steps["preprocessor"]
        feature_names = preprocessor.get_feature_names_out()
        importances = classifier.feature_importances_

        top_idx = np.argsort(importances)[-15:]
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.barplot(x=importances[top_idx], y=np.array(feature_names)[top_idx], ax=ax)
        plt.title("Top 15 Feature Importances")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
        plt.close()

    print(f"\nPlots and report saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
