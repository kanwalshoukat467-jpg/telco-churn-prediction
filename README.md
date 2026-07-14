# Telco Customer Churn Prediction

Predicting which customers are likely to cancel their telecom subscription,
using the IBM Telco Customer Churn dataset (7,043 customers, 21 features).

## Problem

Telecom providers lose revenue every time a customer churns, and it's far
cheaper to retain an at-risk customer than to acquire a new one. This project
builds a model that flags customers likely to churn so a retention team can
act before they leave, and a Power BI dashboard that surfaces churn drivers
for non-technical stakeholders.

## Approach

1. **Data cleaning** — `TotalCharges` loads as text because 11 new customers
   (0 tenure) have blank values instead of numbers; these are coerced to
   numeric and filled with 0.
2. **Preprocessing pipeline** — `ColumnTransformer` with median imputation +
   standard scaling for numeric features, most-frequent imputation + one-hot
   encoding for categorical features.
3. **Class imbalance** — the target is ~73% No Churn / 27% Churn, so
   `RandomOverSampler` is applied inside the pipeline (fit on training folds
   only, to avoid leakage into cross-validation).
4. **Model comparison** — Logistic Regression, Random Forest, and XGBoost,
   each tuned with 5-fold `GridSearchCV`, optimizing **ROC-AUC** rather than
   accuracy (accuracy is a misleading metric on imbalanced data — a model
   that never predicts churn would still score ~73%).
5. **Evaluation** — confusion matrix, classification report, and ROC curve
   on a held-out 20% test set.

## Results

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** | **0.845** |
| XGBoost | 0.845 |
| Random Forest | 0.845 |

All three models converge to essentially the same performance ceiling on
this dataset — Logistic Regression was selected as the final model since it
matches the more complex models' accuracy while being simpler to explain to
a non-technical retention team (a plus for this use case).

**Test set performance** (held-out 20%, 1,409 customers):

| | Precision | Recall | F1 |
|---|---|---|---|
| No Churn | 0.90 | 0.71 | 0.80 |
| Churn | 0.50 | 0.79 | 0.61 |

**Test ROC-AUC: 0.841**

The model is deliberately tuned to catch churners (79% recall on the churn
class) at the cost of some false positives — for a retention use case, missing
an at-risk customer is more costly than an unnecessary retention offer.

![Confusion Matrix](outputs/confusion_matrix.png)
![ROC Curve](outputs/roc_curve.png)

## Key churn drivers (from EDA)

- **Contract type** is the strongest signal — month-to-month customers churn
  far more than customers on 1- or 2-year contracts.
- **Tenure** — churners are concentrated in the first few months.
- **Monthly charges** — higher bills correlate with higher churn.

Full exploration in [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

## Dashboard

A companion Power BI dashboard ([`dashboard/telco-customerz_churn_dashboard.pbix`](dashboard/telco-customerz_churn_dashboard.pbix))
presents these churn drivers, KPIs, and segment-level breakdowns for a
business audience. Open with Power BI Desktop to explore interactively.

## Project structure

```
telco-churn-prediction/
├── README.md
├── requirements.txt
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── 01_eda.ipynb            # exploratory analysis
├── src/
│   ├── preprocess.py           # data loading + preprocessing pipeline
│   ├── train.py                # trains & compares 3 models via GridSearchCV
│   └── evaluate.py             # test-set metrics + plots
├── outputs/                    # generated metrics, plots, saved model
└── dashboard/
    └── telco-customerz_churn_dashboard.pbix
```

## How to run

```bash
pip install -r requirements.txt

# from the project root
PYTHONPATH=src python3 src/train.py      # trains & compares all 3 models
PYTHONPATH=src python3 src/evaluate.py   # evaluates the best model on test set
```

## What I'd improve next

- Try SMOTE instead of random oversampling to compare imbalance-handling strategies.
- Add SHAP values for per-customer explanations, not just global feature importance.
- Cost-sensitive threshold tuning based on estimated retention-offer cost vs. customer lifetime value.

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 rows, 21 columns, publicly available on Kaggle.
