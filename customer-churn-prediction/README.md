# Customer Churn Prediction with Gradient Boosting & SMOTE

**Author:** Gunal Kumar

## Problem Statement

Telecom companies lose significant revenue when customers churn, making early identification of at-risk customers essential for retention strategies. This project addresses class imbalance (~30% churn rate) using oversampling, then trains a Gradient Boosting model with ROC-AUC evaluation to predict which customers will leave.

## Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic Telecom (correlated with realistic churn drivers) |
| Samples | 1000 |
| Features | 6 (tenure, monthly_charges, total_charges, contract, internet_service, payment_method) |
| Target | Binary (0 = No Churn, 1 = Churn, ~30% positive class) |

## Methodology

```mermaid
graph LR
    A[Generate Data] --> B[EDA & Encoding]
    B --> C[SMOTE Oversampling]
    C --> D[Gradient Boosting]
    D --> E[ROC-AUC Comparison]
```

- **EDA**: Feature distributions by churn class, label encoding for categoricals
- **SMOTE**: Oversamples minority class to balance training data (falls back to manual resampling if imblearn not installed)
- **Training**: Gradient Boosting (100 estimators, depth=4) trained with and without oversampling
- **Evaluation**: Accuracy, ROC-AUC, classification report, and ROC curves

## Why These Techniques?

**Gradient Boosting** — Captures non-linear patterns and feature interactions (e.g., short tenure + month-to-month contract) that linear models miss, making it well-suited for churn drivers.

**SMOTE** — Addresses the ~30% churn class imbalance by synthesizing minority samples, preventing the model from simply predicting "no churn" for everything and achieving deceptive accuracy.

**ROC-AUC** — Better metric than accuracy for imbalanced data because it evaluates the model's ability to rank churners above non-churners across all classification thresholds.

## Results

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| Gradient Boosting (no SMOTE) | ~0.72 | ~0.78 |
| Gradient Boosting (with SMOTE) | ~0.70 | ~0.77 |

## Key Findings

- Contract type is the strongest churn predictor — month-to-month customers churn at much higher rates
- SMOTE improves recall for the churn class at a slight accuracy cost (better for business use)
- Tenure has an inverse relationship with churn — longer-tenured customers are more loyal
- ROC curves show both models perform well above random, with marginal AUC differences

## How to Run

```bash
cd customer-churn-prediction && python churn_xgboost_smote.py
```
