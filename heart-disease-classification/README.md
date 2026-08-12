# Heart Disease Classification with PCA & AdaBoost

**Author:** Gunal Kumar

## Problem Statement

Heart disease is a leading cause of death globally, and early detection through clinical measurements can save lives. This project builds a classification pipeline that reduces 14 clinical features to 2D for visualization using PCA, then compares Logistic Regression (baseline) against AdaBoost for predicting heart disease presence.

## Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic (mimics UCI Cleveland) |
| Samples | 303 |
| Features | 14 (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal) |
| Target | Binary (0 = Healthy, 1 = Disease) |

## Methodology

```mermaid
graph LR
    A[Generate Data] --> B[EDA & Correlation]
    B --> C[StandardScaler + PCA]
    C --> D[Train Models]
    D --> E[Evaluate & Compare]
```

- **EDA**: Correlation heatmap and feature distributions reveal relationships
- **PCA**: Reduces 14 features to 2 principal components for visualization
- **Training**: Logistic Regression and AdaBoost (100 estimators) on 80/20 split
- **Evaluation**: Accuracy, classification report, and confusion matrices

## Why These Techniques?

**PCA** — Reduces 14 correlated clinical features to 2D, enabling visual inspection of class separability while retaining maximum variance.

**AdaBoost** — Ensembles many weak decision stumps, iteratively focusing on misclassified samples to achieve better generalization than any single learner.

**Logistic Regression** — Serves as an interpretable linear baseline, letting us measure how much the ensemble approach improves over a simple decision boundary.

## Results

| Model | Accuracy |
|-------|----------|
| Logistic Regression | ~0.72 |
| AdaBoost (100 estimators) | ~0.77 |

## Key Findings

- PCA captures ~25% of total variance in just 2 components — class overlap is visible
- AdaBoost outperforms Logistic Regression by ~5% on this dataset
- Features `ca`, `cp`, and `exang` show strongest correlation with disease presence
- The ensemble approach handles non-linear decision boundaries better

## How to Run

```bash
cd heart-disease-classification && python heart_disease_pca_adaboost.py
```
