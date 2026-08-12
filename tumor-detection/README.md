# Tumor Detection with Random Forest

**Author:** Gunal Kumar

## Problem Statement

Classifying breast tumors as malignant or benign from cell nucleus measurements is critical for early cancer diagnosis. This project uses a Random Forest classifier on the Wisconsin Breast Cancer dataset, with feature importance analysis to reveal which measurements matter most for tumor classification.

## Dataset

| Property | Value |
|----------|-------|
| Source | sklearn Breast Cancer Wisconsin |
| Samples | 569 (212 malignant, 357 benign) |
| Features | 30 numeric (mean, SE, worst of 10 cell nucleus measurements) |
| Target | Binary (0 = Malignant, 1 = Benign) |

## Methodology

```mermaid
graph LR
    A[Load Dataset] --> B[EDA & Correlation]
    B --> C[StandardScaler]
    C --> D[Random Forest 200 Trees]
    D --> E[Feature Importance]
```

- **EDA**: Target distribution and top-10 correlated features heatmap
- **Preprocessing**: StandardScaler normalizes different measurement scales
- **Training**: Random Forest (200 estimators) on stratified 80/20 split
- **Analysis**: Feature importance ranking reveals key diagnostic measurements

## Why These Techniques?

**Random Forest** — Handles the 30 high-dimensional features well without overfitting, since each tree sees a random subset of features, creating a robust ensemble.

**Feature Importance (Gini)** — Reveals which cell nucleus measurements drive the classification, providing interpretable insights for medical context.

**StandardScaler** — Normalizes features measured on vastly different scales (e.g., area vs. smoothness) so no single feature dominates due to magnitude.

## Results

| Model | Accuracy | Precision (Malignant) | Recall (Malignant) |
|-------|----------|----------------------|-------------------|
| Random Forest (200 trees) | ~0.96 | ~0.95 | ~0.95 |

## Key Findings

- `worst concave points` and `worst perimeter` are the top discriminating features
- Random Forest achieves 96%+ accuracy on the held-out test set
- The top 5 features account for over 40% of total feature importance
- Benign tumors cluster distinctly from malignant in the top-correlated feature space

## How to Run

```bash
cd tumor-detection && python tumor_detection_random_forest.py
```
