# Housing Price Regression with Regularization

**Author:** Gunal Kumar

## Problem Statement

Predicting median house values helps buyers, sellers, and urban planners make informed decisions. This project compares Lasso, Ridge, and ElasticNet regularization techniques on the California Housing dataset to understand how each handles multicollinearity and performs implicit feature selection.

## Dataset

| Property | Value |
|----------|-------|
| Source | sklearn California Housing |
| Samples | 20,640 |
| Features | 8 (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude) |
| Target | MedHouseVal (continuous, in $100k units) |

## Methodology

```mermaid
graph LR
    A[Load Data] --> B[EDA & Correlation]
    B --> C[StandardScaler]
    C --> D[Lasso / Ridge / ElasticNet]
    D --> E[Compare Coefficients]
```

- **EDA**: Feature correlations with target, MedInc scatter plot
- **Preprocessing**: StandardScaler ensures coefficients are comparable
- **Training**: Three regularized models on 80/20 split
- **Evaluation**: R², MAE, RMSE, and coefficient comparison charts

## Why These Techniques?

**Lasso (L1)** — Performs automatic feature selection by zeroing out irrelevant feature coefficients, revealing which of the 8 features truly drive house prices.

**Ridge (L2)** — Keeps all features but shrinks coefficients proportionally, handling multicollinearity better when all features contribute some signal.

**ElasticNet** — Combines L1 and L2 penalties, offering a middle ground that can select features while still handling correlated predictors gracefully.

## Results

| Model | R² | MAE | RMSE |
|-------|-----|-----|------|
| Lasso (α=0.1) | ~0.58 | ~0.53 | ~0.74 |
| Ridge (α=1.0) | ~0.61 | ~0.52 | ~0.72 |
| ElasticNet (α=0.1, l1=0.5) | ~0.60 | ~0.52 | ~0.73 |

## Key Findings

- MedInc (median income) is by far the strongest predictor of house value
- Ridge slightly outperforms Lasso — all 8 features contribute signal to house prices
- Lasso zeros out weaker features, confirming Population has minimal direct impact
- Latitude/Longitude capture location effects (coastal areas command higher prices)

## How to Run

```bash
cd housing-price-regression && python housing_price_regularization.py
```
