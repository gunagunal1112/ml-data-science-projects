# Weather Prediction — Linear Regression

**Author:** Gunal Kumar

## Problem Statement

Predicting daily precipitation from weather attributes helps with water resource management and agricultural planning. This project uses Linear Regression on synthetic Austin weather data to model precipitation, with coefficient analysis revealing which atmospheric conditions drive rainfall.

## Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic (Austin-like climate, 365 days) |
| Samples | 365 |
| Features | 5 (temp_high, humidity, dew_point, wind_speed, sea_level_pressure) |
| Target | Precipitation (continuous, inches) |

## Methodology

```mermaid
graph LR
    A[Generate Data] --> B[Clean Missing Values]
    B --> C[EDA & Distributions]
    C --> D[Linear Regression]
    D --> E[Residual Analysis]
```

- **Data Cleaning**: ~5% missing values filled with median imputation
- **EDA**: Time series scatter, feature distributions
- **Training**: Linear Regression on 80/20 split
- **Evaluation**: R², MAE, MSE, residual plot, and feature coefficients

## Why These Techniques?

**Linear Regression** — Appropriate for a continuous target variable, provides interpretable coefficients that directly quantify how each weather attribute affects precipitation.

**Feature Coefficients** — Reveal the direction and magnitude of each predictor's influence, showing that humidity drives rain positively while high pressure suppresses it.

**Residual Analysis** — Checks model assumptions (homoscedasticity, normality) and reveals whether a linear model is sufficient or non-linear approaches are needed.

## Results

| Metric | Value |
|--------|-------|
| R² Score | ~0.75 |
| Mean Absolute Error | ~0.30 |
| Mean Squared Error | ~0.15 |

## Key Findings

- Humidity and dew point are the strongest positive predictors of precipitation
- Sea level pressure has a negative coefficient — lower pressure means more rain
- Residuals show some heteroscedasticity, suggesting non-linear models could improve fit
- Seasonal temperature patterns are captured indirectly through correlated features

## How to Run

```bash
cd weather-prediction && python austin_weather_linear_regression.py
```
