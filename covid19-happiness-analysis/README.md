# COVID-19 & World Happiness Exploratory Data Analysis

**Author:** Gunal Kumar

## Problem Statement

Understanding how pandemic impact relates to national well-being indicators helps inform public health policy. This project explores relationships between COVID-19 metrics, economic factors, and happiness scores across 50 countries using EDA, correlation analysis, and regression visualizations.

## Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic (50 countries, 5 regions) |
| Samples | 50 |
| Features | 7 (total_cases, deaths, gdp_per_capita, social_support, healthy_life_expectancy, freedom, happiness_score) |
| Target | Exploratory (no prediction target) |

## Methodology

```mermaid
graph LR
    A[Generate Data] --> B[Data Cleaning]
    B --> C[EDA & Distributions]
    C --> D[Correlation Heatmap]
    D --> E[Regression Scatter Plots]
```

- **Data Cleaning**: Median imputation for 5 randomly introduced missing values
- **EDA**: Happiness distribution, top/bottom 10 countries by cases
- **Correlation**: Heatmap quantifies relationships between all numeric variables
- **Regression Plots**: Scatter + trendlines show direction and strength of relationships

## Why These Techniques?

**Exploratory Data Analysis** — Reveals distribution patterns, outliers, and regional clustering before any modeling, establishing a solid understanding of the data landscape.

**Correlation Analysis** — Quantifies linear relationships between variables, showing which factors (social support, freedom, GDP) drive happiness scores and how COVID metrics relate to economic indicators.

**Regression Plots** — Visualize direction and strength of bivariate relationships, making it easy to communicate findings about the happiness–freedom or cases–GDP connections.

## Results

| Relationship | Correlation |
|-------------|-------------|
| Social Support → Happiness | ~0.78 |
| GDP per Capita → Happiness | ~0.65 |
| Freedom → Happiness | ~0.45 |
| Total Cases → GDP | ~0.50 |

## Key Findings

- Social support shows the strongest correlation with happiness scores
- Wealthier nations report more COVID cases (testing capacity effect) but score higher on happiness
- Freedom and healthy life expectancy are moderate-to-strong happiness drivers
- African and Asian countries show lower case counts but varied happiness levels — economics alone don't explain well-being

## How to Run

```bash
cd covid19-happiness-analysis && python covid19_happiness_eda.py
```
