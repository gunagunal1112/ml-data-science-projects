# ML & Data Science Projects

**Author:** Gunal Kumar

---

## Portfolio Overview

A collection of 8 end-to-end machine learning and data science projects covering classification, regression, NLP, dimensionality reduction, ensemble methods, regularization, and exploratory data analysis. Each project is self-contained with synthetic or built-in datasets — no external downloads required.

---

## Projects

| # | Project | Techniques | Dataset |
|---|---------|-----------|---------|
| 1 | [Heart Disease Classification](heart-disease-classification/) | PCA, Logistic Regression, AdaBoost | Synthetic UCI-style (14 features, 303 samples) |
| 2 | [Tumor Detection](tumor-detection/) | Random Forest, Feature Importance, StandardScaler | sklearn Breast Cancer (30 features, 569 samples) |
| 3 | [Weather Prediction](weather-prediction/) | Linear Regression, Residual Analysis | Synthetic Austin Weather (7 features, 365 samples) |
| 4 | [Spam Email NLP](spam-email-nlp/) | TF-IDF, Random Forest, GridSearchCV | Synthetic Emails (100 messages) |
| 5 | [COVID-19 & Happiness Analysis](covid19-happiness-analysis/) | EDA, Correlation Analysis, Regression Plots | Synthetic Global Data (50 countries) |
| 6 | [Customer Churn Prediction](customer-churn-prediction/) | Gradient Boosting, SMOTE, ROC-AUC | Synthetic Telecom (1000 customers) |
| 7 | [Housing Price Regression](housing-price-regression/) | Lasso, Ridge, ElasticNet | California Housing (8 features, 20640 samples) |
| 8 | [NLP Sentiment Analysis](nlp-sentiment-analysis/) | TF-IDF, SVM, Naive Bayes, Logistic Regression | Synthetic Movie Reviews (200 reviews) |

---

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
cd <project-folder>
python <script>.py
```

Each script uses `# %%` cell markers — compatible with Jupyter, VS Code Interactive, Google Colab, or direct CLI execution.

---

## Repository Structure

```
ml-data-science-projects/
├── README.md
├── heart-disease-classification/
├── tumor-detection/
├── weather-prediction/
├── spam-email-nlp/
├── covid19-happiness-analysis/
├── customer-churn-prediction/
├── housing-price-regression/
└── nlp-sentiment-analysis/
```

---

## License

MIT License — Copyright (c) 2024 Gunal Kumar
