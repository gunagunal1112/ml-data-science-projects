# ML & Data Science Projects

**Author:** Gunal Kumar

A collection of end-to-end machine learning and data science projects demonstrating classification, dimensionality reduction, ensemble methods, and model evaluation techniques.

---

## Projects

| # | Project | Techniques | Dataset |
|---|---------|-----------|---------|
| 1 | [Heart Disease Classification](heart-disease-classification/) | PCA, Logistic Regression, AdaBoost | Synthetic Heart Disease (14 features, 303 samples) |
| 2 | [Tumor Detection](tumor-detection/) | Random Forest, Feature Importance | sklearn Breast Cancer (569 samples) |
| 3 | Customer Churn Prediction | XGBoost, SMOTE, ROC-AUC | Telecom Churn |
| 4 | Housing Price Regression | Lasso, Ridge, ElasticNet | California Housing |
| 5 | NLP Sentiment Analysis | TF-IDF, Naive Bayes, SVM | IMDB Reviews |

> Projects 3–5 are planned and will be added in future iterations.

---

## How to Run

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Execute a Script

```bash
# Heart Disease Classification
cd heart-disease-classification
python heart_disease_pca_adaboost.py

# Tumor Detection
cd tumor-detection
python tumor_detection_random_forest.py
```

Each script is self-contained with `# %%` cell markers, making them compatible with:
- **Jupyter Notebook** (via `jupytext` or VS Code interactive mode)
- **Google Colab** (upload and run cells)
- **Command line** (`python script.py`)

---

## Repository Structure

```
ml-data-science-projects/
├── README.md
├── .gitignore
├── heart-disease-classification/
│   └── heart_disease_pca_adaboost.py
└── tumor-detection/
    └── tumor_detection_random_forest.py
```

---

## License

MIT License

Copyright (c) 2024 Gunal Kumar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
