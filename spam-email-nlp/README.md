# Spam Email Classification with NLP & Random Forest

**Author:** Gunal Kumar

## Problem Statement

Email spam filtering is a classic NLP problem where misclassification has real consequences — missed spam clutters inboxes while false positives hide important messages. This project builds a spam classifier using TF-IDF features and Random Forest, with GridSearchCV to find optimal hyperparameters.

## Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic inline (25 spam, 75 ham) |
| Samples | 100 messages |
| Features | TF-IDF (500) + message_length + punctuation_pct |
| Target | Binary (0 = Ham, 1 = Spam) |

## Methodology

```mermaid
graph LR
    A[Synthetic Emails] --> B[Text Preprocessing]
    B --> C[TF-IDF + Feature Eng.]
    C --> D[Random Forest + GridSearchCV]
    D --> E[Evaluate & Top Features]
```

- **Preprocessing**: Lowercase, punctuation removal, stopword filtering (no NLTK needed)
- **Feature Engineering**: TF-IDF (500 features) + message_length + punctuation percentage
- **Training**: Random Forest with 3-fold GridSearchCV over n_estimators and max_depth
- **Evaluation**: Accuracy, precision, recall, F1, confusion matrix

## Why These Techniques?

**TF-IDF** — Captures word importance by weighting terms that are frequent in a document but rare across the corpus, making spam-specific words like "free" and "prize" stand out.

**Random Forest** — Handles the sparse, high-dimensional TF-IDF feature space well and is robust to irrelevant features, which is common in text classification.

**GridSearchCV** — Systematically searches hyperparameter combinations (n_estimators, max_depth) with cross-validation to find the optimal model configuration without overfitting.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Random Forest (baseline) | ~0.96 | ~0.86 | ~1.00 | ~0.92 |
| Random Forest (tuned) | ~0.96 | ~0.86 | ~1.00 | ~0.92 |

## Key Findings

- Spam-indicative words: "free", "click", "prize", "win", "money"
- Punctuation percentage is a strong discriminating feature (spam uses more `!` and `$`)
- High recall (1.0) means all spam is caught; precision indicates some ham misclassified
- GridSearchCV confirms the baseline parameters are near-optimal for this dataset

## How to Run

```bash
cd spam-email-nlp && python spam_ham_email_nlp.py
```
