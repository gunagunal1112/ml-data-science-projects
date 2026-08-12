# NLP Sentiment Analysis with TF-IDF & SVM

**Author:** Gunal Kumar

## Problem Statement

Sentiment analysis of movie reviews helps streaming platforms understand audience reception and recommend content. This project compares three classifiers (SVM, Logistic Regression, Complement Naive Bayes) on TF-IDF features to determine which approach works best for binary sentiment classification.

## Dataset

| Property | Value |
|----------|-------|
| Source | Synthetic inline (100 positive, 100 negative movie reviews) |
| Samples | 200 |
| Features | TF-IDF (1000 max features) |
| Target | Binary (0 = Negative, 1 = Positive) |

## Methodology

```mermaid
graph LR
    A[Inline Reviews] --> B[Text Preprocessing]
    B --> C[TF-IDF Vectorization]
    C --> D[Train SVM / LR / NB]
    D --> E[Compare & Top Words]
```

- **Preprocessing**: Lowercase, punctuation removal, stopword filtering (no NLTK needed)
- **TF-IDF**: Vectorization with 1000 max features
- **Training**: LinearSVC, Logistic Regression, and Complement Naive Bayes on 75/25 split
- **Analysis**: Model comparison + top 10 words per sentiment class from coefficients

## Why These Techniques?

**TF-IDF** — Better than raw count vectors because it normalizes by document frequency, ensuring common words like "movie" don't dominate while sentiment-specific words like "brilliant" or "terrible" get proper weight.

**LinearSVC (SVM)** — Excels in high-dimensional sparse feature spaces like TF-IDF matrices, finding the maximum-margin hyperplane that separates positive from negative sentiment.

**Model Comparison** — Training multiple classifiers reveals which approach best suits this problem; interpretable models (LR coefficients) also expose which words drive sentiment predictions.

## Results

| Model | Accuracy |
|-------|----------|
| LinearSVC | ~0.94 |
| Logistic Regression | ~0.92 |
| Complement Naive Bayes | ~0.90 |

## Key Findings

- LinearSVC achieves the best accuracy on this sentiment classification task
- Top positive words: "loved", "brilliant", "wonderful", "fantastic", "excellent"
- Top negative words: "terrible", "awful", "dreadful", "horrible", "boring"
- All three models perform well (90%+), showing TF-IDF features are highly discriminative for sentiment

## How to Run

```bash
cd nlp-sentiment-analysis && python sentiment_analysis_tfidf_svm.py
```
