# %% [markdown]
# # Tumor Detection with Random Forest
# **Author:** Gunal Kumar
#
# This notebook demonstrates:
# - Breast cancer classification using Random Forest
# - Feature importance analysis
# - Model evaluation with confusion matrix and classification report

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# %% [markdown]
# ## 1. Load Dataset

# %% Load breast cancer dataset
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df["target"] = cancer.target

print("Dataset: sklearn Breast Cancer Wisconsin")
print(f"Shape: {df.shape}")
print(f"Features: {len(cancer.feature_names)}")
print(f"\nTarget classes:")
print(f"  0 - Malignant: {(df['target'] == 0).sum()}")
print(f"  1 - Benign:    {(df['target'] == 1).sum()}")

# %% [markdown]
# ## 2. Exploratory Data Analysis

# %% Target distribution
plt.figure(figsize=(7, 5))
sns.countplot(x="target", data=df, palette=["#e74c3c", "#2ecc71"])
plt.xticks([0, 1], ["Malignant (0)", "Benign (1)"])
plt.title("Target Distribution", fontsize=13, fontweight="bold")
plt.xlabel("Diagnosis")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("target_distribution.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Correlation heatmap — top 10 correlated features with target
correlations = df.corr()["target"].drop("target").abs().sort_values(ascending=False)
top_10_features = correlations.head(10).index.tolist()

plt.figure(figsize=(10, 8))
top_corr = df[top_10_features + ["target"]].corr()
sns.heatmap(
    top_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5,
)
plt.title("Correlation Heatmap — Top 10 Features", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("top10_correlation_heatmap.png", dpi=100, bbox_inches="tight")
plt.show()

print("\nTop 10 features correlated with target:")
for i, (feat, corr) in enumerate(correlations.head(10).items(), 1):
    print(f"  {i:2d}. {feat:<28s} | r | = {corr:.4f}")

# %% [markdown]
# ## 3. Preprocessing

# %% Feature scaling and train/test split
X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")

# %% [markdown]
# ## 4. Random Forest Classifier

# %% Train model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)

# %% Predictions and evaluation
y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("=== Random Forest Results ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

# %% [markdown]
# ## 5. Feature Importance

# %% Top 15 important features
importances = pd.Series(rf_model.feature_importances_, index=cancer.feature_names)
top_15 = importances.sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 7))
sns.barplot(x=top_15.values, y=top_15.index, palette="viridis")
plt.xlabel("Feature Importance (Gini)")
plt.ylabel("Feature")
plt.title("Top 15 Feature Importances — Random Forest", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("feature_importance_top15.png", dpi=100, bbox_inches="tight")
plt.show()

print("\nTop 15 Features by Importance:")
for i, (feat, imp) in enumerate(top_15.items(), 1):
    print(f"  {i:2d}. {feat:<28s} {imp:.4f}")

# %% [markdown]
# ## 6. Confusion Matrix

# %% Confusion matrix visualization
plt.figure(figsize=(7, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Malignant", "Benign"],
    yticklabels=["Malignant", "Benign"],
    cbar=False,
)
plt.xlabel("Predicted", fontsize=11)
plt.ylabel("Actual", fontsize=11)
plt.title(
    f"Confusion Matrix — Random Forest\nAccuracy: {accuracy:.4f}",
    fontsize=13,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Conclusion
print("\n" + "=" * 50)
print("          CONCLUSION")
print("=" * 50)
print(f"  Model:    Random Forest (200 estimators)")
print(f"  Accuracy: {accuracy:.4f}")
print(f"  Dataset:  Breast Cancer Wisconsin (569 samples)")
print(f"  Features: 30 numeric features")
print("=" * 50)
print(f"  The Random Forest classifier achieves {accuracy:.1%}")
print(f"  accuracy on the test set, demonstrating strong")
print(f"  performance for tumor malignancy detection.")
print("=" * 50)
