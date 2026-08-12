# %% [markdown]
# # Heart Disease Classification with PCA & AdaBoost
# **Author:** Gunal Kumar
#
# This notebook demonstrates:
# - Exploratory Data Analysis (EDA) on heart disease data
# - Dimensionality reduction with PCA
# - Classification using Logistic Regression and AdaBoost
# - Model comparison and evaluation

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# %% [markdown]
# ## 1. Data Generation
# Synthetic heart disease dataset mimicking the UCI Cleveland dataset
# 14 features, 303 samples, binary target (0 = no disease, 1 = disease)

# %% Generate synthetic heart disease data
np.random.seed(42)
n_samples = 303

data = {
    "age": np.random.randint(29, 77, n_samples),
    "sex": np.random.choice([0, 1], n_samples, p=[0.32, 0.68]),
    "cp": np.random.choice([0, 1, 2, 3], n_samples, p=[0.47, 0.17, 0.28, 0.08]),
    "trestbps": np.random.normal(131, 17, n_samples).astype(int),
    "chol": np.random.normal(246, 52, n_samples).astype(int),
    "fbs": np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
    "restecg": np.random.choice([0, 1, 2], n_samples, p=[0.49, 0.49, 0.02]),
    "thalach": np.random.normal(149, 23, n_samples).astype(int),
    "exang": np.random.choice([0, 1], n_samples, p=[0.67, 0.33]),
    "oldpeak": np.abs(np.random.normal(1.04, 1.16, n_samples)).round(1),
    "slope": np.random.choice([0, 1, 2], n_samples, p=[0.07, 0.46, 0.47]),
    "ca": np.random.choice([0, 1, 2, 3], n_samples, p=[0.59, 0.22, 0.13, 0.06]),
    "thal": np.random.choice([0, 1, 2, 3], n_samples, p=[0.02, 0.06, 0.54, 0.38]),
}

# Target: correlated with age, cp, thalach, ca for realism
logits = (
    0.03 * (data["age"] - 50)
    + 0.5 * (data["cp"] >= 2).astype(int)
    - 0.02 * (data["thalach"] - 150)
    + 0.7 * data["ca"]
    + 0.4 * data["exang"]
    + np.random.normal(0, 0.5, n_samples)
)
prob = 1 / (1 + np.exp(-logits))
data["target"] = (prob > 0.5).astype(int)

df = pd.DataFrame(data)
print("Dataset created successfully!")
print(f"Shape: {df.shape}")

# %% [markdown]
# ## 2. Exploratory Data Analysis

# %% Basic statistics
print("\n--- Dataset Info ---")
print(df.describe().round(2))

print("\n--- Target Distribution ---")
print(df["target"].value_counts())
print(f"\nDisease prevalence: {df['target'].mean():.1%}")

# %% Correlation heatmap
plt.figure(figsize=(12, 9))
corr_matrix = df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    square=True,
    linewidths=0.5,
)
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Feature histograms
fig, axes = plt.subplots(3, 5, figsize=(16, 10))
axes = axes.flatten()
for i, col in enumerate(df.columns):
    axes[i].hist(df[col], bins=20, edgecolor="black", alpha=0.7, color="steelblue")
    axes[i].set_title(col, fontsize=10)
    axes[i].set_ylabel("Count")
plt.suptitle("Feature Distributions", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=100, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. PCA — Dimensionality Reduction

# %% PCA with 2 components
X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total explained variance: {pca.explained_variance_ratio_.sum():.2%}")

# %% PCA scatter plot
plt.figure(figsize=(9, 7))
scatter = plt.scatter(
    X_pca[:, 0], X_pca[:, 1], c=y, cmap="RdYlBu", alpha=0.7, edgecolors="k", s=50
)
plt.colorbar(scatter, label="Target (0=Healthy, 1=Disease)")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
plt.title("PCA — Heart Disease Data (2 Components)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("pca_scatter.png", dpi=100, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Model Training — Logistic Regression & AdaBoost

# %% Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")

# %% Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_pred)

print("\n=== Logistic Regression ===")
print(f"Accuracy: {lr_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, lr_pred, target_names=["Healthy", "Disease"]))

# %% AdaBoost
ada_model = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42)
ada_model.fit(X_train, y_train)
ada_pred = ada_model.predict(X_test)
ada_accuracy = accuracy_score(y_test, ada_pred)

print("\n=== AdaBoost Classifier ===")
print(f"Accuracy: {ada_accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, ada_pred, target_names=["Healthy", "Disease"]))

# %% [markdown]
# ## 5. Model Comparison

# %% Confusion matrices side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, pred, name in zip(axes, [lr_pred, ada_pred], ["Logistic Regression", "AdaBoost"]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(f"{name}\nAccuracy: {accuracy_score(y_test, pred):.4f}", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticklabels(["Healthy", "Disease"])
    ax.set_yticklabels(["Healthy", "Disease"])

plt.suptitle("Confusion Matrix Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix_comparison.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Final comparison summary
print("\n" + "=" * 50)
print("        MODEL COMPARISON SUMMARY")
print("=" * 50)
print(f"  Logistic Regression : {lr_accuracy:.4f}")
print(f"  AdaBoost Classifier : {ada_accuracy:.4f}")
print("=" * 50)
winner = "AdaBoost" if ada_accuracy > lr_accuracy else "Logistic Regression"
print(f"  Best Model: {winner}")
print("=" * 50)
