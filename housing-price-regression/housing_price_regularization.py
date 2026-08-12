# %% [markdown]
# # Housing Price Regression with Regularization
# **Author: Gunal Kumar**
# Comparing Lasso, Ridge, and ElasticNet on California Housing dataset

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

np.random.seed(42)

# %%
# --- Load Data ---
housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target

print("Dataset shape:", df.shape)
print("\n--- Descriptive Statistics ---")
print(df.describe().round(3))

# %%
# --- EDA: Correlation with Target ---
correlations = df.corr()['MedHouseVal'].drop('MedHouseVal').sort_values(ascending=False)
print("\n--- Correlation with MedHouseVal ---")
print(correlations.round(4))

plt.figure(figsize=(8, 5))
correlations.plot(kind='barh', color='steelblue')
plt.title('Feature Correlation with Median House Value')
plt.xlabel('Pearson Correlation')
plt.tight_layout()
plt.savefig('correlation_features.png', dpi=100, bbox_inches='tight')
plt.show()

# %%
# --- EDA: Scatter MedInc vs Target ---
plt.figure(figsize=(8, 5))
plt.scatter(df['MedInc'], df['MedHouseVal'], alpha=0.2, s=10, c='darkorange')
plt.xlabel('Median Income (MedInc)')
plt.ylabel('Median House Value')
plt.title('MedInc vs Median House Value')
plt.grid(alpha=0.3)
plt.savefig('scatter_medinc_vs_target.png', dpi=100, bbox_inches='tight')
plt.show()

# %%
# --- Preprocessing ---
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train size: {X_train_scaled.shape[0]}, Test size: {X_test_scaled.shape[0]}")

# %%
# --- Train Models ---
models = {
    'Lasso (α=0.1)': Lasso(alpha=0.1, random_state=42),
    'Ridge (α=1.0)': Ridge(alpha=1.0),
    'ElasticNet (α=0.1, l1=0.5)': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    results[name] = {'R²': r2, 'MAE': mae, 'RMSE': rmse}

# %%
# --- Evaluation Table ---
results_df = pd.DataFrame(results).T
print("\n" + "=" * 55)
print("MODEL COMPARISON")
print("=" * 55)
print(results_df.round(4).to_string())
print("=" * 55)

best_model_name = results_df['R²'].idxmax()
print(f"\nBest model: {best_model_name} (R² = {results_df.loc[best_model_name, 'R²']:.4f})")

# %%
# --- Coefficient Comparison Bar Chart ---
coef_df = pd.DataFrame({
    name: model.coef_ for name, model in models.items()
}, index=housing.feature_names)

fig, ax = plt.subplots(figsize=(12, 6))
coef_df.plot(kind='bar', ax=ax, width=0.75)
ax.set_title('Coefficient Comparison: Lasso vs Ridge vs ElasticNet')
ax.set_xlabel('Features')
ax.set_ylabel('Coefficient Value')
ax.legend(loc='upper right')
ax.axhline(y=0, color='black', linewidth=0.8, linestyle='--')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('coefficient_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

# %%
# --- Actual vs Predicted (Best Model) ---
y_pred_best = predictions[best_model_name]

plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred_best, alpha=0.3, s=15, c='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Median House Value')
plt.ylabel('Predicted Median House Value')
plt.title(f'Actual vs Predicted — {best_model_name}')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('actual_vs_predicted.png', dpi=100, bbox_inches='tight')
plt.show()

print("\nDone! Housing Price Regularization analysis complete.")
