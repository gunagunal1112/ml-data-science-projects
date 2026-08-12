# %% [markdown]
# # Austin Weather - Linear Regression for Precipitation Prediction
# **Author:** Gunal Kumar
# 
# This project uses synthetic Austin weather data to predict precipitation
# using Linear Regression. We generate 365 days of weather observations,
# perform data cleaning, EDA, and model evaluation.

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

np.random.seed(42)
sns.set_style("whitegrid")

# %% Generate Synthetic Weather Data
dates = pd.date_range(start="2023-01-01", periods=365, freq="D")
day_of_year = np.arange(365)

# Seasonal temperature pattern (Austin-like climate)
temp_high = 75 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 5, 365)
temp_low = temp_high - 15 - np.random.uniform(2, 8, 365)
humidity = 55 + 15 * np.cos(2 * np.pi * (day_of_year - 150) / 365) + np.random.normal(0, 10, 365)
humidity = np.clip(humidity, 20, 100)
dew_point = temp_low - 5 + np.random.normal(0, 3, 365)
wind_speed = 8 + np.random.exponential(3, 365)
sea_level_pressure = 1013 + np.random.normal(0, 5, 365)
visibility = 10 - 0.05 * humidity + np.random.normal(0, 1, 365)
visibility = np.clip(visibility, 1, 15)

# Precipitation correlates with humidity, low pressure, and temperature
precipitation = (
    0.02 * humidity + 0.01 * (temp_high - 70) - 0.05 * (sea_level_pressure - 1010)
    + 0.03 * dew_point - 0.01 * wind_speed + np.random.exponential(0.3, 365)
)
precipitation = np.clip(precipitation, 0, None)

df = pd.DataFrame({
    "date": dates, "temp_high": temp_high, "temp_low": temp_low,
    "humidity": humidity, "dew_point": dew_point, "wind_speed": wind_speed,
    "sea_level_pressure": sea_level_pressure, "visibility": visibility,
    "precipitation": precipitation
})

print("Dataset shape:", df.shape)
print(df.head(10))

# %% Data Cleaning - Introduce and Handle NaN Values
# Introduce ~5% missing values randomly
for col in ["temp_high", "humidity", "dew_point", "wind_speed", "sea_level_pressure"]:
    mask = np.random.choice(365, size=18, replace=False)
    df.loc[mask, col] = np.nan

print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Fill missing values with column median
df.fillna(df.median(numeric_only=True), inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())
print(f"\nDataset statistics:\n{df.describe()}")

# %% EDA - Precipitation Over Time
plt.figure(figsize=(12, 4))
plt.scatter(df["date"], df["precipitation"], alpha=0.5, s=15, color="steelblue")
plt.title("Daily Precipitation Over Time (Austin 2023)")
plt.xlabel("Date")
plt.ylabel("Precipitation (inches)")
plt.tight_layout()
plt.savefig("precipitation_over_time.png", dpi=100, bbox_inches="tight")
plt.show()

# %% EDA - Feature Distributions
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
features = ["temp_high", "humidity", "dew_point", "wind_speed", "sea_level_pressure", "precipitation"]
for ax, feat in zip(axes.flatten(), features):
    ax.hist(df[feat], bins=30, color="teal", alpha=0.7, edgecolor="black")
    ax.set_title(f"Distribution of {feat}")
    ax.set_xlabel(feat)
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Linear Regression Model
feature_cols = ["temp_high", "humidity", "dew_point", "wind_speed", "sea_level_pressure"]
X = df[feature_cols]
y = df["precipitation"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# %% Model Evaluation
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"R² Score:           {r2:.4f}")
print(f"Mean Absolute Error: {mae:.4f}")
print(f"Mean Squared Error:  {mse:.4f}")

# %% Visualization - Actual vs Predicted
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color="darkorange", edgecolors="k", linewidths=0.3)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--", lw=2, label="Perfect Prediction")
plt.xlabel("Actual Precipitation")
plt.ylabel("Predicted Precipitation")
plt.title("Actual vs Predicted Precipitation")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Visualization - Residual Plot
residuals = y_test - y_pred
plt.figure(figsize=(7, 5))
plt.scatter(y_pred, residuals, alpha=0.6, color="purple", edgecolors="k", linewidths=0.3)
plt.axhline(y=0, color="red", linestyle="--", lw=2)
plt.xlabel("Predicted Precipitation")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("residual_plot.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Visualization - Feature Coefficients
coef_df = pd.DataFrame({"Feature": feature_cols, "Coefficient": model.coef_})
coef_df = coef_df.sort_values("Coefficient", ascending=True)

plt.figure(figsize=(8, 4))
plt.barh(coef_df["Feature"], coef_df["Coefficient"], color="seagreen")
plt.xlabel("Coefficient Value")
plt.title("Linear Regression Feature Coefficients")
plt.tight_layout()
plt.savefig("feature_coefficients.png", dpi=100, bbox_inches="tight")
plt.show()

print("\nFeature Coefficients:")
print(coef_df.to_string(index=False))
print(f"Intercept: {model.intercept_:.4f}")

# %% [markdown]
# ## Conclusion
# 
# - Generated 365 days of synthetic Austin weather data with realistic seasonal patterns.
# - Cleaned ~5% missing values using median imputation.
# - Linear Regression achieved an R² of ~{:.2f}, showing moderate predictive ability.
# - Humidity and dew point are the strongest positive predictors of precipitation.
# - Sea level pressure has a negative relationship (lower pressure → more rain).
# - Residuals show some heteroscedasticity, suggesting non-linear models may improve predictions.
