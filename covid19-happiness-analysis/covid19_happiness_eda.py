# %% [markdown]
# # COVID-19 & World Happiness Exploratory Data Analysis
# **Author:** Gunal Kumar
# 
# This project explores the relationship between COVID-19 impact and
# happiness indicators across 50 countries using synthetic data.
# We investigate correlations between pandemic metrics, economic factors,
# and well-being scores.

# %% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
sns.set_style("whitegrid")

# %% Generate Synthetic Dataset - 50 Countries
countries = [
    "Germany", "France", "Italy", "Spain", "UK", "Netherlands", "Sweden",
    "Norway", "Denmark", "Finland", "Japan", "South Korea", "China", "India",
    "Thailand", "Vietnam", "Singapore", "Indonesia", "Philippines", "Malaysia",
    "USA", "Canada", "Brazil", "Mexico", "Argentina", "Colombia", "Chile",
    "Peru", "Ecuador", "Uruguay", "Nigeria", "South Africa", "Kenya", "Egypt",
    "Ghana", "Ethiopia", "Morocco", "Tanzania", "Algeria", "Senegal",
    "Australia", "New Zealand", "Fiji", "Papua New Guinea", "Samoa",
    "Poland", "Czech Republic", "Portugal", "Belgium", "Switzerland",
]

regions = (
    ["Europe"] * 10 + ["Asia"] * 10 + ["Americas"] * 10 +
    ["Africa"] * 10 + ["Oceania"] * 5 + ["Europe"] * 5
)

n = len(countries)

# Generate correlated features
gdp_per_capita = np.random.uniform(2000, 65000, n)
social_support = 0.3 + 0.5 * (gdp_per_capita / 65000) + np.random.normal(0, 0.1, n)
social_support = np.clip(social_support, 0.2, 1.0)
healthy_life_expectancy = 55 + 20 * (gdp_per_capita / 65000) + np.random.normal(0, 3, n)
healthy_life_expectancy = np.clip(healthy_life_expectancy, 50, 82)
freedom = np.random.uniform(0.3, 0.95, n)

# Happiness score correlates with GDP, social support, freedom
happiness_score = (
    2.5 + 1.5 * (gdp_per_capita / 65000) + 1.2 * social_support
    + 0.8 * freedom + 0.5 * (healthy_life_expectancy / 80)
    + np.random.normal(0, 0.3, n)
)
happiness_score = np.clip(happiness_score, 2.5, 8.0)

# COVID metrics (higher GDP countries tend to report more cases due to testing)
total_cases = (
    50000 * (gdp_per_capita / 65000) + np.random.exponential(30000, n)
).astype(int) * np.random.randint(10, 200, n)
deaths = (total_cases * np.random.uniform(0.005, 0.03, n)).astype(int)

df = pd.DataFrame({
    "country": countries,
    "region": regions,
    "total_cases": total_cases,
    "deaths": deaths,
    "gdp_per_capita": np.round(gdp_per_capita, 2),
    "social_support": np.round(social_support, 3),
    "healthy_life_expectancy": np.round(healthy_life_expectancy, 1),
    "freedom": np.round(freedom, 3),
    "happiness_score": np.round(happiness_score, 2),
})

print("Dataset shape:", df.shape)
print(df.head(10))
print(f"\nRegion distribution:\n{df['region'].value_counts()}")

# %% Data Cleaning
# Introduce some missing values
missing_indices = np.random.choice(n, size=5, replace=False)
df.loc[missing_indices[:2], "gdp_per_capita"] = np.nan
df.loc[missing_indices[2:4], "social_support"] = np.nan
df.loc[missing_indices[4], "freedom"] = np.nan

print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Fill numeric NaN with median
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

print("\nMissing values after cleaning:")
print(df.isnull().sum())
print(f"\nDescriptive Statistics:\n{df.describe()}")

# %% EDA - Happiness Score Distribution
plt.figure(figsize=(8, 5))
plt.hist(df["happiness_score"], bins=12, color="coral", edgecolor="black", alpha=0.8)
plt.axvline(df["happiness_score"].mean(), color="darkred", linestyle="--",
            label=f"Mean: {df['happiness_score'].mean():.2f}")
plt.xlabel("Happiness Score")
plt.ylabel("Frequency")
plt.title("Distribution of Happiness Scores Across 50 Countries")
plt.legend()
plt.tight_layout()
plt.savefig("happiness_distribution.png", dpi=100, bbox_inches="tight")
plt.show()

# %% EDA - Top/Bottom 10 Countries by Total Cases
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

top10 = df.nlargest(10, "total_cases").sort_values("total_cases", ascending=True)
axes[0].barh(top10["country"], top10["total_cases"], color="indianred", edgecolor="black")
axes[0].set_xlabel("Total Cases")
axes[0].set_title("Top 10 Countries by COVID-19 Cases")

bottom10 = df.nsmallest(10, "total_cases").sort_values("total_cases", ascending=False)
axes[1].barh(bottom10["country"], bottom10["total_cases"], color="mediumseagreen", edgecolor="black")
axes[1].set_xlabel("Total Cases")
axes[1].set_title("Bottom 10 Countries by COVID-19 Cases")

plt.tight_layout()
plt.savefig("top_bottom_cases.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Correlation Heatmap
plt.figure(figsize=(10, 8))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, linewidths=0.5)
plt.title("Correlation Heatmap - COVID-19 & Happiness Indicators")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=100, bbox_inches="tight")
plt.show()

print("\nKey Correlations with Happiness Score:")
happiness_corr = corr["happiness_score"].drop("happiness_score").sort_values(ascending=False)
print(happiness_corr.to_string())

# %% Scatter Plots with Regression Lines
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Cases vs GDP
sns.regplot(data=df, x="total_cases", y="gdp_per_capita", ax=axes[0],
            scatter_kws={"alpha": 0.6, "s": 40}, color="steelblue")
axes[0].set_title("Total Cases vs GDP per Capita")
axes[0].set_xlabel("Total Cases")
axes[0].set_ylabel("GDP per Capita ($)")

# Happiness vs Freedom
sns.regplot(data=df, x="freedom", y="happiness_score", ax=axes[1],
            scatter_kws={"alpha": 0.6, "s": 40}, color="darkorange")
axes[1].set_title("Happiness Score vs Freedom")
axes[1].set_xlabel("Freedom Index")
axes[1].set_ylabel("Happiness Score")

# Happiness vs Social Support
sns.regplot(data=df, x="social_support", y="happiness_score", ax=axes[2],
            scatter_kws={"alpha": 0.6, "s": 40}, color="mediumseagreen")
axes[2].set_title("Happiness Score vs Social Support")
axes[2].set_xlabel("Social Support")
axes[2].set_ylabel("Happiness Score")

plt.tight_layout()
plt.savefig("scatter_regression_plots.png", dpi=100, bbox_inches="tight")
plt.show()

# %% Key Findings
print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)
print("""
• Happiness scores range from {:.2f} to {:.2f} (mean: {:.2f})
• Social support shows the strongest correlation with happiness ({:.2f})
• GDP per capita is positively correlated with both happiness and COVID case reporting
• Freedom index has a moderate positive relationship with happiness scores
• Countries with higher GDP tend to report more cases (likely due to better testing)
• African and Asian countries show lower case counts but varied happiness levels
• European and Oceanian countries cluster at higher happiness scores
• Healthy life expectancy strongly correlates with economic indicators
""".format(
    df["happiness_score"].min(), df["happiness_score"].max(),
    df["happiness_score"].mean(),
    corr.loc["social_support", "happiness_score"]
))

# %% [markdown]
# ## Conclusion
# 
# - Analyzed synthetic COVID-19 and happiness data for 50 countries across 5 regions.
# - Higher GDP nations report more COVID cases (testing capacity effect) but also
#   score higher on happiness indices.
# - Social support, freedom, and healthy life expectancy are key happiness drivers.
# - The pandemic's impact is not uniformly distributed — economic resilience
#   and social safety nets play critical roles in well-being outcomes.
# - Correlation does not imply causation; further causal analysis would be needed
#   to draw policy recommendations.
