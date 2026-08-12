# %% [markdown]
# # Customer Churn Prediction with XGBoost & SMOTE
# **Author: Gunal Kumar**
# Self-contained synthetic telecom dataset with class imbalance handling

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, roc_curve)
from sklearn.utils import resample

np.random.seed(42)

# %%
# --- Generate Synthetic Telecom Data ---
n_samples = 1000

tenure = np.random.randint(1, 73, size=n_samples)
monthly_charges = np.random.uniform(20, 120, size=n_samples)
total_charges = tenure * monthly_charges + np.random.normal(0, 50, size=n_samples)
total_charges = np.clip(total_charges, 0, None)

contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples,
                            p=[0.55, 0.25, 0.20])
internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], size=n_samples,
                                    p=[0.35, 0.45, 0.20])
payment_method = np.random.choice(['Electronic check', 'Mailed check',
                                   'Bank transfer', 'Credit card'], size=n_samples)

# Churn correlated with short tenure, high charges, month-to-month contract
churn_prob = (
    0.3 * (1 - tenure / 72) +
    0.25 * (monthly_charges / 120) +
    0.35 * (contract == 'Month-to-month').astype(float) +
    0.1 * (internet_service == 'Fiber optic').astype(float)
)
churn_prob = np.clip(churn_prob, 0.05, 0.95)
churn = (np.random.rand(n_samples) < churn_prob).astype(int)

df = pd.DataFrame({
    'tenure': tenure,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'contract': contract,
    'internet_service': internet_service,
    'payment_method': payment_method,
    'churn': churn
})

print(f"Dataset shape: {df.shape}")
print(f"\nChurn Rate: {df['churn'].mean():.2%}")
print(f"Class distribution:\n{df['churn'].value_counts()}")

# %%
# --- EDA: Histograms ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ['tenure', 'monthly_charges', 'total_charges']):
    df.groupby('churn')[col].hist(alpha=0.6, ax=ax, bins=20, legend=True)
    ax.set_title(f'{col} by Churn')
    ax.set_xlabel(col)
plt.tight_layout()
plt.savefig('eda_histograms.png', dpi=100, bbox_inches='tight')
plt.show()

# %%
# --- Label Encoding ---
le_contract = LabelEncoder()
le_internet = LabelEncoder()
le_payment = LabelEncoder()

df['contract_enc'] = le_contract.fit_transform(df['contract'])
df['internet_enc'] = le_internet.fit_transform(df['internet_service'])
df['payment_enc'] = le_payment.fit_transform(df['payment_method'])

features = ['tenure', 'monthly_charges', 'total_charges',
            'contract_enc', 'internet_enc', 'payment_enc']
X = df[features]
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)

# %%
# --- SMOTE / Manual Oversampling ---
try:
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print("Used SMOTE for oversampling")
except ImportError:
    # Manual oversampling with sklearn resample
    train_df = pd.concat([X_train, y_train], axis=1)
    majority = train_df[train_df['churn'] == 0]
    minority = train_df[train_df['churn'] == 1]
    minority_upsampled = resample(minority, replace=True,
                                  n_samples=len(majority), random_state=42)
    balanced = pd.concat([majority, minority_upsampled])
    X_train_bal = balanced[features]
    y_train_bal = balanced['churn']
    print("Used manual oversampling (resample)")

print(f"Balanced training set: {pd.Series(y_train_bal).value_counts().to_dict()}")

# %%
# --- Train & Evaluate: Without Oversampling ---
gbc_no_smote = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                          max_depth=4, random_state=42)
gbc_no_smote.fit(X_train, y_train)
y_pred_no = gbc_no_smote.predict(X_test)
y_prob_no = gbc_no_smote.predict_proba(X_test)[:, 1]

print("=" * 50)
print("WITHOUT Oversampling")
print(f"Accuracy: {accuracy_score(y_test, y_pred_no):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob_no):.4f}")
print(classification_report(y_test, y_pred_no, target_names=['No Churn', 'Churn']))

# %%
# --- Train & Evaluate: With Oversampling ---
gbc_smote = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                       max_depth=4, random_state=42)
gbc_smote.fit(X_train_bal, y_train_bal)
y_pred_bal = gbc_smote.predict(X_test)
y_prob_bal = gbc_smote.predict_proba(X_test)[:, 1]

print("=" * 50)
print("WITH Oversampling")
print(f"Accuracy: {accuracy_score(y_test, y_pred_bal):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, y_prob_bal):.4f}")
print(classification_report(y_test, y_pred_bal, target_names=['No Churn', 'Churn']))

# %%
# --- ROC Curve Comparison ---
fpr_no, tpr_no, _ = roc_curve(y_test, y_prob_no)
fpr_bal, tpr_bal, _ = roc_curve(y_test, y_prob_bal)

plt.figure(figsize=(8, 6))
plt.plot(fpr_no, tpr_no, label=f'No SMOTE (AUC={roc_auc_score(y_test, y_prob_no):.3f})')
plt.plot(fpr_bal, tpr_bal, label=f'With SMOTE (AUC={roc_auc_score(y_test, y_prob_bal):.3f})')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: Churn Prediction')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('roc_curve_comparison.png', dpi=100, bbox_inches='tight')
plt.show()

# %%
# --- Feature Importance ---
importances = gbc_smote.feature_importances_
feat_imp = pd.Series(importances, index=features).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
feat_imp.plot(kind='barh', color='teal')
plt.title('Feature Importance (GradientBoosting with Oversampling)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=100, bbox_inches='tight')
plt.show()

print("\nDone! Customer Churn Prediction complete.")
