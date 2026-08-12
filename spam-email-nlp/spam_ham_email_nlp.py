# %% [markdown]
# # Spam vs Ham Email Classification using NLP & Random Forest
# **Author:** Gunal Kumar
# 
# This project builds a spam email classifier using TF-IDF features and
# Random Forest. All data is synthetic and inline — no external files or
# NLTK downloads required.

# %% Imports
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

np.random.seed(42)
sns.set_style("whitegrid")

# %% Synthetic Dataset - 100 Messages (25 Spam, 75 Ham)
spam_messages = [
    "Free money now! Click here to claim your cash prize instantly!",
    "You won $1000! Reply with your bank details to collect.",
    "Click here for your exclusive prize! Limited time offer!",
    "Congratulations! You have been selected for a free vacation.",
    "URGENT: Your account will be closed unless you verify now!",
    "Win a brand new iPhone! Just click the link below!",
    "Get rich quick! Earn $5000 per week working from home!",
    "Free gift cards! No purchase necessary, claim yours today!",
    "Hot singles in your area want to meet you tonight!",
    "Lose 30 pounds in 30 days! Buy our miracle pills now!",
    "You are our lucky winner! Send $50 to claim your $10000 prize.",
    "Make money fast! This secret method will change your life!",
    "FINAL WARNING: Your subscription expires today. Act now!",
    "Exclusive deal just for you! 90% off designer watches!",
    "Your loan has been approved! No credit check needed!",
    "Free casino bonus! Double your money with no risk!",
    "Cheap medications online! No prescription required!",
    "Investment opportunity! Guaranteed 500% returns!",
    "You have unclaimed inheritance money waiting for you!",
    "Act now! Limited spots available for this amazing offer!",
    "Congratulations winner! Forward this to claim your reward.",
    "Free trial! Cancel anytime but you won't want to!",
    "Secret to earning millions revealed! Click here now!",
    "Your computer is infected! Download our antivirus immediately!",
    "Amazing weight loss results! Doctors hate this one trick!",
]

ham_messages = [
    "Hey, are we meeting tomorrow at the usual time?",
    "Can you send the report by end of day please?",
    "Thanks for the update. I'll review it this afternoon.",
    "Let's grab lunch on Thursday if you're free.",
    "The project deadline has been moved to next Friday.",
    "I've attached the meeting notes from today's standup.",
    "Could you review my pull request when you get a chance?",
    "Happy birthday! Hope you have a great day!",
    "The server migration is scheduled for this weekend.",
    "Just wanted to follow up on our conversation yesterday.",
    "Can we reschedule the 3pm call to 4pm instead?",
    "I'll be working from home tomorrow, reach me on Slack.",
    "The new hire starts on Monday. Can you prepare the onboarding docs?",
    "Great presentation today! The client seemed impressed.",
    "Don't forget to submit your timesheet by Friday.",
    "I've updated the design mockups based on your feedback.",
    "The test results look good. We can proceed with deployment.",
    "Let me know if you need help with the data migration.",
    "Team dinner next week — are you in? Let me know by Wednesday.",
    "The budget for Q4 has been approved by management.",
    "Can you share the link to the shared drive folder?",
    "I'm running late for the meeting, start without me.",
    "The customer reported a bug in the checkout flow.",
    "We need to update the API documentation before release.",
    "Good morning! Quick sync at 10am to discuss sprint goals.",
    "Please review the contract and send your comments.",
    "The database backup completed successfully overnight.",
    "I'll handle the deployment tonight after hours.",
    "Any updates on the vendor selection process?",
    "Let's set up a recurring weekly sync for this project.",
    "The CI pipeline is failing on the main branch.",
    "Can you add me to the project Slack channel?",
    "Reminder: performance reviews are due next week.",
    "I've fixed the formatting issues in the report.",
    "The stakeholder meeting went well. Notes are in Confluence.",
    "Let me know when you're done with the code review.",
    "We should discuss the architecture before the sprint starts.",
    "Thanks for covering for me while I was out.",
    "The intern did a great job on the data analysis task.",
    "Can you check if the staging environment is up?",
    "I've ordered new monitors for the team. Arriving next week.",
    "Please update your local branch before running tests.",
    "The analytics dashboard is now live. Check it out!",
    "We got positive feedback from the beta testers.",
    "I'll be on PTO next Monday and Tuesday.",
    "The security audit findings have been shared with the team.",
    "Can we pair program on the refactoring task tomorrow?",
    "The new feature flag system is ready for testing.",
    "Agenda for tomorrow's meeting: roadmap review and retrospective.",
    "I've escalated the infra issue to the platform team.",
    "Quick reminder — stand-up is at 9:30am not 10am this week.",
    "The marketing team needs our API rate limits documented.",
    "All tests passing on the feature branch now.",
    "I'm blocked on the auth service — can someone help?",
    "Great teamwork on the release! Smooth deployment.",
    "The client wants a demo next Tuesday. Can you prepare slides?",
    "I've created tickets for the tech debt items we discussed.",
    "Let's discuss the monitoring strategy in our next sync.",
    "The data pipeline finished processing overnight. No errors.",
    "Can you help me debug this flaky test?",
    "Our cloud costs went down 15% after the optimization.",
    "The accessibility audit is scheduled for next month.",
    "Thanks for the feedback on my design document.",
    "I'm submitting the expense report today.",
    "The API latency issue has been resolved.",
    "Can we use the large conference room for the workshop?",
    "I've shared my screen recording of the bug reproduction.",
    "The quarterly planning session is confirmed for March 5th.",
    "Please update the README with the new setup instructions.",
    "Our NPS score improved by 12 points this quarter.",
    "I'm joining the architecture guild meeting this afternoon.",
    "The load test results show we can handle 10k concurrent users.",
    "Let's sync before the client call to align on messaging.",
    "I noticed a typo in the error message — quick fix incoming.",
    "The feature rollout to 50% of users starts tomorrow.",
]

# Build DataFrame
messages = spam_messages + ham_messages
labels = [1] * len(spam_messages) + [0] * len(ham_messages)
df = pd.DataFrame({"message": messages, "label": labels})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset shape: {df.shape}")
print(f"Label distribution:\n{df['label'].value_counts().rename({0: 'Ham', 1: 'Spam'})}")

# %% Text Preprocessing (No NLTK Required)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
    "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn", "weren",
    "won", "wouldn",
}


def preprocess_text(text):
    """Lowercase, remove punctuation, tokenize, remove stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


df["clean_message"] = df["message"].apply(preprocess_text)
print("\nSample preprocessed messages:")
print(df[["message", "clean_message"]].head(5).to_string())

# %% Feature Engineering
df["message_length"] = df["message"].apply(len)
df["punctuation_pct"] = df["message"].apply(
    lambda x: sum(1 for c in x if c in "!?.,$%") / max(len(x), 1) * 100
)

print("\nFeature statistics by label:")
print(df.groupby("label")[["message_length", "punctuation_pct"]].mean())

# %% TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=500)
tfidf_matrix = tfidf.fit_transform(df["clean_message"])

# Combine TF-IDF features with engineered features
X_tfidf = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out())
X_extra = df[["message_length", "punctuation_pct"]].reset_index(drop=True)
X = pd.concat([X_tfidf, X_extra], axis=1)
y = df["label"]

print(f"\nFeature matrix shape: {X.shape}")

# %% Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# %% Random Forest - Train and Evaluate
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Random Forest Evaluation ---")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

# %% Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Spam Classification")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=100, bbox_inches="tight")
plt.show()

# %% GridSearchCV - Hyperparameter Tuning
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=0,
)
grid_search.fit(X_train, y_train)

print("\n--- GridSearchCV Results ---")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best F1 Score (CV): {grid_search.best_score_:.4f}")

# Evaluate best model on test set
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
best_f1 = f1_score(y_test, y_pred_best)
print(f"Best Model F1 on Test Set: {best_f1:.4f}")

# %% Top Features
feature_importance = pd.Series(
    best_model.feature_importances_, index=X.columns
).sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 5))
feature_importance.plot(kind="bar", color="teal", edgecolor="black")
plt.title("Top 15 Feature Importances - Spam Classifier")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=100, bbox_inches="tight")
plt.show()

print("\nTop 15 Features:")
print(feature_importance.to_string())

# %% [markdown]
# ## Conclusion
# 
# - Built a spam classifier using 100 synthetic email messages (25 spam, 75 ham).
# - Text preprocessing included lowercasing, punctuation removal, and stopword filtering
#   without requiring any NLTK downloads.
# - TF-IDF (500 features) combined with message_length and punctuation_pct provided
#   a rich feature set for classification.
# - Random Forest achieved strong classification performance with high precision and recall.
# - GridSearchCV identified optimal hyperparameters for the Random Forest model.
# - Key discriminating features include words like "free", "click", "prize", "win",
#   and the punctuation percentage metric.
