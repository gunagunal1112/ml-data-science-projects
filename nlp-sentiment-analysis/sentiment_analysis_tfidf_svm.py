# %% [markdown]
# # NLP Sentiment Analysis with TF-IDF + SVM
# **Author: Gunal Kumar**
# Self-contained inline movie reviews, TF-IDF vectorization, multi-model comparison

# %%
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

np.random.seed(42)

# %%
# --- Inline Reviews Dataset (200 reviews: 100 positive, 100 negative) ---
positive_reviews = [
    "Great movie, loved every moment of it",
    "Amazing storyline with brilliant acting",
    "Wonderful film that exceeded my expectations",
    "Absolutely fantastic cinematography and direction",
    "One of the best movies I have seen this year",
    "Incredible performances by the entire cast",
    "A masterpiece of modern cinema",
    "Beautifully crafted story with emotional depth",
    "Highly entertaining from start to finish",
    "Outstanding screenplay and perfect pacing",
    "Loved the characters and their development",
    "A truly inspiring and uplifting movie",
    "Brilliant direction and superb acting throughout",
    "Heartwarming story that keeps you engaged",
    "Perfect blend of humor and drama",
    "Exceptional movie with great visual effects",
    "A delightful experience for movie lovers",
    "Stunning visuals and compelling narrative",
    "Thoroughly enjoyed this wonderful film",
    "An excellent movie that delivers on all fronts",
    "Captivating story with memorable characters",
    "A feel good movie with solid performances",
    "Really enjoyed the plot twists and turns",
    "Superb acting and beautiful soundtrack",
    "A must watch for anyone who loves cinema",
    "Gripping tale that keeps you on the edge",
    "Phenomenal movie with a powerful message",
    "Loved the humor and wit in this film",
    "Perfectly executed with brilliant dialogue",
    "An amazing journey from beginning to end",
    "Impressive storytelling and great direction",
    "Wonderful performances by all actors involved",
    "A refreshing take on a classic genre",
    "Truly enjoyable and well made film",
    "Fantastic movie that I would watch again",
    "Great chemistry between the lead actors",
    "A beautiful and moving cinematic experience",
    "Engaging plot with satisfying conclusion",
    "Superb film that deserves all the praise",
    "Loved the emotional depth of this story",
    "An unforgettable movie experience overall",
    "Brilliantly written and perfectly acted",
    "A joyful and entertaining movie throughout",
    "Excellent direction with stunning camera work",
    "Heartfelt story that resonates with viewers",
    "A triumph of filmmaking and storytelling",
    "Really well done and highly recommended",
    "Amazing cast delivers outstanding performances",
    "A compelling and thought provoking film",
    "Loved every scene and every character arc",
    "This movie is pure entertainment gold",
    "A wonderful surprise that exceeded hopes",
    "Fabulous acting and incredible set design",
    "Great pacing and never a dull moment",
    "An absolute joy to watch from start to end",
    "Powerful performances and a gripping story",
    "A cinematic gem that shines brightly",
    "Excellent script with sharp witty dialogue",
    "Truly remarkable film with lasting impact",
    "A stunning achievement in modern filmmaking",
    "Loved the direction and artistic vision",
    "Great movie that makes you think and feel",
    "Wonderful storytelling with perfect execution",
    "An inspiring movie with a strong message",
    "Beautifully acted and expertly directed",
    "A fantastic ride from the first scene",
    "Really impressive work by the whole team",
    "Superb entertainment with genuine emotion",
    "A film that stays with you long after",
    "Loved the creative approach to the story",
    "Outstanding movie that deserves recognition",
    "A perfect film for a great evening",
    "Incredible depth and nuance in every scene",
    "Highly recommend this beautiful movie",
    "An exceptional piece of cinema art",
    "Great performances and a solid script",
    "A moving and powerful film experience",
    "Truly one of the finest movies ever made",
    "Wonderful direction and perfect casting choices",
    "An engaging and thoroughly satisfying film",
    "Loved the originality and fresh perspective",
    "A delightful movie with heart and soul",
    "Excellent pacing and wonderful character arcs",
    "Brilliantly entertaining and deeply meaningful",
    "A great movie that I highly recommend",
    "Stunning performances and beautiful music score",
    "A captivating film from start to finish",
    "Really loved the story and the message",
    "Fantastic direction and powerful storytelling",
    "An amazing film that touches the heart",
    "Great screenplay with memorable moments throughout",
    "A truly special movie watching experience",
    "Excellent cast and brilliant cinematography",
    "A masterful blend of action and emotion",
    "Wonderful movie that brings pure joy",
    "An outstanding achievement in every aspect",
    "Loved this film and everything about it",
    "A perfect movie for all audiences everywhere",
    "Really great film with excellent production values",
    "A beautiful story told with great care",
]

negative_reviews = [
    "Terrible acting and a nonsensical plot",
    "Worst movie ever made in history",
    "Absolutely awful waste of time and money",
    "Boring and predictable from start to finish",
    "Dreadful movie with no redeeming qualities",
    "A complete disaster of a film",
    "Horrible dialogue and weak performances",
    "Painfully slow and utterly pointless",
    "One of the worst films I have ever seen",
    "Terrible direction and poor screenplay",
    "A waste of talented actors on bad script",
    "Extremely disappointing and poorly executed",
    "Awful movie that should not have been made",
    "Boring plot with flat uninteresting characters",
    "A dull and uninspired piece of cinema",
    "Poorly written and badly directed throughout",
    "Terrible pacing that ruins any potential",
    "An embarrassing attempt at filmmaking",
    "Completely unwatchable and frustrating experience",
    "Awful special effects and lazy storytelling",
    "A truly dreadful movie in every way",
    "Weak acting and terrible script writing",
    "One of the most boring films ever",
    "Horrible movie with zero entertainment value",
    "A painful experience from beginning to end",
    "Terribly made with no attention to detail",
    "Awful plot holes and inconsistent characters",
    "A disappointing and forgettable movie",
    "Poorly acted and amateurishly directed",
    "The worst film of the entire year",
    "Dreadful pacing and nonsensical storyline",
    "A complete waste of everyone involved time",
    "Terrible movie that bored me to tears",
    "Horribly written with cringe worthy dialogue",
    "An absolute failure on every single level",
    "Bad acting bad writing bad everything",
    "A film that insults the audience intelligence",
    "Poorly constructed and deeply unsatisfying",
    "Awful movie that I would never recommend",
    "Terribly unoriginal and extremely predictable",
    "A disaster from the very first scene",
    "Dreadful performances from the entire cast",
    "Boring and lifeless with no imagination",
    "One of the worst experiences in a theater",
    "A horrible mess of a movie overall",
    "Terrible film with absolutely nothing to offer",
    "Painfully bad and completely unwatchable garbage",
    "An awful waste of two hours of life",
    "Poorly executed with zero artistic merit",
    "Dreadful movie that disappointed on all levels",
    "This movie is absolutely terrible garbage",
    "A horrible and pointless film experience",
    "Bad direction with even worse acting",
    "Extremely boring with no real plot to speak",
    "An awful movie that fails in every way",
    "Terrible waste of a promising concept idea",
    "Dreadful from start to end without pause",
    "A poorly made disaster of a film",
    "Horrible movie with weak lazy writing",
    "One of the worst things I have watched",
    "Awful pacing that destroys any interest",
    "A truly bad film with nothing good",
    "Terrible performances and laughable script",
    "Boring predictable and completely forgettable",
    "Dreadful movie making at its absolute worst",
    "A horrible experience that I regret deeply",
    "Poorly thought out and badly executed film",
    "Awful movie that wastes everyones time",
    "Terribly dull with no spark or creativity",
    "A complete failure of storytelling and acting",
    "Bad script bad direction bad movie overall",
    "Horrible film that drags on endlessly",
    "An embarrassingly bad attempt at cinema",
    "Dreadful and unwatchable from first minute",
    "Terrible movie that I wanted to leave",
    "A painful waste of potential and talent",
    "Poorly written mess with no coherence",
    "Awful film that is impossible to enjoy",
    "The worst piece of cinema this decade",
    "Horrible acting and an incoherent storyline",
    "A thoroughly unenjoyable movie experience",
    "Terrible direction ruins whatever potential existed",
    "Dreadful movie I would give zero stars",
    "A bad film with no heart or soul",
    "Awful and tedious from beginning to end",
    "Poorly made film that insults the viewer",
    "Terrible movie with zero effort put in",
    "Horribly boring and unimaginative throughout",
    "A complete letdown and total disappointment",
    "Dreadful film making with no skill shown",
    "Bad movie that has nothing going for it",
    "An awful poorly written confusing disaster",
    "Terrible waste of money on this garbage",
    "Horrible and painful to sit through entirely",
    "A dull lifeless and uninspired movie",
    "Poorly acted and terribly written overall",
    "Awful direction and laughable special effects",
    "The worst movie I have seen in years",
    "Dreadful film that fails on all accounts",
    "A terrible and deeply unsatisfying experience",
]

# Build dataset
reviews = positive_reviews + negative_reviews
labels = [1] * 100 + [0] * 100  # 1=positive, 0=negative

df = pd.DataFrame({'review': reviews, 'sentiment': labels})
print(f"Dataset: {len(df)} reviews ({df['sentiment'].sum()} positive, "
      f"{(df['sentiment'] == 0).sum()} negative)")

# %%
# --- Text Preprocessing ---
STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
    'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
    'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
    'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
    'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
    'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'
}


def preprocess_text(text):
    """Lowercase, remove punctuation, remove stopwords."""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [word for word in text.split() if word not in STOPWORDS]
    return ' '.join(tokens)


df['clean_review'] = df['review'].apply(preprocess_text)
print("\nSample preprocessed reviews:")
print(df[['review', 'clean_review']].head(3).to_string(index=False))

# %%
# --- TF-IDF Vectorization ---
tfidf = TfidfVectorizer(max_features=1000)
X = tfidf.fit_transform(df['clean_review'])
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                    random_state=42, stratify=y)
print(f"\nTF-IDF matrix shape: {X.shape}")
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# %%
# --- Train Models ---
models = {
    'ComplementNB': ComplementNB(alpha=1.0),
    'LinearSVC': LinearSVC(max_iter=2000, random_state=42),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{'=' * 50}")
    print(f"Model: {name}")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=['Negative', 'Positive']))

# %%
# --- Summary Comparison Table ---
print("\n" + "=" * 50)
print("SUMMARY COMPARISON")
print("=" * 50)
summary_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': list(results.values())
}).sort_values('Accuracy', ascending=False).reset_index(drop=True)
print(summary_df.to_string(index=False))
print("=" * 50)

best_model_name = summary_df.iloc[0]['Model']
print(f"\nBest model: {best_model_name} ({summary_df.iloc[0]['Accuracy']:.4f})")

# %%
# --- Top 10 Words per Class (from model coefficients) ---
feature_names = np.array(tfidf.get_feature_names_out())

# Use LogisticRegression coefficients for interpretability
lr_model = models['LogisticRegression']
coefs = lr_model.coef_[0]

# Top positive words (highest coefficients -> predict positive)
top_positive_idx = np.argsort(coefs)[-10:][::-1]
top_positive_words = feature_names[top_positive_idx]
top_positive_scores = coefs[top_positive_idx]

# Top negative words (lowest coefficients -> predict negative)
top_negative_idx = np.argsort(coefs)[:10]
top_negative_words = feature_names[top_negative_idx]
top_negative_scores = coefs[top_negative_idx]

print("\n--- Top 10 Words for POSITIVE Sentiment ---")
for word, score in zip(top_positive_words, top_positive_scores):
    print(f"  {word:20s} coef={score:.4f}")

print("\n--- Top 10 Words for NEGATIVE Sentiment ---")
for word, score in zip(top_negative_words, top_negative_scores):
    print(f"  {word:20s} coef={score:.4f}")

# %%
# --- Visualization: Top Words ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].barh(top_positive_words[::-1], top_positive_scores[::-1], color='seagreen')
axes[0].set_title('Top 10 Positive Sentiment Words')
axes[0].set_xlabel('Coefficient')

axes[1].barh(top_negative_words[::-1], np.abs(top_negative_scores[::-1]), color='crimson')
axes[1].set_title('Top 10 Negative Sentiment Words')
axes[1].set_xlabel('|Coefficient|')

plt.tight_layout()
plt.savefig('top_words_sentiment.png', dpi=100, bbox_inches='tight')
plt.show()

print("\nDone! Sentiment Analysis complete.")
