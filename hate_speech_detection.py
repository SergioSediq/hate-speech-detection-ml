import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils import resample
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,
    roc_auc_score
)
try:
    from wordcloud import WordCloud  # type: ignore
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False

import joblib
import time
from pathlib import Path

# basic setup
RANDOM_STATE = 42
REGEX_PATTERN = r"http\S+|www\.\S+|@[A-Za-z0-9]+|[^0-9A-Za-z \t]|\w+:\/\/\S+"
LABEL_NO_HATE = "No Hate Speech"
LABEL_HATE = "Hate Speech"

# create directory structure
Path("results/figures").mkdir(parents=True, exist_ok=True)
Path("results/models").mkdir(parents=True, exist_ok=True)
Path("results/metrics").mkdir(parents=True, exist_ok=True)
Path("results/predictions").mkdir(parents=True, exist_ok=True)

# load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# text cleaning function
def clean_text(df, text_field):
    df = df.copy()
    df[text_field] = df[text_field].str.lower()
    df[text_field] = df[text_field].apply(lambda x: re.sub(REGEX_PATTERN, "", x))
    df[text_field] = df[text_field].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
    return df

train_clean = clean_text(train, "tweet")
test_clean = clean_text(test, "tweet")

# balance classes
train_majority = train_clean[train_clean.label == 0]
train_minority = train_clean[train_clean.label == 1]

train_minority_upsampled = resample(
    train_minority,
    replace=True,
    n_samples=len(train_majority),
    random_state=RANDOM_STATE
)

train_upsampled = pd.concat([train_minority_upsampled, train_majority])

# visualize class distribution
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
train_clean["label"].value_counts().plot(kind="bar", ax=ax[0])
ax[0].set_title("Original Distribution")
train_upsampled["label"].value_counts().plot(kind="bar", ax=ax[1])
ax[1].set_title("Balanced Distribution")
plt.tight_layout()
plt.savefig("results/figures/01_class_distribution.png", dpi=300)
plt.close()

# visualize tweet length
tmp = train_upsampled.copy()
tmp["tweet_length"] = tmp["tweet"].str.len()

plt.figure(figsize=(10, 5))
tmp[tmp["label"] == 0]["tweet_length"].hist(bins=50, alpha=0.6, label=LABEL_NO_HATE)
tmp[tmp["label"] == 1]["tweet_length"].hist(bins=50, alpha=0.6, label=LABEL_HATE)
plt.legend()
plt.xlabel("Tweet Length")
plt.ylabel("Frequency")
plt.title("Tweet Length Distribution")
plt.savefig("results/figures/02_tweet_length_distribution.png", dpi=300)
plt.close()

# generate word clouds if installed
if WORDCLOUD_AVAILABLE:
    hate_text = " ".join(train_upsampled[train_upsampled["label"] == 1]["tweet"])
    normal_text = " ".join(train_upsampled[train_upsampled["label"] == 0]["tweet"])

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    ax[0].imshow(WordCloud(width=800, height=400, background_color='white').generate(hate_text))
    ax[0].set_title(LABEL_HATE)
    ax[0].axis("off")
    ax[1].imshow(WordCloud(width=800, height=400, background_color='white').generate(normal_text))
    ax[1].set_title(LABEL_NO_HATE)
    ax[1].axis("off")
    plt.savefig("results/figures/03_wordclouds.png", dpi=300)
    plt.close()

# helper: extract top n-grams
def get_top_ngrams(corpus, n=2, top=15):
    vec = CountVectorizer(ngram_range=(n, n), max_features=2000).fit(corpus)
    bag = vec.transform(corpus)
    sum_words = bag.sum(axis=0)
    words_freq = [(w, sum_words[0, idx]) for w, idx in vec.vocabulary_.items()]
    return sorted(words_freq, key=lambda x: x[1], reverse=True)[:top]

# plot bigrams
bigrams_hate = get_top_ngrams(train_upsampled[train_upsampled.label == 1]["tweet"])
bigrams_norm = get_top_ngrams(train_upsampled[train_upsampled.label == 0]["tweet"])

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
h_words, h_counts = zip(*bigrams_hate)
n_words, n_counts = zip(*bigrams_norm)
ax[0].barh(h_words, h_counts)
ax[0].invert_yaxis()
ax[0].set_title(f"{LABEL_HATE} Bigrams")
ax[1].barh(n_words, n_counts)
ax[1].invert_yaxis()
ax[1].set_title(f"{LABEL_NO_HATE} Bigrams")
plt.tight_layout()
plt.savefig("results/figures/04_bigram_analysis.png", dpi=300)
plt.close()

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    train_upsampled["tweet"],
    train_upsampled["label"],
    test_size=0.25,
    random_state=RANDOM_STATE
)

# model candidates with explicit random_state
models = {
    "SGDClassifier": SGDClassifier(random_state=RANDOM_STATE, loss='hinge', max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVC": LinearSVC(random_state=RANDOM_STATE, max_iter=1000, dual=True),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=1,
        max_features="sqrt"
    )
}

# evaluate each model
results = []
for name, clf in models.items():
    pipe = Pipeline([
        ("vect", CountVectorizer(max_features=5000)),
        ("tfidf", TfidfTransformer()),
        ("clf", clf)
    ], memory=None)
    
    start = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - start
    preds = pipe.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1_Score": f1_score(y_test, preds),
        "Training_Time": train_time
    })

results_df = pd.DataFrame(results).sort_values("F1_Score", ascending=False)
results_df.to_csv("results/metrics/model_comparison.csv", index=False)
print("\nModel Comparison:")
print(results_df)

# final model (best performer: SGDClassifier)
pipeline_sgd = Pipeline([
    ("vect", CountVectorizer(max_features=5000)),
    ("tfidf", TfidfTransformer()),
    ("clf", SGDClassifier(random_state=RANDOM_STATE, loss='hinge', max_iter=1000))
], memory=None)

best_model = pipeline_sgd.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

# check if decision_function exists, otherwise use predict_proba
if hasattr(best_model, 'decision_function'):
    y_scores = best_model.decision_function(X_test)
else:
    y_scores = best_model.predict_proba(X_test)[:, 1]

# compute key metrics
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay(cm, display_labels=["No Hate", "Hate"]).plot(cmap="Blues", ax=ax)
plt.title("Confusion Matrix")
plt.savefig("results/figures/06_confusion_matrix.png", dpi=300)
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_scores)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle="--", color='gray', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig("results/figures/07_roc_curve.png", dpi=300)
plt.close()

# identify important features
feature_names = best_model.named_steps["vect"].get_feature_names_out()
coefficients = best_model.named_steps["clf"].coef_[0]

top_hate_idx = coefficients.argsort()[-20:][::-1]
top_norm_idx = coefficients.argsort()[:20]

top_hate_words = [(feature_names[i], coefficients[i]) for i in top_hate_idx]
top_norm_words = [(feature_names[i], coefficients[i]) for i in top_norm_idx]

fig, ax = plt.subplots(1, 2, figsize=(14, 7))
h_words, h_scores = zip(*top_hate_words)
n_words, n_scores = zip(*top_norm_words)
ax[0].barh(h_words, h_scores)
ax[0].invert_yaxis()
ax[0].set_title(f"Top {LABEL_HATE} Predictors")
ax[1].barh(n_words, n_scores)
ax[1].invert_yaxis()
ax[1].set_title(f"Top {LABEL_NO_HATE} Predictors")
plt.tight_layout()
plt.savefig("results/figures/09_top_predictive_words.png", dpi=300)
plt.close()

# review misclassifications
mis_idx = np.nonzero(y_test.values != y_pred)[0]
false_pos, false_neg = [], []

for idx in mis_idx:
    actual = y_test.iloc[idx]
    pred = y_pred[idx]
    text = X_test.values[idx]
    if actual == 0 and pred == 1:
        false_pos.append(text)
    elif actual == 1 and pred == 0:
        false_neg.append(text)

with open("results/metrics/misclassifications.txt", "w", encoding="utf-8") as f:
    f.write(f"False Positives: {len(false_pos)}\n")
    f.write(f"False Negatives: {len(false_neg)}\n\n")
    f.write("Sample False Positives:\n")
    for text in false_pos[:10]:
        f.write(f"  - {text}\n")
    f.write("\nSample False Negatives:\n")
    for text in false_neg[:10]:
        f.write(f"  - {text}\n")

# learning curves for final model
train_sizes, train_scores, val_scores = learning_curve(
    best_model,
    X_train,
    y_train,
    cv=5,
    n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring="f1",
    random_state=RANDOM_STATE
)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_scores.mean(axis=1), label='Training Score')
plt.plot(train_sizes, val_scores.mean(axis=1), label='Validation Score')
plt.xlabel('Training Set Size')
plt.ylabel('F1 Score')
plt.title('Learning Curves')
plt.legend()
plt.savefig("results/figures/10_learning_curves.png", dpi=300)
plt.close()

# cross-validation score
cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
print(f"\nCross-validation F1 scores: {cv_scores}")
print(f"Mean CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# save model
joblib.dump(best_model, "results/models/hate_speech_model.pkl")

# generate predictions for test set file
final_model = best_model.fit(train_upsampled["tweet"], train_upsampled["label"])
test_predictions = final_model.predict(test_clean["tweet"])

submission = pd.DataFrame({
    "id": test_clean["id"],
    "tweet": test_clean["tweet"],
    "prediction": test_predictions
})
submission.to_csv("results/predictions/test_predictions.csv", index=False)

print("\nTraining complete! All results saved to 'results/' directory.")
print("  - Figures: results/figures/")
print("  - Models: results/models/")
print("  - Metrics: results/metrics/")
print("  - Predictions: results/predictions/")

# simple helper to classify new text
def predict_new_tweet(text):
    clf = joblib.load("results/models/hate_speech_model.pkl")
    pred = clf.predict([text])[0]
    
    # handle both decision_function and predict_proba
    if hasattr(clf, 'decision_function'):
        score = clf.decision_function([text])[0]
        confidence = 1 / (1 + np.exp(-score))  # sigmoid transformation
    else:
        proba = clf.predict_proba([text])[0]
        confidence = max(proba)
    
    return (LABEL_HATE if pred == 1 else LABEL_NO_HATE), confidence * 100