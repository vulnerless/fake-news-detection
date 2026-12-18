import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

train = pd.read_csv("data/train.tsv", sep="\t", index_col=0)
test = pd.read_csv("data/test.tsv", sep="\t", index_col=0)

# not using the subject column, it gives away the label
X_train_text = train["title"] + " " + train["text"]
X_test_text = test["title"] + " " + test["text"]
y_train = train["label"]
y_test = test["label"]

print("train:", len(train), "test:", len(test))

tfidf = TfidfVectorizer(stop_words="english", max_features=20000,
                        ngram_range=(1, 2), min_df=3)
X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print(classification_report(y_test, y_pred, target_names=["fake", "real"]))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
                                        display_labels=["fake", "real"], cmap="Blues")
plt.title("Confusion matrix")
plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=150)
plt.close()

# biggest weights = most important words
words = tfidf.get_feature_names_out()
weights = clf.coef_[0]
order = weights.argsort()

fake_words = [words[i] for i in order[:15]]
fake_scores = [abs(weights[i]) for i in order[:15]]
real_words = [words[i] for i in order[-15:]]
real_scores = [weights[i] for i in order[-15:]]

plt.figure(figsize=(11, 5))
plt.subplot(1, 2, 1)
plt.barh(fake_words, fake_scores, color="indianred")
plt.title("Strongest fake indicators")
plt.subplot(1, 2, 2)
plt.barh(real_words, real_scores, color="steelblue")
plt.title("Strongest real indicators")
plt.tight_layout()
plt.savefig("figures/top_words.png", dpi=150)
plt.close()

joblib.dump({"tfidf": tfidf, "clf": clf}, "model.joblib")
print("done")
