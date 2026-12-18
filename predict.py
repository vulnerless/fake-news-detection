# usage: python3 predict.py "headline and article text here"

import sys

import joblib

if len(sys.argv) < 2:
    print('usage: python3 predict.py "article text"')
    sys.exit(1)

saved = joblib.load("model.joblib")
X = saved["tfidf"].transform([sys.argv[1]])
label = saved["clf"].predict(X)[0]
confidence = saved["clf"].predict_proba(X)[0].max()

print("prediction:", "REAL" if label == 1 else "FAKE")
print("confidence:", round(confidence * 100, 1), "%")
