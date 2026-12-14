import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from utils import clean_text

df = pd.read_csv("fake_job_postings.csv")
for c in ["title", "company_profile", "description", "requirements", "benefits"]:
    df[c] = df[c].fillna("")

df["clean_text"] = (df["title"] + " " + df["company_profile"] + " " + df["description"]
                    + " " + df["requirements"] + " " + df["benefits"]).apply(clean_text)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["fraudulent"], test_size=0.2, random_state=42, stratify=df["fraudulent"])

vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3)
Xtr = vec.fit_transform(X_train)
Xte = vec.transform(X_test)

grid = GridSearchCV(
    LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"),
    {"C": [0.1, 1, 10]}, scoring="f1", cv=5, n_jobs=-1)
grid.fit(Xtr, y_train)
model = grid.best_estimator_

pred = model.predict(Xte)
proba = model.predict_proba(Xte)[:, 1]
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, proba),
    "best_C": grid.best_params_["C"],
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
}
print(json.dumps(metrics, indent=2))

joblib.dump({"vectorizer": vec, "model": model}, "model.joblib", compress=3)
json.dump(metrics, open("metrics.json", "w"), indent=2)
print("Saved model.joblib and metrics.json")
