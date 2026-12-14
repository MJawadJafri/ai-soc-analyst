"""
Day 4: XGBoost baseline — same split, same TF-IDF as Day 1 Logistic Regression.
Reads data/processed/train.csv and the validation file.
Test set is NOT touched (Week 5).
Saves results/baseline_xgb.csv and prints metrics + false-negative examples.
"""

import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

# --- load data (validation file name may be validation.csv or val.csv) ---
train = pd.read_csv("data/processed/train.csv")
val_path = "data/processed/validation.csv"
if not os.path.exists(val_path):
    val_path = "data/processed/val.csv"
val = pd.read_csv(val_path)

# text column: 'text' (fallback: first object column), label: 1=phishing, 0=legitimate
text_col = "text" if "text" in train.columns else train.select_dtypes("object").columns[0]
label_col = "label" if "label" in train.columns else "target"

X_train_text = train[text_col].fillna("")
y_train = train[label_col]
X_val_text = val[text_col].fillna("")
y_val = val[label_col]

print(f"Train: {len(train)}  Validation: {len(val)}")

# --- same TF-IDF as Day 1: 1-2 grams, 20k features ---
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000)
X_train = vectorizer.fit_transform(X_train_text)
X_val = vectorizer.transform(X_val_text)

# --- XGBoost ---
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

pred = model.predict(X_val)
proba = model.predict_proba(X_val)[:, 1]

precision = precision_score(y_val, pred)
recall = recall_score(y_val, pred)
f1 = f1_score(y_val, pred)
auc = roc_auc_score(y_val, proba)
cm = confusion_matrix(y_val, pred)

print("\n=== XGBoost validation results ===")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print(f"ROC-AUC:   {auc:.4f}")
print(f"Confusion matrix [[TN, FP], [FN, TP]]:\n{cm}")
print("\nLogistic Regression (Day 1) for comparison: P 0.987, R 0.9923, F1 0.9896, AUC 0.999")

os.makedirs("results", exist_ok=True)
pd.DataFrame([{
    "model": "xgboost_tfidf",
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "roc_auc": auc,
    "tn": cm[0][0], "fp": cm[0][1], "fn": cm[1][0], "tp": cm[1][1],
}]).to_csv("results/baseline_xgb.csv", index=False)
print("\nSaved results/baseline_xgb.csv")

# --- false negatives: phishing emails the model missed ---
fn_mask = (y_val.values == 1) & (pred == 0)
print(f"\nFalse negatives (missed phishing): {fn_mask.sum()}")
for i, text in enumerate(X_val_text[fn_mask].head(5)):
    print(f"\n--- FN example {i + 1} (first 300 chars) ---")
    print(str(text)[:300])
