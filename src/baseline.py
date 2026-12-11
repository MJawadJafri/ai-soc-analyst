"""
AI SOC Analyst — Week 1 baseline: TF-IDF + Logistic Regression phishing classifier.

What it does (matches ai-soc-analyst-plan.md + ai-soc-analyst-starter-kit.md):
  1. Loads data/raw/phishing-email/phishing_email.csv
     (Kaggle naserabdullahalam/phishing-email-dataset).
     Verified columns for that file: `text_combined` (email text) and
     `label` (1 = phishing, 0 = legitimate), ~82,486 rows. The loader also
     accepts the common variants ('Email Text'/'Email Type', 'text'/'label')
     and the Hugging Face Enron-spam fallback (SetFit/enron_spam).
  2. Cleans: drops empty text / missing labels, de-duplicates on text.
  3. Fixed split, stratified, seed 42: train 80% / validation 10% / test 10%.
     The test set is SAVED to data/processed/test.csv but NEVER evaluated
     here — it stays untouched until Week 5 evaluation.
  4. Trains TF-IDF (word n-grams 1-2, max 20,000 features) + Logistic
     Regression on subject+body text, evaluates ONLY on validation:
     precision, recall, F1, ROC-AUC + confusion matrix.
  5. Saves data/processed/{train,val,test}.csv and
     results/baseline_v1.csv (the table Week 2 must beat).

Run from the repo root (ai-soc-analyst/):
    pip install -r requirements.txt
    python src/baseline.py
    # optional: python src/baseline.py --input data/raw/other.csv

Expected runtime: a few minutes on ~82k emails on a laptop.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

SEED = 42
REPO = Path(__file__).resolve().parents[1]

TEXT_COLS = ["text_combined", "Email Text", "text", "Email_Text", "body"]
LABEL_COLS = ["label", "Email Type", "Email_Type"]

# String labels -> 1 = phishing/spam, 0 = legitimate/safe.
PHISHING_WORDS = {"phishing", "phishing email", "spam", "phish", "1", "true"}
SAFE_WORDS = {"safe", "safe email", "legitimate", "ham", "legit", "0", "false"}


def find_input(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        sys.exit(f"Input file not found: {p}")
    candidates = [
        REPO / "data" / "raw" / "phishing-email" / "phishing_email.csv",
        REPO / "data" / "raw" / "phishing_email.csv",
        REPO / "data" / "raw" / "phishing-email.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    sys.exit(
        "phishing_email.csv not found. Expected at:\n"
        "  data/raw/phishing-email/phishing_email.csv\n"
        "Download it with:\n"
        "  kaggle datasets download -d naserabdullahalam/phishing-email-dataset "
        "--unzip -p data/raw/phishing-email\n"
        "If Kaggle login stalls, use the Enron-spam fallback for today:\n"
        "  https://huggingface.co/datasets/SetFit/enron_spam"
    )


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    text_col = next((c for c in TEXT_COLS if c in df.columns), None)
    label_col = next((c for c in LABEL_COLS if c in df.columns), None)
    if text_col is None or label_col is None:
        sys.exit(
            f"Could not find text/label columns in {path}.\n"
            f"Found columns: {list(df.columns)}\n"
            f"Looked for text in {TEXT_COLS} and label in {LABEL_COLS}."
        )
    out = pd.DataFrame(
        {"text": df[text_col].astype(str), "label_raw": df[label_col]}
    )
    # Numeric labels (the Kaggle file stores label as float 1.0/0.0).
    numeric = pd.to_numeric(out["label_raw"], errors="coerce")
    if numeric.notna().all():
        out["label"] = numeric.astype(int)
    else:
        lowered = out["label_raw"].astype(str).str.strip().str.lower()
        mapped = lowered.map(
            lambda v: 1 if v in PHISHING_WORDS else (0 if v in SAFE_WORDS else None)
        )
        if mapped.isna().any():
            bad = sorted(set(lowered[mapped.isna()]))[:10]
            sys.exit(f"Unrecognised label values: {bad}")
        out["label"] = mapped.astype(int)
    out = out[out["text"].str.strip().str.lower() != "nan"]
    out = out.dropna(subset=["label"]).drop_duplicates(subset=["text"])
    out = out[out["label"].isin([0, 1])].reset_index(drop=True)
    return out[["text", "label"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="CSV path (default: Kaggle file)")
    args = ap.parse_args()

    path = find_input(args.input)
    df = load(path)
    print(f"Loaded {len(df):,} emails from {path.name}")
    print("Class balance:\n", df["label"].value_counts().to_string())
    print(f"  phishing (1): {int((df['label'] == 1).sum()):,} "
          f"({(df['label'] == 1).mean() * 100:.1f}%)")
    print(f"  legitimate (0): {int((df['label'] == 0).sum()):,} "
          f"({(df['label'] == 0).mean() * 100:.1f}%)")
    lengths = df["text"].str.len()
    print(f"Email length (chars): mean {lengths.mean():.0f}, "
          f"median {lengths.median():.0f}, max {lengths.max():,}")

    # Fixed stratified split, seed 42: 80 / 10 / 10.
    train, temp = train_test_split(
        df, test_size=0.20, random_state=SEED, stratify=df["label"]
    )
    val, test = train_test_split(
        temp, test_size=0.50, random_state=SEED, stratify=temp["label"]
    )
    print(f"\nSplit (seed {SEED}): train {len(train):,} / "
          f"val {len(val):,} / test {len(test):,}")

    processed = REPO / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    train.to_csv(processed / "train.csv", index=False)
    val.to_csv(processed / "val.csv", index=False)
    test.to_csv(processed / "test.csv", index=False)
    print(f"Saved splits to {processed}/ (test.csv is held out until Week 5)")

    # Baseline: TF-IDF (1-2 grams, 20k features) + Logistic Regression.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=20_000, sublinear_tf=True, min_df=2
    )
    x_train = vectorizer.fit_transform(train["text"])
    x_val = vectorizer.transform(val["text"])
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(x_train, train["label"])

    pred = model.predict(x_val)
    proba = model.predict_proba(x_val)[:, 1]
    metrics = {
        "precision": precision_score(val["label"], pred, zero_division=0),
        "recall": recall_score(val["label"], pred, zero_division=0),
        "f1": f1_score(val["label"], pred, zero_division=0),
        "roc_auc": roc_auc_score(val["label"], proba),
    }
    print("\nBaseline on VALIDATION set (test set untouched):")
    print(classification_report(val["label"], pred,
                                target_names=["legitimate", "phishing"]))
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(val["label"], pred))

    results = REPO / "results"
    results.mkdir(parents=True, exist_ok=True)
    out_csv = results / "baseline_v1.csv"
    pd.DataFrame(
        [{"metric": k, "value": round(v, 4)} for k, v in metrics.items()]
    ).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} — paste these numbers into the README.")
    print("Week 1 done = this ran and the table above is in the README.")


if __name__ == "__main__":
    main()
