"""Eval-only: saved DistilBERT checkpoint ko FULL val.csv (8,208) par check karo.
Training dobara NAHI. Colab mein:
  1) data/processed/val.csv upload karo (validation.csv NAHI)
  2) ye poora cell paste karke chalao - checkpoint khud dhoond le ga,
     path likhne ki zaroorat nahi.
Expected time: T4 par kuch minutes (8,208 emails, batch 32).
Agar checkpoint na mile to script saaf bata kar ruk jaye ga - retrain NAHI kare ga.
"""
import csv, glob, os, sys
csv.field_size_limit(sys.maxsize)  # lambi emails par csv error rokta hai

VAL_CSV = "val.csv"
MAX_LEN = 512
EXPECTED_ROWS, EXPECTED_LEGIT, EXPECTED_PHISH = 8208, 3923, 4285


def find_checkpoint():
    """Colab working dir mein saved model folder dhoondo (config.json wala)."""
    candidates = []
    for pattern in ("**/checkpoint-*", "distilbert-soc", "distilbert*", "*soc*"):
        for path in glob.glob(pattern, recursive=True):
            if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
                candidates.append(path)
    if not candidates:
        return None
    # sab se zyada step number wala checkpoint, warna sab se naya folder
    def step(p):
        tail = os.path.basename(p.rstrip("/")).rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else -1
    return sorted(set(candidates), key=lambda p: (step(p), os.path.getmtime(p)))[-1]


def check_val(rows, legit, phish):
    assert rows == EXPECTED_ROWS and legit == EXPECTED_LEGIT and phish == EXPECTED_PHISH, (
        "STOP: ye Week 1 wali val.csv nahi hai "
        f"(8,208 rows chahiye, mili {rows}). Sahi file upload karo: data/processed/val.csv"
    )


def main():
    checkpoint = find_checkpoint()
    if checkpoint is None:
        print("STOP: saved checkpoint nahi mila is Colab session mein.")
        print("Screenshot bhej do - retrain ka faisla saath karte hain, khud retrain mat karo.")
        return
    print("checkpoint mila:", checkpoint)

    import numpy as np, pandas as pd
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, Trainer, TrainingArguments)

    val = pd.read_csv(VAL_CSV)[["text", "label"]].dropna()
    val["label"] = val["label"].astype(int)
    counts = val["label"].value_counts().to_dict()
    print("val rows:", len(val), "labels:", counts)
    check_val(len(val), counts.get(0, 0), counts.get(1, 0))

    try:
        tok = AutoTokenizer.from_pretrained(checkpoint)
    except Exception:
        tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    ds = Dataset.from_pandas(val, preserve_index=False).map(
        lambda b: tok(b["text"], truncation=True, max_length=MAX_LEN,
                      padding="max_length"), batched=True)
    ds = ds.rename_column("label", "labels")
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    trainer = Trainer(model=model, args=TrainingArguments(
        output_dir="eval-only", per_device_eval_batch_size=32, report_to=[]))
    out = trainer.predict(ds)
    logits, labels = out.predictions, out.label_ids
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    preds = logits.argmax(axis=1)
    print(classification_report(labels, preds, target_names=["legit", "phishing"]))
    print("confusion matrix:\n", confusion_matrix(labels, preds))
    print("roc_auc:", roc_auc_score(labels, probs[:, 1]))
    print("Compare same-set: LogReg F1 0.9896, false alarms 56/3923; XGBoost F1 0.9825, 115")


if __name__ == "__main__":
    main()
