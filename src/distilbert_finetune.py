"""AI SOC Analyst - Week 2: DistilBERT fine-tuning (Colab T4).

Train split par train, sirf validation par check.
Test set ko haath nahi lagana - woh Week 5 ke liye band hai.

Colab mein pehle:
    !pip install -q transformers datasets accelerate scikit-learn
Phir apni train/validation CSV Drive se upload karke neeche paths set karo.
CSV mein ek text column aur ek label column hona chahiye
(label: 1 = phishing, 0 = legit). Column ke naam neeche badal sakte ho.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

# ---- Sirf ye 4 cheezen apni files ke hisaab se check karo ----
TRAIN_CSV = "train.csv"
VAL_CSV = "validation.csv"
TEXT_COL = "text"
LABEL_COL = "label"
# ---------------------------------------------------------------

MAX_LEN = 512          # Day 6 word-length result se final
SEED = 42              # Week 1 wala hi split seed
MODEL = "distilbert-base-uncased"

train_df = pd.read_csv(TRAIN_CSV)[[TEXT_COL, LABEL_COL]].dropna()
val_df = pd.read_csv(VAL_CSV)[[TEXT_COL, LABEL_COL]].dropna()
train_df[LABEL_COL] = train_df[LABEL_COL].astype(int)
val_df[LABEL_COL] = val_df[LABEL_COL].astype(int)
print("train:", len(train_df), " validation:", len(val_df))
print(train_df[LABEL_COL].value_counts(normalize=True))

tokenizer = AutoTokenizer.from_pretrained(MODEL)

def tokenize(batch):
    return tokenizer(batch[TEXT_COL], truncation=True, max_length=MAX_LEN)

train_ds = Dataset.from_pandas(train_df, preserve_index=False).map(tokenize, batched=True)
val_ds = Dataset.from_pandas(val_df, preserve_index=False).map(tokenize, batched=True)
train_ds = train_ds.rename_column(LABEL_COL, "labels")
val_ds = val_ds.rename_column(LABEL_COL, "labels")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=2, id2label={0: "legit", 1: "phishing"},
    label2id={"legit": 0, "phishing": 1})

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    preds = logits.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "roc_auc": roc_auc_score(labels, probs[:, 1])}

args = TrainingArguments(
    output_dir="distilbert-soc",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=2,          # pehle 2 epoch, zyada baad mein sochenge
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    seed=SEED,
    report_to=[],
)

trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  eval_dataset=val_ds, compute_metrics=compute_metrics)
trainer.train()

# ---- Validation par final numbers (test set nahi) ----
pred_out = trainer.predict(val_ds)
logits, labels = pred_out.predictions, pred_out.label_ids
probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
preds = logits.argmax(axis=1)
precision, recall, f1, _ = precision_recall_fscore_support(
    labels, preds, average="binary", zero_division=0)
print(classification_report(labels, preds, target_names=["legit", "phishing"]))
print("confusion matrix:\n", confusion_matrix(labels, preds))

pd.DataFrame([{
    "model": "DistilBERT", "max_len": MAX_LEN, "epochs": 2,
    "precision": precision, "recall": recall, "f1": f1,
    "roc_auc": roc_auc_score(labels, probs[:, 1]),
}]).to_csv("results_distilbert_v1.csv", index=False)
print("Saved: results_distilbert_v1.csv")
print("Compare: Logistic Regression F1 0.9896 (false alarms 56), XGBoost F1 0.9825 (115)")
