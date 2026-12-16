"""Day 6: word-length percentiles on the TRAIN split only.

Purpose: choose max_len for Week 2 fine-tuning (starts Fri 18 Dec).
Test set stays untouched. Light run - no training, laptop-safe.

Run from repo root:  python src/word_length.py
Saves: results/word_length.csv
"""
from pathlib import Path
import sys
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "data" / "processed" / "train.csv"
OUT = REPO / "results" / "word_length.csv"

if not TRAIN.exists():
    sys.exit(f"Not found: {TRAIN}  (run from repo root, check data/processed/)")

df = pd.read_csv(TRAIN, low_memory=False)
if "text" not in df.columns:
    sys.exit(f"Expected a 'text' column, found: {list(df.columns)}")

words = df["text"].astype(str).str.split().str.len()
# Rough token estimate: English tokenizers average ~1.3 tokens per word.
tokens_est = (words * 1.3).round()

rows = []
for name, series in [("words", words), ("tokens_est_1.3x", tokens_est)]:
    for p in [50, 90, 95, 99]:
        rows.append({"measure": name, "percentile": p,
                     "value": int(series.quantile(p / 100))})
    rows.append({"measure": name, "percentile": "max",
                 "value": int(series.max())})

result = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT, index=False)

p95_tokens = int(tokens_est.quantile(0.95))
suggested = 256 if p95_tokens <= 256 else 512
print(f"Train emails: {len(df):,}")
print(result.to_string(index=False))
print(f"\n95% of emails fit in ~{p95_tokens} tokens (estimated).")
print(f"Suggested max_len for fine-tuning: {suggested}")
print(f"Saved: {OUT}")
print("\nREADME line to paste:")
print(f"- Day 6: word-length check on train split only; "
      f"95th percentile ~{p95_tokens} tokens (est.), "
      f"so max_len={suggested} chosen for Week 2 fine-tuning. "
      f"Test set untouched.")
