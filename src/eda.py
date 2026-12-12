"""
AI SOC Analyst — Week 1 Day 2 EDA (Sat 12 Dec 2026).

Plain idea: before improving the model, look at how phishing and
legitimate emails differ — length, links, shouting (CAPS / !!!).
Those differences become features and paper material later.

Uses ONLY data/processed/train.csv (written by baseline.py on Day 1),
so the test set stays untouched until Week 5.

Run from the repo root (ai-soc-analyst/):
    python src/eda.py
    # optional: python src/eda.py --input data/processed/train.csv

Saves results/eda_summary.csv and prints the same table.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


def features(text: pd.Series) -> pd.DataFrame:
    letters = text.str.replace(r"[^A-Za-z]", "", regex=True)
    return pd.DataFrame(
        {
            "chars": text.str.len(),
            "words": text.str.split().str.len(),
            "urls": text.apply(lambda t: len(URL_RE.findall(t))),
            "has_url": text.str.contains(URL_RE).astype(int),
            "exclamations": text.str.count("!"),
            "caps_ratio": (
                text.str.count(r"[A-Z]") / letters.str.len().replace(0, pd.NA)
            ).fillna(0),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None,
                    help="CSV path (default: data/processed/train.csv)")
    args = ap.parse_args()

    path = Path(args.input) if args.input else REPO / "data" / "processed" / "train.csv"
    if not path.exists():
        sys.exit(
            f"Train split not found: {path}\n"
            "Day 1's baseline.py writes it — run that first, or pass --input."
        )

    df = pd.read_csv(path, low_memory=False)
    if not {"text", "label"}.issubset(df.columns):
        sys.exit(f"Expected text/label columns, found: {list(df.columns)}")
    df["text"] = df["text"].astype(str)

    print(f"Train emails: {len(df):,}  (test set untouched)")
    balance = df["label"].value_counts(normalize=True).sort_index()
    for label, name in [(0, "legitimate"), (1, "phishing")]:
        n = int((df["label"] == label).sum())
        print(f"  {name}: {n:,} ({balance.get(label, 0) * 100:.1f}%)")

    feats = features(df["text"])
    feats["label"] = df["label"].values
    summary = (
        feats.groupby("label")
        .agg(["mean", "median"])
        .round(3)
        .rename(index={0: "legitimate", 1: "phishing"})
    )
    print("\nPer-class averages (mean / median):")
    print(summary.to_string())

    results = REPO / "results"
    results.mkdir(parents=True, exist_ok=True)
    out = results / "eda_summary.csv"
    summary.to_csv(out)
    print(f"\nSaved {out}")
    print("Next: write 3 findings in the README in your own words, e.g.")
    print("  'Phishing emails have X links on average vs Y for legitimate.'")


if __name__ == "__main__":
    main()
