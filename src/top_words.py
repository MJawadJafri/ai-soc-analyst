"""
AI SOC Analyst — Week 1 Day 3 (Sun 13 Dec 2026).

Plain idea: which words does the model lean on? Compare how often each
word appears in phishing vs legitimate emails. Words much more common
in phishing are the model's clues; words much more common in legitimate
mail are its "this looks normal" clues. This table goes in the paper.

Uses ONLY data/processed/train.csv, so the test set stays untouched
until Week 5. No fine-tuning — that is Week 2 (from 18 Dec).

Run from the repo root (ai-soc-analyst/):
    python src/top_words.py
    # optional: python src/top_words.py --top 30

Saves results/top_words.csv and prints the top words for both classes.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
WORD_RE = re.compile(r"[a-z][a-z']{2,}")
STOP = set(
    "the and for are but not you all any can had her was one our out has have "
    "been were they this that with from will would there their what when your "
    "which them then than into also just over such only other some more most "
    "very much many each about after before between through during under".split()
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None,
                    help="CSV path (default: data/processed/train.csv)")
    ap.add_argument("--top", type=int, default=20,
                    help="Words to show per class (default 20)")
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
    df["text"] = df["text"].fillna("").astype(str)

    # Document frequency: in how many emails does each word appear at all?
    # (Easier to explain in the paper than raw word counts.)
    def doc_freq(texts: pd.Series) -> Counter:
        freq: Counter = Counter()
        for text in texts:
            freq.update({w for w in WORD_RE.findall(text.lower()) if w not in STOP})
        return freq

    phish_counts = doc_freq(df.loc[df["label"] == 1, "text"])
    legit_counts = doc_freq(df.loc[df["label"] == 0, "text"])
    n_phish = int((df["label"] == 1).sum())
    n_legit = int((df["label"] == 0).sum())

    words = np.array(
        [w for w in set(phish_counts) | set(legit_counts)
         if phish_counts[w] + legit_counts[w] >= 5]
    )
    phish_df = np.array([phish_counts[w] for w in words], dtype=float)
    legit_df = np.array([legit_counts[w] for w in words], dtype=float)

    # Log-odds with +1 smoothing: >0 leans phishing, <0 leans legitimate.
    log_odds = np.log((phish_df + 1) / (n_phish - phish_df + 1)) - np.log(
        (legit_df + 1) / (n_legit - legit_df + 1)
    )

    table = pd.DataFrame(
        {
            "word": words,
            "phishing_emails_pct": 100 * phish_df / n_phish,
            "legitimate_emails_pct": 100 * legit_df / n_legit,
            "log_odds": log_odds,
        }
    ).sort_values("log_odds", ascending=False)

    out = REPO / "results" / "top_words.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    pd.set_option("display.width", 100)
    print(f"Train emails: {n_phish:,} phishing, {n_legit:,} legitimate")
    print(f"\nTop {args.top} words leaning PHISHING:")
    print(table.head(args.top).round(2).to_string(index=False))
    print(f"\nTop {args.top} words leaning LEGITIMATE:")
    print(table.tail(args.top).iloc[::-1].round(2).to_string(index=False))
    print(f"\nFull table saved to {out}")
    print("Next: write 3 findings in the README in your own words,")
    print("then commit results/top_words.csv with the README.")


if __name__ == "__main__":
    main()
