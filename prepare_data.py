"""
AI SOC Analyst — data prep only (reused in Week 2 for fine-tuning).

Same loader and fixed split as src/baseline.py (stratified 80/10/10,
seed 42), but without training — it just writes the three split files
so the Week 2 QLoRA step can read data/processed/train.csv directly.

Run from the repo root (ai-soc-analyst/):
    python src/prepare_data.py
    # optional: python src/prepare_data.py --input data/raw/other.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import SEED, find_input, load  # noqa: E402

import pandas as pd
from sklearn.model_selection import train_test_split

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="CSV path (default: Kaggle file)")
    args = ap.parse_args()

    path = find_input(args.input)
    df = load(path)
    print(f"Loaded {len(df):,} emails from {path.name}")
    print("Class balance:\n", df["label"].value_counts().to_string())

    train, temp = train_test_split(
        df, test_size=0.20, random_state=SEED, stratify=df["label"]
    )
    val, test = train_test_split(
        temp, test_size=0.50, random_state=SEED, stratify=temp["label"]
    )
    processed = REPO / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    train.to_csv(processed / "train.csv", index=False)
    val.to_csv(processed / "val.csv", index=False)
    test.to_csv(processed / "test.csv", index=False)
    print(f"Split (seed {SEED}): train {len(train):,} / val {len(val):,} "
          f"/ test {len(test):,}")
    print(f"Saved to {processed}/ — test.csv stays untouched until Week 5.")


if __name__ == "__main__":
    main()
