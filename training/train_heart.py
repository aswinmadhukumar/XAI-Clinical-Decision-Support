"""Train the heart-disease model on the UCI Cleveland Heart Disease dataset.

Usage:
    python train_heart.py --data data/processed.cleveland.data --out models/heart

Accepts either the UCI file `processed.cleveland.data` (no header row, 14
columns) or a CSV with a header that uses the same 14 column names.
'?' is read as missing. Target: num = 0 -> 0 (no recorded disease),
num 1-4 -> 1 (disease present).
"""
import argparse
from pathlib import Path

import pandas as pd

from common import TaskSpec, run_training

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

SPEC = TaskSpec(
    name="heart",
    target_meaning="target = 1: num in 1-4 (angiographic disease present) in the Cleveland data",
    # sex, fbs and exang are already 0/1, so they go through the numeric branch.
    # GUESS: ca (number of major vessels, 0-3) is treated as numeric/ordinal.
    numeric=["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"],
    # GUESS: cp, restecg, slope and thal are nominal codes, so they are one-hot encoded.
    categorical=["cp", "restecg", "slope", "thal"],
    class_weight=None,  # roughly balanced (~54/46)
    notes=[
        "'?' read as missing (ca and thal); imputed inside the pipeline.",
        "Binary target: num > 0 -> 1.",
    ],
)


def load(path: Path) -> pd.DataFrame:
    with open(path) as f:
        first = f.readline()
    has_header = any(ch.isalpha() for ch in first.replace("?", ""))
    df = pd.read_csv(
        path,
        header=0 if has_header else None,
        names=None if has_header else COLUMNS,
        na_values="?",
        skipinitialspace=True,
    )
    df.columns = df.columns.str.strip()
    if "num" not in df.columns:
        # The Kaggle "heart.csv" (1025 rows, 'target' column) is a different,
        # re-coded file with many duplicates; this script expects UCI's 'num'.
        raise ValueError("No 'num' column. Use the UCI Cleveland file (processed.cleveland.data).")
    df["target"] = (pd.to_numeric(df["num"]) > 0).astype(int)
    print("Missing values ('?'):", {c: int(v) for c, v in df.isna().sum().items() if v})
    return df


ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "raw" / "processed.cleveland.data")
    ap.add_argument("--out", type=Path, default=ROOT / "app" / "models" / "heart")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "reports" / "figures")
    args = ap.parse_args()
    run_training(SPEC, load(args.data), "target", args.data, args.out, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
