"""Train the diabetes model on the Pima Indians Diabetes dataset (Kaggle).

Usage:
    python train_diabetes.py --data data/diabetes.csv --out models/diabetes

Expected columns: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
BMI, DiabetesPedigreeFunction, Age, Outcome (0/1).
"""
import argparse
from pathlib import Path

import pandas as pd

from common import TaskSpec, run_training

SPEC = TaskSpec(
    name="diabetes",
    target_meaning="Outcome = 1: diabetes recorded in the Pima dataset",
    # Pregnancies = 0 is a real value, so it is NOT treated as missing.
    numeric=["Pregnancies", "DiabetesPedigreeFunction", "Age"],
    # GUESS: a 0 in these columns is physiologically implausible and is
    # treated as "not measured", then median-imputed inside the pipeline.
    # Check each column's zero count before you rely on this.
    zero_as_missing=["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
    class_weight=None,  # GUESS: ~65/35 split, mild enough to leave unweighted
    notes=[
        "Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI treated as missing.",
    ],
)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    zero_counts = {c: int((df[c] == 0).sum()) for c in SPEC.zero_as_missing if c in df}
    print("Zero counts (treated as missing):", zero_counts)
    return df


ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "raw" / "diabetes.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "app" / "models" / "diabetes")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "reports" / "figures")
    args = ap.parse_args()
    run_training(SPEC, load(args.data), "Outcome", args.data, args.out, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
