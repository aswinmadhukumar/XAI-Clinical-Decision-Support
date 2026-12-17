"""Train the lung-cancer SURVEY-LABEL model on the Kaggle survey dataset.

The model predicts the dataset's recorded LUNG_CANCER label only. It does not
diagnose lung cancer (see proposal section 10.3).

Usage:
    python train_lung.py --data data/survey_lung_cancer.csv --out models/lung

GUESS: assumes the commonly circulated file (~309 rows) with columns GENDER
(M/F), AGE, symptom/lifestyle columns coded 1 = no, 2 = yes, and LUNG_CANCER
(YES/NO). Check the file you download; column names with trailing spaces
(e.g. "FATIGUE ") are stripped automatically.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import TaskSpec, run_training

SYMPTOMS = [
    "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE", "CHRONIC DISEASE",
    "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL CONSUMING", "COUGHING",
    "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN",
]

SPEC = TaskSpec(
    name="lung",
    target_meaning="LUNG_CANCER = YES as recorded in the Kaggle survey file (not a diagnosis)",
    # The 1/2 survey codes are kept as they are, so the app sends the same codes.
    numeric=["AGE"] + SYMPTOMS,
    categorical=["GENDER"],
    # GUESS: the label is heavily imbalanced (~87% YES), so classes are weighted.
    class_weight="balanced",
    notes=[
        "Predicts the survey's recorded LUNG_CANCER label only; not a clinical diagnosis.",
        "Symptom columns use the file's coding (1 = no, 2 = yes).",
        "Exact duplicate rows dropped before the split.",
    ],
)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["GENDER"] = df["GENDER"].astype(str).str.strip().str.upper()
    label = df["LUNG_CANCER"].astype(str).str.strip().str.upper()
    unknown = set(label) - {"YES", "NO"}
    if unknown:
        raise ValueError(f"Unexpected LUNG_CANCER values: {unknown}")
    df["LUNG_CANCER"] = (label == "YES").astype(int)
    bad = {c: sorted(df[c].dropna().unique().tolist()) for c in SYMPTOMS
           if c in df and not set(df[c].dropna().unique()) <= {1, 2}}
    if bad:
        print("WARNING: symptom columns not coded 1/2:", bad)
    return df


ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "datasets" / "raw" / "survey_lung_cancer.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "app" / "models" / "lung")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "reports" / "figures")
    args = ap.parse_args()
    run_training(SPEC, load(args.data), "LUNG_CANCER", args.data, args.out, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
