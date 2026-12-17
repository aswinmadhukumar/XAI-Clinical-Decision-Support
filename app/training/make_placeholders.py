"""Write PLACEHOLDER models so the app runs before real training.

    python -m training.make_placeholders            # all tasks, skips any real model
    python -m training.make_placeholders --force    # overwrite even real models

Each placeholder is trained on random rows inside the form's ranges with an
arbitrary label rule. Its outputs mean nothing. It writes the same files as the
real training scripts (../training/train_*.py), with "placeholder": true in
metrics.json so the app shows a warning.
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.models import MODELS_DIR
from core.schemas import TASKS, Task

SEED = 42


def synthetic_data(task: Task, n: int = 400) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(SEED)
    cols = {}
    for f in task.features:
        if f.kind == "select":
            cols[f.name] = rng.choice(list(f.options.keys()), size=n)
        else:
            vals = rng.uniform(f.min, f.max, size=n)
            cols[f.name] = np.round(vals).astype(int) if isinstance(f.step, int) else vals
    X = pd.DataFrame(cols)
    numeric = X.apply(lambda s: s if pd.api.types.is_numeric_dtype(s) else pd.factorize(s)[0])
    z = (numeric - numeric.mean()) / (numeric.std() + 1e-9)
    y = pd.Series((z.values @ rng.normal(size=X.shape[1]) + rng.normal(size=n) > 0).astype(int))
    return X, y


def make(task: Task) -> None:
    X, y = synthetic_data(task)
    text_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in text_cols]
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
        *([("cat", OneHotEncoder(handle_unknown="ignore"), text_cols)] if text_cols else []),
    ])
    pipe = Pipeline([("preprocess", prep), ("model", LogisticRegression(max_iter=1000))]).fit(X, y)

    out = MODELS_DIR / task.key
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "pipeline.joblib")
    X.sample(100, random_state=SEED).to_csv(out / "shap_background.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "task": task.key,
        "placeholder": True,
        "chosen_model": "placeholder_logistic_regression",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Trained on random data. Not a real model.",
    }, indent=2))
    print(f"[{task.key}] placeholder written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite real models too")
    args = ap.parse_args()
    for task in TASKS.values():
        metrics = MODELS_DIR / task.key / "metrics.json"
        if metrics.exists() and not json.loads(metrics.read_text()).get("placeholder") and not args.force:
            print(f"[{task.key}] real model found, left alone")
            continue
        make(task)


if __name__ == "__main__":
    main()
