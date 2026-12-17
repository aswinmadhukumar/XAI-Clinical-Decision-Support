"""Threshold, ROC, precision-recall and calibration analysis on the held-out test set.

metrics.json stores only summary metrics at the 0.5 threshold, not per-record
test scores. To draw curves without retraining, this module rebuilds the exact
held-out split the training script used and scores it with the *saved*
pipeline:

  1. load the raw dataset with the training script's own ``load()`` function
     (same cleaning: Pima zeros, heart '?' and num>0, lung YES/NO coding);
  2. apply the same steps as ``training/common.run_training`` before the split
     (keep the feature + target columns, drop exact duplicates, drop missing
     targets);
  3. call ``train_test_split`` with the same ``TEST_SIZE``, ``RANDOM_STATE``
     and stratification;
  4. score the test rows with ``models/<task>/pipeline.joblib``.

Nothing is fitted. The result is checked against the confusion matrix saved in
metrics.json; if they differ (for example the dataset file changed), the page
says so.

Set XAI_CDS_DATASETS to read the raw files from another folder.
"""
import contextlib
import importlib.util
import io
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from core.models import load_bundle, model_dir

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = Path(os.environ.get("XAI_CDS_TRAINING", PROJECT_ROOT / "training"))
DATASETS_DIR = Path(os.environ.get("XAI_CDS_DATASETS", PROJECT_ROOT / "datasets" / "raw"))

# task -> (training script, raw data file, target column passed to run_training)
SOURCES = {
    "diabetes": ("train_diabetes.py", "diabetes.csv", "Outcome"),
    "heart": ("train_heart.py", "processed.cleveland.data", "target"),
    "lung": ("train_lung.py", "survey_lung_cancer.csv", "LUNG_CANCER"),
}


class EvaluationUnavailable(RuntimeError):
    """Raised when the held-out split cannot be rebuilt (missing dataset or scripts)."""


def _load_training_module(script: str):
    """Import a training script read-only (its ``main()`` is never called)."""
    path = TRAINING_DIR / script
    if not path.exists():
        raise EvaluationUnavailable(f"Training script not found: {path.name}")
    # The scripts do `from common import ...`, so their folder must be importable.
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    name = f"_xai_training_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def cleaned_dataset(task_key: str) -> tuple[pd.DataFrame, pd.Series]:
    """The full dataset (X, y) exactly as training saw it before the train/test split."""
    script, data_file, target = SOURCES[task_key]
    data_path = DATASETS_DIR / data_file
    if not data_path.exists():
        raise EvaluationUnavailable(f"Dataset file not found: {data_file} (expected in {DATASETS_DIR}).")
    module = _load_training_module(script)
    spec = module.SPEC
    with contextlib.redirect_stdout(io.StringIO()):  # the loaders print audit notes
        df = module.load(data_path)
    # Mirror the pre-split steps of training/common.run_training exactly.
    df = df[spec.feature_columns + [target]].copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=[target])
    return df[spec.feature_columns], df[target].astype(int)


def held_out_split(task_key: str) -> tuple[pd.DataFrame, pd.Series]:
    """Rebuild the training script's held-out test split (X_test, y_test)."""
    X, y = cleaned_dataset(task_key)
    common = sys.modules["common"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=common.TEST_SIZE, stratify=y, random_state=common.RANDOM_STATE
    )
    return X_test, y_test


@st.cache_data(show_spinner=False)
def _scores(task_key: str, mtime: float) -> dict:
    bundle = load_bundle(task_key)
    X_test, y_test = held_out_split(task_key)
    proba = bundle["pipeline"].predict_proba(X_test)[:, 1]
    y = y_test.to_numpy().astype(int)
    saved_cm = bundle["meta"].get("confusion_matrix")
    cm_05 = confusion_at(y, proba, 0.5)
    matches = saved_cm is not None and [[cm_05["tn"], cm_05["fp"]], [cm_05["fn"], cm_05["tp"]]] == saved_cm
    return {"y": y, "proba": proba, "matches_saved": bool(matches), "n": int(len(y))}


def held_out_scores(task_key: str) -> dict:
    """y_true and model scores for the held-out test set, cached per model file version."""
    path = model_dir(task_key) / "pipeline.joblib"
    if not path.exists():
        raise EvaluationUnavailable("No trained model found.")
    return _scores(task_key, path.stat().st_mtime)


# ---- Metrics at a threshold ------------------------------------------------------

def confusion_at(y, proba, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
        "tp": int(((pred == 1) & (y == 1)).sum()),
    }


def _div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def metrics_at(y, proba, threshold: float) -> dict:
    c = confusion_at(y, proba, threshold)
    tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    f1 = _div(2 * precision * recall, precision + recall) if not (math.isnan(precision) or math.isnan(recall)) else float("nan")
    return {
        **c,
        "matrix": [[tn, fp], [fn, tp]],
        "accuracy": _div(tn + tp, tn + fp + fn + tp),
        "precision": precision,
        "recall": recall,
        "specificity": _div(tn, tn + fp),
        "f1": f1 if not math.isnan(f1) else (0.0 if tp == 0 else float("nan")),
    }


def threshold_sweep(y, proba, step: float = 0.01) -> pd.DataFrame:
    rows = []
    for t in np.round(np.arange(0.01, 1.0, step), 4):
        m = metrics_at(y, proba, float(t))
        rows.append({"threshold": float(t), **{k: m[k] for k in ("precision", "recall", "f1", "specificity")}})
    return pd.DataFrame(rows)


# ---- Curves ------------------------------------------------------------------

def roc_frame(y, proba) -> tuple[pd.DataFrame, float]:
    fpr, tpr, thr = roc_curve(y, proba)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr}), float(roc_auc_score(y, proba))


def pr_frame(y, proba) -> tuple[pd.DataFrame, float]:
    precision, recall, thr = precision_recall_curve(y, proba)
    df = pd.DataFrame({"recall": recall, "precision": precision, "threshold": [*thr, np.nan]})
    return df, float(average_precision_score(y, proba))


def calibration_frame(y, proba, n_bins: int = 5) -> tuple[pd.DataFrame, float]:
    """Reliability curve on quantile bins (small test sets), plus the Brier score."""
    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=n_bins, strategy="quantile")
    bins = pd.qcut(pd.Series(proba), q=n_bins, duplicates="drop")
    counts = bins.value_counts(sort=False).to_numpy()
    if len(counts) != len(mean_pred):  # duplicates dropped unevenly; fall back to no counts
        counts = np.full(len(mean_pred), np.nan)
    df = pd.DataFrame({"mean_predicted": mean_pred, "observed": frac_pos, "count": counts})
    return df, float(brier_score_loss(y, proba))
