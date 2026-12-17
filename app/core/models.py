"""Load trusted local model artifacts, validate schemas, and run predictions.

The app reads the output folders written by the training scripts
(../training/train_*.py), one per task:

    models/<task>/pipeline.joblib            fitted sklearn Pipeline on raw columns
    models/<task>/shap_background.csv        raw training rows used as SHAP reference
    models/<task>/metrics.json               chosen model, metrics, dataset metadata
    models/<task>/feature_schema.json        saved column order & ranges
    models/<task>/shap_global_importance.json / *.png  global SHAP artifacts

Set XAI_CDS_MODELS to read models from another folder.
"""
import json
import logging
import os
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from core import db
from core.schemas import TASKS, validate_inputs

MODELS_DIR = Path(os.environ.get("XAI_CDS_MODELS", Path(__file__).resolve().parent.parent / "models"))
METRIC_KEYS = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")
DEFAULT_THRESHOLD = 0.5
THRESHOLD_RANGE = (0.05, 0.95)


class ModelArtifactError(RuntimeError):
    """Raised when a model artifact is missing, malformed, or schema-incompatible."""


def model_dir(task_key: str) -> Path:
    if task_key not in TASKS:
        raise ValueError(f"Unknown prediction module: {task_key!r}")
    return MODELS_DIR / task_key


def _validate_artifacts(task_key: str, d: Path, report: dict, background: pd.DataFrame) -> None:
    expected_cols = TASKS[task_key].feature_names
    missing_bg = [c for c in expected_cols if c not in background.columns]
    if missing_bg:
        raise ModelArtifactError(
            f"Background reference data for '{task_key}' is missing expected columns: {missing_bg}"
        )

    if not report.get("placeholder", False):
        expected_set = set(expected_cols)
        schema_path = d / "feature_schema.json"
        if schema_path.exists():
            saved_schema = json.loads(schema_path.read_text(encoding="utf-8"))
            saved_order = saved_schema.get("feature_order", [])
            if len(saved_order) != len(expected_cols) or set(saved_order) != expected_set:
                raise ModelArtifactError(
                    f"Model schema mismatch for '{task_key}': saved features do not match application schema."
                )
        if "feature_order" in report:
            report_order = report["feature_order"]
            if len(report_order) != len(expected_cols) or set(report_order) != expected_set:
                raise ModelArtifactError(
                    f"Model metadata mismatch for '{task_key}': feature_order does not match application schema."
                )


@st.cache_resource(show_spinner=False)
def _load(task_key: str, mtime: float) -> dict:
    d = model_dir(task_key)
    bg_path = d / "shap_background.csv"
    if not bg_path.exists():
        raise ModelArtifactError(f"Missing SHAP background file for '{task_key}'.")

    report = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
    background = pd.read_csv(bg_path)
    _validate_artifacts(task_key, d, report, background)

    pipe = joblib.load(d / "pipeline.joblib")
    test = report.get("test_metrics", {})
    cm = test.get("confusion_matrix", {})
    dataset_meta = report.get("dataset", {})

    global_imp_path = d / "shap_global_importance.json"
    global_importance = json.loads(global_imp_path.read_text(encoding="utf-8")) if global_imp_path.exists() else None
    global_bar_path = d / "shap_global_bar.png"
    global_beeswarm_path = d / "shap_global_beeswarm.png"
    cm_plot_path = d / "confusion_matrix.png"
    cv_scores_path = d / "cv_scores.csv"
    cv_scores = pd.read_csv(cv_scores_path) if cv_scores_path.exists() else None

    return {
        "pipeline": pipe,
        "background": background,
        "meta": {
            "model_name": report.get("chosen_model", "unknown").replace("_", " ").title(),
            "chosen_model_key": report.get("chosen_model", "unknown"),
            "selection_reason": report.get("selection_reason"),
            "is_placeholder": bool(report.get("placeholder", False)),
            "trained_at": report.get("created_utc", "unknown"),
            "rows_used": dataset_meta.get("rows_used"),
            "dataset_sha256": dataset_meta.get("sha256"),
            "versions": report.get("versions", {}),
            "cv_summary": report.get("cv_summary", {}),
            "metrics": {k: test[k] for k in METRIC_KEYS if k in test},
            "confusion_matrix": cm.get("matrix"),
            "notes": report.get("notes", []),
            "target_meaning": report.get("target_meaning"),
            "class_counts": dataset_meta.get("class_counts", {}),
            "train_rows": dataset_meta.get("train_rows"),
            "test_rows": dataset_meta.get("test_rows"),
            "duplicates_dropped": dataset_meta.get("duplicates_dropped"),
            "best_params": report.get("best_params", {}),
            "settings": report.get("settings", {}),
            "cv_scores": cv_scores,
            "threshold": DEFAULT_THRESHOLD,  # training-time threshold; see get_threshold() for the live one
            "global_importance": global_importance,
            "global_bar_path": str(global_bar_path) if global_bar_path.exists() else None,
            "global_beeswarm_path": str(global_beeswarm_path) if global_beeswarm_path.exists() else None,
            "cm_plot_path": str(cm_plot_path) if cm_plot_path.exists() else None,
        },
    }


def load_bundle(task_key: str) -> dict | None:
    d = model_dir(task_key)
    path = d / "pipeline.joblib"
    if not path.exists():
        return None
    # mtime is part of the cache key, so retraining is picked up without a restart.
    return _load(task_key, path.stat().st_mtime)


def to_frame(task_key: str, inputs: dict, like: pd.DataFrame | None = None) -> pd.DataFrame:
    cols = TASKS[task_key].feature_names
    df = pd.DataFrame([[inputs[c] for c in cols]], columns=cols)
    if like is not None:
        df = df.astype(like[cols].dtypes.to_dict())
    return df


def _threshold_key(task_key: str) -> str:
    return f"threshold:{task_key}"


def get_threshold(task_key: str) -> float:
    """Decision threshold used by predictions: the admin-set value, else 0.5."""
    if task_key not in TASKS:
        raise ValueError(f"Unknown prediction module: {task_key!r}")
    try:
        raw = db.get_setting(_threshold_key(task_key))
    except sqlite3.Error:  # settings table not created yet: fall back to the default
        logging.getLogger("xai_cds.models").warning("Could not read threshold setting; using default.")
        return DEFAULT_THRESHOLD
    try:
        value = float(raw) if raw is not None else DEFAULT_THRESHOLD
    except ValueError:
        return DEFAULT_THRESHOLD
    lo, hi = THRESHOLD_RANGE
    return value if lo <= value <= hi else DEFAULT_THRESHOLD


def set_threshold(task_key: str, value: float, updated_by: int | None = None) -> float:
    """Store the decision threshold for a task (callers must check admin rights; see auth)."""
    if task_key not in TASKS:
        raise ValueError(f"Unknown prediction module: {task_key!r}")
    value = round(float(value), 2)
    lo, hi = THRESHOLD_RANGE
    if not (lo <= value <= hi):
        raise ValueError(f"Threshold must be between {lo} and {hi}.")
    if value == DEFAULT_THRESHOLD:
        db.delete_setting(_threshold_key(task_key))
    else:
        db.set_setting(_threshold_key(task_key), f"{value:.2f}", updated_by)
    return value


def label_for(proba: float, threshold: float) -> int:
    return int(proba >= threshold)


def predict(task_key: str, inputs: dict) -> tuple[float, int]:
    validated = validate_inputs(task_key, inputs)
    bundle = load_bundle(task_key)
    if bundle is None:
        raise ModelArtifactError(f"Model artifact for '{task_key}' is unavailable.")
    X = to_frame(task_key, validated, like=bundle["background"])
    proba = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return proba, label_for(proba, get_threshold(task_key))
