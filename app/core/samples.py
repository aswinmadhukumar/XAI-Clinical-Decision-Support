"""Real example records for the prediction forms, taken from each module's held-out test set.

Typing thirteen heart-test values by hand is slow and easy to get wrong in a
demo. These presets fill the form with real records the model never trained on:

* a typical record labelled positive in the dataset (the median score among
  correctly scored positives),
* a typical record labelled negative (the median among correctly scored negatives),
* a borderline record (the score closest to the decision threshold).

Records with missing values are skipped, and every preset passes the same input
validation as the form. If the dataset files are not available the presets are
simply not offered.
"""
import logging

import numpy as np
import pandas as pd
import streamlit as st

from core.models import model_dir
from core.schemas import TASKS, validate_inputs

logger = logging.getLogger("xai_cds.samples")

SAMPLE_LABELS = {
    "positive": "Typical positive record",
    "negative": "Typical negative record",
    "borderline": "Borderline record",
}


def _valid_rows(task_key: str, X: pd.DataFrame) -> list[tuple[int, dict]]:
    out = []
    for i, (_, row) in enumerate(X.iterrows()):
        if row.isna().any():
            continue
        try:
            out.append((i, validate_inputs(task_key, row.to_dict())))
        except ValueError:
            continue
    return out


def _median_index(candidates: list[int], proba: np.ndarray) -> int | None:
    if not candidates:
        return None
    order = sorted(candidates, key=lambda i: proba[i])
    return order[len(order) // 2]


@st.cache_data(show_spinner=False)
def _samples(task_key: str, threshold: float, version: float) -> dict[str, dict]:
    from core.evaluation import held_out_scores, held_out_split

    X_test, _ = held_out_split(task_key)
    scores = held_out_scores(task_key)
    y, proba = scores["y"], scores["proba"]
    rows = dict(_valid_rows(task_key, X_test))
    if not rows:
        return {}
    idx = list(rows)
    pos = [i for i in idx if y[i] == 1 and proba[i] >= threshold]
    neg = [i for i in idx if y[i] == 0 and proba[i] < threshold]
    picks = {
        "positive": _median_index(pos, proba),
        "negative": _median_index(neg, proba),
        "borderline": min(idx, key=lambda i: abs(proba[i] - threshold)),
    }
    return {
        k: {"inputs": rows[i], "label": int(y[i]), "score": float(proba[i])}
        for k, i in picks.items() if i is not None
    }


def sample_records(task_key: str, threshold: float) -> dict[str, dict]:
    """{kind: {"inputs", "label", "score"}}; empty if the dataset or model is unavailable."""
    if task_key not in TASKS:
        raise ValueError(f"Unknown prediction module: {task_key!r}")
    path = model_dir(task_key) / "pipeline.joblib"
    if not path.exists():
        return {}
    try:
        return _samples(task_key, round(float(threshold), 4), path.stat().st_mtime)
    except Exception:  # noqa: BLE001 - presets are optional; never break the page
        logger.warning("Sample records unavailable for task=%s", task_key, exc_info=True)
        return {}
