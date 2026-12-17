"""Batch scoring of a CSV file: validate every row with the form's rules, then score the valid rows.

Rows that fail validation are reported with the reason and are never scored.
Nothing from a batch is written to the database.
"""
import io

import numpy as np
import pandas as pd

from core.models import ModelArtifactError, get_threshold, label_for, load_bundle
from core.schemas import TASKS, validate_inputs

MAX_ROWS = 1000
MAX_BYTES = 2 * 1024 * 1024
ID_COLUMN = "record_id"


class BatchError(ValueError):
    """The file as a whole cannot be used (wrong columns, too big, not a CSV)."""


def template_csv(task_key: str, with_example: bool = True) -> str:
    """A CSV header with the module's columns (and one example row of default values)."""
    task = TASKS[task_key]
    cols = [ID_COLUMN, *task.feature_names]
    rows = [["example-1", *[f.default for f in task.features]]] if with_example else []
    return pd.DataFrame(rows, columns=cols).to_csv(index=False)


def column_guide(task_key: str) -> pd.DataFrame:
    rows = []
    for f in TASKS[task_key].features:
        if f.kind == "select":
            allowed = ", ".join(f"{k} = {v}" for k, v in f.options.items())
        else:
            allowed = f"{f.min:g} to {f.max:g}" + (f" {f.unit}" if f.unit and f.unit != "count" else "")
        rows.append({"Column": f.name, "Meaning": f.label, "Allowed values": allowed})
    return pd.DataFrame(rows)


def read_csv(data: bytes) -> pd.DataFrame:
    if len(data) > MAX_BYTES:
        raise BatchError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise BatchError("The file could not be read as a CSV.") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise BatchError("The file has no data rows.")
    if len(df) > MAX_ROWS:
        raise BatchError(f"The file has {len(df)} rows; the limit is {MAX_ROWS}.")
    return df


def score_frame(task_key: str, df: pd.DataFrame) -> pd.DataFrame:
    """One output row per input row: record id, status, score, label and any error."""
    task = TASKS[task_key]
    bundle = load_bundle(task_key)
    if bundle is None:
        raise ModelArtifactError(f"Model artifact for '{task_key}' is unavailable.")
    lookup = {c.lower(): c for c in df.columns}
    missing = [n for n in task.feature_names if n.lower() not in lookup]
    if missing:
        raise BatchError(f"Missing columns: {', '.join(missing)}. Download the template to see the expected header.")
    ignored = [c for c in df.columns if c.lower() not in {n.lower() for n in task.feature_names}
               and c.lower() != ID_COLUMN]

    threshold = get_threshold(task_key)
    valid, out = [], []
    for i, row in enumerate(df.to_dict(orient="records"), start=1):
        rid = str(row.get(lookup.get(ID_COLUMN, ID_COLUMN), "") or f"row {i}")
        raw = {n: row[lookup[n.lower()]] for n in task.feature_names}
        raw = {k: (None if str(v).strip() == "" else str(v).strip()) for k, v in raw.items()}
        try:
            empty = [k for k, v in raw.items() if v is None]
            if empty:
                raise ValueError(f"Empty value in: {', '.join(empty)}")
            cleaned = validate_inputs(task_key, raw)
        except ValueError as exc:
            out.append({"Row": i, "Record": rid, "Status": "Error", "Model score": np.nan, "Dataset label": "",
                        "Problem": str(exc)})
            continue
        valid.append((len(out), cleaned))
        out.append({"Row": i, "Record": rid, "Status": "Scored", "Model score": np.nan, "Dataset label": "",
                    "Problem": ""})

    if valid:
        cols = task.feature_names
        X = pd.DataFrame([c for _, c in valid], columns=cols).astype(bundle["background"][cols].dtypes.to_dict())
        probas = bundle["pipeline"].predict_proba(X)[:, 1]
        for (pos, _), p in zip(valid, probas):
            out[pos]["Model score"] = float(p)
            out[pos]["Dataset label"] = "Positive" if label_for(float(p), threshold) else "Negative"
    result = pd.DataFrame(out, columns=["Row", "Record", "Status", "Model score", "Dataset label", "Problem"])
    result.attrs["ignored_columns"] = ignored
    result.attrs["threshold"] = threshold
    return result
