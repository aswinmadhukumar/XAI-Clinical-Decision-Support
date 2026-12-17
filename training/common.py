"""Shared training code for the three disease modules.

Each disease script (train_diabetes.py, train_heart.py, train_lung.py) loads its
own dataset, describes its columns, and calls `run_training`. Nothing here mixes
datasets: every call trains, compares and saves one task on its own.

Workflow (follows section 9.4 and 11 of the proposal):
  1. Drop exact duplicate rows, then split into train/test (stratified).
  2. Build one preprocessing + model Pipeline per candidate model, so that
     imputation, scaling and encoding are fitted inside each CV training fold.
  3. Tune each candidate (Logistic Regression, Random Forest) with a grid
     search scored by ROC-AUC, and estimate the tuned model's performance with
     NESTED stratified 5-fold CV on the training portion only: the search runs
     inside every outer training fold, so the outer fold never informs tuning.
  4. Pick a model on nested-CV metrics (not accuracy alone).
  5. Re-run the search on the whole training portion, refit the best pipeline,
     and evaluate it ONCE on the held-out test set. The test set is never used
     for tuning or selection.
  6. Save the pipeline, metrics, confusion matrix and the inputs the Streamlit
     app and SHAP step will need.

Lines marked "GUESS:" are choices the proposal does not fix. Review them.
"""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# GUESS: 80/20 split and a fixed seed so results are reproducible.
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_FOLDS = 5

CV_SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "f1": "f1",
    "roc_auc": "roc_auc",
}

# GUESS: choose the model with the best mean CV ROC-AUC; if the two are within
# this margin, prefer the higher mean CV F1. Change SELECTION_METRIC to
# "recall" if missing a positive case matters most for your report.
SELECTION_METRIC = "roc_auc"
TIE_BREAK_METRIC = "f1"
TIE_MARGIN = 0.005

# Hyperparameter grids searched inside the CV (keys use the pipeline step name
# "model__"). Each grid contains the earlier fixed baseline settings
# (LogisticRegression alpha=1.0 i.e. C=1, L2; RandomForest 300 trees,
# min_samples_leaf=2, unlimited depth, sqrt features), so the search can only
# keep or replace them on inner-CV evidence.
# scikit-learn 1.10 regularises LogisticRegression with `alpha` (= 1/C) and
# `l1_ratio` (0 = L2, 1 = L1, between = elastic net); `C`/`penalty` are deprecated.
SEARCH_SCORING = "roc_auc"
PARAM_GRIDS = {
    "logistic_regression": {
        "model__alpha": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
        "model__l1_ratio": [0.0, 0.5, 1.0],
    },
    "random_forest": {
        "model__max_depth": [None, 4, 8],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", 0.5],
    },
}


@dataclass
class TaskSpec:
    """Describes one disease task's columns."""

    name: str                      # e.g. "diabetes"
    target_meaning: str            # what label 1 means, for the report
    numeric: list[str] = field(default_factory=list)
    # numeric columns where 0 means "not measured" (imputed as missing)
    zero_as_missing: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    class_weight: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def feature_columns(self) -> list[str]:
        return self.numeric + self.zero_as_missing + self.categorical


def build_preprocessor(spec: TaskSpec, *, scale_numeric: bool = True) -> ColumnTransformer:
    """Imputation, optional scaling, and encoding, all fitted on training data only.

    Uses only scikit-learn classes, so the saved pipeline loads in the app
    without importing this module. Tree models pass ``scale_numeric=False``.
    """
    transformers = []
    if spec.numeric:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), spec.numeric))
    if spec.zero_as_missing:
        steps = [("impute", SimpleImputer(missing_values=0, strategy="median"))]
        if scale_numeric:
            steps.append(("scale", StandardScaler()))
        transformers.append(("zero_missing", Pipeline(steps), spec.zero_as_missing))
    if spec.categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            spec.categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_candidates(spec: TaskSpec) -> dict[str, Pipeline]:
    # Fixed documented baseline settings; scaling is enabled for Logistic Regression
    # and skipped for Random Forest per ML methodology Section 6.2.
    return {
        "logistic_regression": Pipeline([
            ("preprocess", build_preprocessor(spec, scale_numeric=True)),
            ("model", LogisticRegression(max_iter=5000, class_weight=spec.class_weight, random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("preprocess", build_preprocessor(spec, scale_numeric=False)),
            ("model", RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight=spec.class_weight,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )),
        ]),
    }


def build_search(model_name: str, pipe: Pipeline, cv: StratifiedKFold) -> GridSearchCV:
    """Grid search over PARAM_GRIDS[model_name], scored by ROC-AUC, refit on best."""
    return GridSearchCV(
        pipe,
        PARAM_GRIDS[model_name],
        scoring=SEARCH_SCORING,
        cv=cv,
        refit=True,
        n_jobs=-1,
        error_score="raise",
    )


def _jsonable(params: dict) -> dict:
    return {k.removeprefix("model__"): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _choose(cv_summary: dict[str, dict[str, float]]) -> tuple[str, str]:
    ranked = sorted(cv_summary, key=lambda m: cv_summary[m][f"{SELECTION_METRIC}_mean"], reverse=True)
    best, second = ranked[0], ranked[1]
    gap = cv_summary[best][f"{SELECTION_METRIC}_mean"] - cv_summary[second][f"{SELECTION_METRIC}_mean"]
    if gap < TIE_MARGIN and (
        cv_summary[second][f"{TIE_BREAK_METRIC}_mean"] > cv_summary[best][f"{TIE_BREAK_METRIC}_mean"]
    ):
        return second, (
            f"CV {SELECTION_METRIC} within {TIE_MARGIN}; picked higher CV {TIE_BREAK_METRIC}"
        )
    return best, f"highest mean CV {SELECTION_METRIC}"


def _feature_schema(spec: TaskSpec, X_train: pd.DataFrame) -> dict:
    """What the Streamlit form needs: column order, types and training ranges."""
    schema = {"feature_order": spec.feature_columns, "features": {}}
    for col in spec.numeric + spec.zero_as_missing:
        s = X_train[col]
        schema["features"][col] = {
            "type": "numeric",
            "zero_means_missing": col in spec.zero_as_missing,
            "train_min": float(np.nanmin(s)),
            "train_max": float(np.nanmax(s)),
            "train_median": float(np.nanmedian(s)),
        }
    for col in spec.categorical:
        schema["features"][col] = {
            "type": "categorical",
            "categories": sorted(map(str, X_train[col].dropna().unique())),
        }
    return schema


def _save_global_shap(
    spec: TaskSpec,
    pipe: Pipeline,
    background: pd.DataFrame,
    X_eval: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path | None = None,
) -> dict:
    """Compute bounded global SHAP explanations on raw features and save plots + summary."""
    cols = spec.feature_columns
    bg = background[cols].copy()
    eval_df = X_eval[cols].sample(min(100, len(X_eval)), random_state=RANDOM_STATE).copy()
    dtypes = bg.dtypes.to_dict()

    codes: dict[str, list[str]] = {}
    for c in cols:
        if not pd.api.types.is_numeric_dtype(bg[c]):
            vals = list(dict.fromkeys([*bg[c].dropna().astype(str), *eval_df[c].dropna().astype(str)]))
            codes[c] = vals

    def encode(df_in: pd.DataFrame) -> np.ndarray:
        tmp = df_in.copy()
        for c, vals in codes.items():
            tmp[c] = tmp[c].astype(str).map({v: i for i, v in enumerate(vals)})
        return tmp.to_numpy(dtype=float)

    def f(data: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(data, columns=cols)
        for c, vals in codes.items():
            frame[c] = [vals[int(round(i))] for i in frame[c]]
        return pipe.predict_proba(frame.astype(dtypes))[:, 1]

    masker = shap.maskers.Independent(encode(bg), max_samples=len(bg))
    explainer = shap.Explainer(f, masker, feature_names=cols, algorithm="permutation")
    exp = explainer(encode(eval_df), max_evals=max(2 * len(cols) + 1, 500))

    mean_abs = np.abs(exp.values).mean(axis=0)
    importance = sorted(
        [{"feature": c, "mean_abs_shap": float(v)} for c, v in zip(cols, mean_abs)],
        key=lambda r: r["mean_abs_shap"],
        reverse=True,
    )
    summary = {
        "task": spec.name,
        "samples_explained": int(len(eval_df)),
        "background_samples": int(len(bg)),
        "base_value": float(np.mean(exp.base_values)),
        "feature_importance": importance,
    }
    (out_dir / "shap_global_importance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Bar plot
    plt.close("all")
    shap.plots.bar(exp, max_display=len(cols), show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, max(3.5, 0.35 * len(cols) + 1.2))
    fig.tight_layout()
    fig.savefig(out_dir / "shap_global_bar.png", dpi=150)
    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / f"{spec.name}_shap_global_bar.png", dpi=150)
    plt.close("all")

    # Beeswarm plot
    shap.plots.beeswarm(exp, max_display=len(cols), show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, max(3.5, 0.35 * len(cols) + 1.2))
    fig.tight_layout()
    fig.savefig(out_dir / "shap_global_beeswarm.png", dpi=150)
    if fig_dir is not None:
        fig.savefig(fig_dir / f"{spec.name}_shap_global_beeswarm.png", dpi=150)
    plt.close("all")
    return summary


def run_training(
    spec: TaskSpec,
    df: pd.DataFrame,
    target_col: str,
    data_path: Path,
    out_dir: Path,
    fig_dir: Path | None = None,
    tune: bool = True,
) -> dict:
    """Train, compare, evaluate and save one disease task.

    With ``tune=True`` (default) each candidate is a grid search and its CV
    scores are nested-CV estimates; ``tune=False`` reproduces the fixed baseline.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {spec.name} ===")

    missing_cols = [c for c in spec.feature_columns + [target_col] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in {data_path}: {missing_cols}. Found: {list(df.columns)}")

    df = df[spec.feature_columns + [target_col]].copy()
    rows_loaded = len(df)
    # GUESS: drop exact duplicate rows before splitting, so the same record
    # cannot sit in both train and test. The lung survey file has many.
    df = df.drop_duplicates()
    duplicates_dropped = rows_loaded - len(df)
    df = df.dropna(subset=[target_col])

    X = df[spec.feature_columns]
    y = df[target_col].astype(int)
    class_counts = y.value_counts().sort_index().to_dict()
    print(f"Rows: {len(df)} (dropped {duplicates_dropped} duplicates). Class counts: {class_counts}")
    print("Missing values per column:", {c: int(v) for c, v in X.isna().sum().items() if v})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Proposal: five folds "where class counts permit".
    n_folds = min(N_FOLDS, int(y_train.value_counts().min()))
    if n_folds < N_FOLDS:
        print(f"WARNING: minority class too small for {N_FOLDS} folds; using {n_folds}.")
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

    cv_summary: dict[str, dict[str, float]] = {}
    cv_rows = []
    fold_best_params: dict[str, list[dict]] = {}
    for model_name, pipe in build_candidates(spec).items():
        est = build_search(model_name, pipe, cv) if tune else pipe
        # With tune=True this is nested CV: the search (inner CV) is re-run on
        # each outer training fold, and the outer fold only scores the result.
        res = cross_validate(est, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=None,
                             return_estimator=tune)
        if tune:
            fold_best_params[model_name] = [_jsonable(e.best_params_) for e in res["estimator"]]
        summary = {}
        for metric in CV_SCORING:
            scores = res[f"test_{metric}"]
            summary[f"{metric}_mean"] = float(np.mean(scores))
            summary[f"{metric}_std"] = float(np.std(scores))
            for fold, s in enumerate(scores, 1):
                cv_rows.append({"model": model_name, "fold": fold, "metric": metric, "score": float(s)})
        cv_summary[model_name] = summary
        print(f"  {model_name:20s} " + "  ".join(
            f"{m}={summary[m + '_mean']:.3f}±{summary[m + '_std']:.3f}" for m in CV_SCORING
        ))

    chosen, reason = _choose(cv_summary)
    print(f"Chosen: {chosen} ({reason})")

    best_params: dict | None = None
    inner_cv_best_score: float | None = None
    if tune:
        search = build_search(chosen, build_candidates(spec)[chosen], cv)
        search.fit(X_train, y_train)
        final = search.best_estimator_
        best_params = _jsonable(search.best_params_)
        inner_cv_best_score = float(search.best_score_)
        print(f"Best params for {chosen}: {best_params} (CV {SEARCH_SCORING} on full train = {inner_cv_best_score:.3f})")
    else:
        final = build_candidates(spec)[chosen]
        final.fit(X_train, y_train)
    y_pred = final.predict(X_test)
    y_prob = final.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": cm.tolist(),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        },
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    print("Held-out test: " + "  ".join(
        f"{k}={test_metrics[k]:.3f}" for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    ))
    print(f"Confusion matrix [[TN FP] [FN TP]]: {cm.tolist()}")

    # ---- save everything ----
    joblib.dump(final, out_dir / "pipeline.joblib")
    pd.DataFrame(cv_rows).to_csv(out_dir / "cv_scores.csv", index=False)

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay(cm, display_labels=["0 (no)", "1 (yes)"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{spec.name}: {chosen}\nheld-out test set")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    if fig_dir is not None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / f"{spec.name}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Raw (unprocessed) training rows for the SHAP step's background data.
    background = X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE)
    background.to_csv(out_dir / "shap_background.csv", index=False)
    with open(out_dir / "feature_schema.json", "w") as f:
        json.dump(_feature_schema(spec, X_train), f, indent=2)

    global_shap = _save_global_shap(spec, final, background, X_test, out_dir, fig_dir=fig_dir)

    report = {
        "task": spec.name,
        "target": target_col,
        "target_meaning": spec.target_meaning,
        "feature_order": spec.feature_columns,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "path": str(data_path),
            "sha256": _sha256(data_path),
            "rows_loaded": rows_loaded,
            "duplicates_dropped": duplicates_dropped,
            "rows_used": len(df),
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
        "settings": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv_folds": n_folds,
            "class_weight": spec.class_weight,
            "selection_metric": SELECTION_METRIC,
            "tie_break_metric": TIE_BREAK_METRIC,
            "logistic_regression_scaled": True,
            "random_forest_scaled": False,
            "hyperparameter_search": {
                "enabled": tune,
                "method": "GridSearchCV inside nested stratified CV (outer and inner use the same fold settings)" if tune else None,
                "scoring": SEARCH_SCORING if tune else None,
                "param_grids": {m: {k.removeprefix("model__"): v for k, v in g.items()} for m, g in PARAM_GRIDS.items()} if tune else None,
                "outer_fold_best_params": fold_best_params if tune else None,
            },
        },
        "cv_summary": cv_summary,
        "chosen_model": chosen,
        "selection_reason": reason,
        "best_params": best_params,
        "chosen_inner_cv_best_score": inner_cv_best_score,
        "test_metrics": test_metrics,
        "global_shap_summary": {
            "samples_explained": global_shap["samples_explained"],
            "top_features": global_shap["feature_importance"][:5],
        },
        "notes": spec.notes,
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "shap": shap.__version__,
            "joblib": joblib.__version__,
        },
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved to {out_dir}/")
    return report
