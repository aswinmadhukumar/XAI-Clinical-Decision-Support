"""Unit tests for leakage-free preprocessing and training pipelines."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

TRAINING_DIR = Path(__file__).resolve().parent.parent.parent / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from common import PARAM_GRIDS, TaskSpec, build_candidates, run_training  # noqa: E402


def test_random_forest_does_not_scale_while_logistic_regression_does():
    spec = TaskSpec(name="test", target_meaning="y=1", numeric=["a"], zero_as_missing=["b"], categorical=["c"])
    cands = build_candidates(spec)
    lr_prep = cands["logistic_regression"].named_steps["preprocess"]
    rf_prep = cands["random_forest"].named_steps["preprocess"]

    lr_num_steps = [name for name, _ in lr_prep.transformers[0][1].steps]
    rf_num_steps = [name for name, _ in rf_prep.transformers[0][1].steps]
    assert "scale" in lr_num_steps
    assert "scale" not in rf_num_steps


def test_run_training_deduplicates_imputes_and_saves_artifacts():
    rng = np.random.default_rng(7)
    n = 60
    df = pd.DataFrame({
        "num1": rng.normal(50, 10, size=n),
        "zero_col": np.where(rng.random(n) < 0.2, 0.0, rng.normal(100, 15, size=n)),
        "cat1": rng.choice(["M", "F"], size=n),
    })
    df["target"] = (df["num1"] > 50).astype(int)
    # Inject exact duplicate rows to verify deduplication prior to split
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)

    tmp = Path(tempfile.mkdtemp())
    data_csv = tmp / "sample.csv"
    df.to_csv(data_csv, index=False)
    out_dir = tmp / "out"

    spec = TaskSpec(
        name="synthetic_unit",
        target_meaning="target == 1",
        numeric=["num1"],
        zero_as_missing=["zero_col"],
        categorical=["cat1"],
    )
    report = run_training(spec, df, "target", data_csv, out_dir)

    assert report["dataset"]["rows_loaded"] == n + 5
    assert report["dataset"]["duplicates_dropped"] == 5
    assert report["dataset"]["rows_used"] == n
    assert "specificity" in report["test_metrics"]
    for fname in (
        "pipeline.joblib",
        "metrics.json",
        "cv_scores.csv",
        "confusion_matrix.png",
        "feature_schema.json",
        "shap_background.csv",
        "shap_global_importance.json",
        "shap_global_bar.png",
        "shap_global_beeswarm.png",
    ):
        assert (out_dir / fname).exists(), f"Missing output artifact: {fname}"

    schema = json.loads((out_dir / "feature_schema.json").read_text(encoding="utf-8"))
    assert schema["feature_order"] == ["num1", "zero_col", "cat1"]

    # Tuning: the chosen model's best params come from the grid, and each of the
    # outer folds of the nested CV recorded its own search result.
    search = report["settings"]["hyperparameter_search"]
    assert search["enabled"] is True
    grid = PARAM_GRIDS[report["chosen_model"]]
    for k, v in report["best_params"].items():
        assert v in grid[f"model__{k}"]
    for model_name, folds in search["outer_fold_best_params"].items():
        assert len(folds) == report["settings"]["cv_folds"]


def test_param_grids_contain_the_fixed_baseline_settings():
    spec = TaskSpec(name="test", target_meaning="y=1", numeric=["a"])
    for name, pipe in build_candidates(spec).items():
        base = pipe.get_params()
        for key, values in PARAM_GRIDS[name].items():
            assert base[key] in values, f"{name}: baseline {key}={base[key]} not in grid"
