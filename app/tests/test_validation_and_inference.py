"""Unit & integration tests for schema validation, model loading, inference, and SHAP."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import pytest

from core.explain import contribution_table, explain, waterfall_figure
from core.models import ModelArtifactError, load_bundle, predict
from core.schemas import TASKS, validate_inputs


def _default_inputs(task_key: str) -> dict:
    return {f.name: f.default for f in TASKS[task_key].features}


@pytest.mark.parametrize("task_key", ["diabetes", "heart", "lung"])
def test_real_models_loaded_and_predict_valid_outputs(task_key):
    bundle = load_bundle(task_key)
    assert bundle is not None
    assert bundle["meta"]["is_placeholder"] is False
    assert bundle["meta"]["global_importance"] is not None

    proba, label = predict(task_key, _default_inputs(task_key))
    assert 0.0 <= proba <= 1.0
    assert label in (0, 1)


@pytest.mark.parametrize("task_key", ["diabetes", "heart", "lung"])
def test_local_shap_explanation_matches_task_features(task_key):
    inputs = _default_inputs(task_key)
    exp = explain(task_key, inputs)
    assert list(exp.feature_names) == TASKS[task_key].feature_names
    assert len(exp.values) == len(TASKS[task_key].features)

    table = contribution_table(task_key, exp)
    assert len(table) == len(TASKS[task_key].features)
    assert set(table["Effect"]).issubset({"raises", "lowers", "none"})

    fig = waterfall_figure(task_key, exp)
    assert fig is not None


def test_validate_inputs_rejects_invalid_and_extreme_values():
    valid = _default_inputs("diabetes")
    assert validate_inputs("diabetes", valid)["Glucose"] == 110

    # Missing field
    bad = dict(valid)
    bad.pop("Glucose")
    with pytest.raises(ValueError, match="Missing"):
        validate_inputs("diabetes", bad)

    # Extra field
    bad = dict(valid, extra_col=1)
    with pytest.raises(ValueError, match="Unexpected"):
        validate_inputs("diabetes", bad)

    # NaN and infinity
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad = dict(valid, BMI=bad_val)
        with pytest.raises(ValueError, match="NaN or infinity"):
            validate_inputs("diabetes", bad)

    # Boolean masquerading as int
    bad = dict(valid, Age=True)
    with pytest.raises(ValueError):
        validate_inputs("diabetes", bad)

    # Out of range
    bad = dict(valid, Age=250)
    with pytest.raises(ValueError, match="at most"):
        validate_inputs("diabetes", bad)

    # Decimal for integer field
    bad = dict(valid, Pregnancies=1.5)
    with pytest.raises(ValueError, match="whole number"):
        validate_inputs("diabetes", bad)

    # Invalid select category
    heart_bad = dict(_default_inputs("heart"), cp=99)
    with pytest.raises(ValueError, match="Invalid selection"):
        validate_inputs("heart", heart_bad)

    lung_bad = dict(_default_inputs("lung"), GENDER="X")
    with pytest.raises(ValueError, match="Invalid selection"):
        validate_inputs("lung", lung_bad)


def test_missing_or_mismatched_model_artifact_raises_safe_error(monkeypatch):
    tmp = Path(tempfile.mkdtemp())
    src = Path(__file__).resolve().parent.parent / "models" / "diabetes"
    dst = tmp / "diabetes"
    shutil.copytree(src, dst)

    # Corrupt feature_order in feature_schema.json
    schema_path = dst / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["feature_order"] = ["WrongColumn"]
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    import core.models
    core.models._load.clear()
    monkeypatch.setattr(core.models, "MODELS_DIR", tmp)

    with pytest.raises(ModelArtifactError, match="schema mismatch"):
        core.models.load_bundle("diabetes")

    # Missing model directory returns None safely
    assert core.models.load_bundle("heart") is None
    with pytest.raises(ModelArtifactError, match="unavailable"):
        core.models.predict("heart", _default_inputs("heart"))
