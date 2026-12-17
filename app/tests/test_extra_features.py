"""Tests for counterfactual explanations, sample records, batch CSV scoring and the dataset explorer."""
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from core import auth, db
from core.batch import BatchError, column_guide, read_csv, score_frame, template_csv
from core.counterfactual import FIXED_INPUTS, counterfactuals, single_frame, summary_text
from core.models import predict
from core.samples import SAMPLE_LABELS, sample_records
from core.schemas import TASKS, validate_inputs

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "extra_test.db"
    monkeypatch.setenv("XAI_CDS_DB", str(path))
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    yield path


def _defaults(task_key):
    return {f.name: f.default for f in TASKS[task_key].features}


# ---- Counterfactuals ---------------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_counterfactual_single_changes_really_flip_the_label(task_key):
    res = counterfactuals(task_key, _defaults(task_key), threshold=0.5)
    assert res["target_label"] == 1 - res["base_label"]
    for c in res["single"]:
        assert c.feature not in FIXED_INPUTS[task_key]
        changed = {**_defaults(task_key), c.feature: c.new}
        p, _ = predict(task_key, changed)  # the suggested record is valid and really flips
        assert int(p >= 0.5) == res["target_label"]
        assert abs(p - c.proba) < 1e-9
    costs = [c.cost for c in res["single"]]
    assert costs == sorted(costs)
    assert summary_text(task_key, res).startswith("The model currently gives")
    assert list(single_frame(task_key, res).columns) == ["Input", "Current", "Would need", "Change", "New score"]


@pytest.mark.parametrize("task_key", list(TASKS))
def test_counterfactual_path_moves_towards_target(task_key):
    res = counterfactuals(task_key, _defaults(task_key), threshold=0.5)
    p = res["base_proba"]
    for c in res["path"]:
        assert (c.proba > p) if res["target_label"] == 1 else (c.proba < p)
        p = c.proba
    assert len({c.feature for c in res["path"]}) == len(res["path"])


def test_counterfactual_never_suggests_not_measured_zero():
    res = counterfactuals("diabetes", {**_defaults("diabetes"), "Glucose": 180}, threshold=0.5)
    for c in [*res["single"], *res["path"]]:
        if c.feature in {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}:
            assert float(c.new) > 0


def test_counterfactual_include_fixed_searches_more_inputs():
    a = counterfactuals("heart", _defaults("heart"))
    b = counterfactuals("heart", _defaults("heart"), include_fixed=True)
    assert b["searched"] == len(TASKS["heart"].features) > a["searched"]
    assert b["excluded"] == []


# ---- Sample records --------------------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_sample_records_are_valid_and_match_their_kind(task_key):
    samples = sample_records(task_key, 0.5)
    assert set(samples) == set(SAMPLE_LABELS)
    for kind, s in samples.items():
        assert validate_inputs(task_key, s["inputs"]) == s["inputs"]
        p, _ = predict(task_key, s["inputs"])
        assert abs(p - s["score"]) < 1e-9
        if kind == "positive":
            assert s["label"] == 1 and p >= 0.5
        if kind == "negative":
            assert s["label"] == 0 and p < 0.5


def test_sample_records_unknown_task():
    with pytest.raises(ValueError):
        sample_records("kidney", 0.5)


# ---- Batch scoring -----------------------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_batch_template_round_trip(task_key):
    out = score_frame(task_key, read_csv(template_csv(task_key).encode()))
    assert list(out["Status"]) == ["Scored"]
    p, _ = predict(task_key, _defaults(task_key))
    assert abs(out.loc[0, "Model score"] - p) < 1e-9
    assert len(column_guide(task_key)) == len(TASKS[task_key].features)


def test_batch_reports_bad_rows_without_failing_the_file():
    good = _defaults("heart")
    rows = [good, {**good, "age": 500}, {**good, "cp": 9}, {**good, "chol": ""}, {**good, "thalach": "abc"}]
    csv = pd.DataFrame(rows).to_csv(index=False).encode()
    out = score_frame("heart", read_csv(csv))
    assert list(out["Status"]) == ["Scored", "Error", "Error", "Error", "Error"]
    assert out.loc[1:, "Problem"].str.len().gt(0).all()
    assert out.loc[1:, "Model score"].isna().all()


def test_batch_rejects_missing_columns_and_bad_files():
    with pytest.raises(BatchError, match="Missing columns"):
        score_frame("diabetes", read_csv(b"Glucose,BMI\n100,30\n"))
    with pytest.raises(BatchError, match="no data rows"):
        read_csv(b"Glucose,BMI\n")
    with pytest.raises(BatchError, match="limit"):
        read_csv(("a\n" + "1\n" * 1001).encode())


def test_batch_columns_are_case_insensitive_and_extras_ignored():
    df = pd.DataFrame([_defaults("lung")])
    df.columns = [c.lower() for c in df.columns]
    df["notes"] = "x"
    out = score_frame("lung", read_csv(df.to_csv(index=False).encode()))
    assert out.loc[0, "Status"] == "Scored"
    assert out.attrs["ignored_columns"] == ["notes"]


# ---- Pages through AppTest -------------------------------------------------------------

def _signed_in_app(username):
    from streamlit.testing.v1 import AppTest

    auth.register(username, "password123")
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input[0].input(username)
    at.text_input[1].input("password123")
    at.button[0].click().run()
    return at


def test_preset_fills_form_and_prediction_uses_it():
    at = _signed_in_app("preset_user")
    at.switch_page("views/heart.py").run()
    next(b for b in at.button if b.label == "Typical positive record").click().run()
    assert not at.exception
    assert not any("Session State" in w.value for w in at.warning)
    expected = sample_records("heart", 0.5)["positive"]["inputs"]
    assert at.session_state["heart_age"] == expected["age"]
    next(b for b in at.button if b.label == "Run prediction").click().run()
    assert not at.exception
    saved = db.list_predictions(at.session_state["user"]["id"])[0]
    assert abs(saved["probability"] - sample_records("heart", 0.5)["positive"]["score"]) < 1e-9
    assert any(t.label == "What would flip it?" for t in at.tabs)
    next(b for b in at.button if b.label == "Reset to defaults").click().run()
    assert at.session_state["heart_age"] == TASKS["heart"].feature("age").default


def test_batch_demo_and_explorer_pages_render():
    at = _signed_in_app("batch_user")
    at.switch_page("views/batch.py").run()
    assert not at.exception
    at.radio[0].set_value("Use held-out test records (demo)").run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Rows with problems").value == "0"
    assert any(m.label == "Agreement with recorded labels" for m in at.metric)

    at.switch_page("views/datasets.py").run()
    assert not at.exception
    for task_key in TASKS:
        at.segmented_control[0].set_value(task_key).run()
        assert not at.exception
        for name in TASKS[task_key].feature_names[:4]:
            at.selectbox[0].set_value(name).run()
            assert not at.exception, (task_key, name)


# ---- PDF report with a counterfactual section -------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
@pytest.mark.parametrize("kind", list(SAMPLE_LABELS))
def test_pdf_includes_counterfactual_for_every_sample(task_key, kind):
    from core.explain import explain
    from core.report import build_pdf

    inputs = sample_records(task_key, 0.5)[kind]["inputs"]
    p, label = predict(task_key, inputs)
    cf = counterfactuals(task_key, inputs, threshold=0.5)
    data = build_pdf(task_key, inputs, p, label, 0.5, explain(task_key, inputs), model_name="test", counterfactual=cf)
    assert data[:4] == b"%PDF" and len(data) > 5000
