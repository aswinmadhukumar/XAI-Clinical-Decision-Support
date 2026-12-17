"""Tests for LIME explanations, PDF reports, what-if analysis, and the
threshold & calibration page (configurable decision threshold)."""
import json
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pytest

from core import auth, db
from core.schemas import TASKS

APP = str(Path(__file__).resolve().parent.parent / "app.py")
MODELS = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "new_features.db"
    monkeypatch.setenv("XAI_CDS_DB", str(path))
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.delenv("XAI_ADMIN_BOOTSTRAP_SECRET", raising=False)
    db.init_db()
    yield path


def _defaults(task_key):
    return {f.name: f.default for f in TASKS[task_key].features}


def _user(uid):
    row = db.get_user_by_id(uid)
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


# ---- LIME ------------------------------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_lime_covers_every_feature_and_is_reproducible(task_key):
    from core.lime_explain import explain_lime

    a = explain_lime(task_key, _defaults(task_key))
    b = explain_lime(task_key, _defaults(task_key))
    assert sorted(a["frame"]["feature"]) == sorted(TASKS[task_key].feature_names)
    assert np.allclose(a["frame"]["lime"], b["frame"]["lime"])  # seeded
    assert a["frame"]["lime"].abs().is_monotonic_decreasing
    assert -1 <= a["score"] <= 1
    # Readable rules use form labels, not raw column names like "thal=Normal".
    for name, cond in zip(a["frame"]["feature"], a["frame"]["condition"]):
        label = TASKS[task_key].feature(name).label.split(" (")[0]
        assert label in cond


@pytest.mark.parametrize("task_key", list(TASKS))
def test_shap_lime_comparison_and_summary(task_key):
    import altair as alt

    from core.explain import explain
    from core.lime_explain import agreement_summary, comparison_chart, comparison_frame, explain_lime, rank_correlation

    inputs = _defaults(task_key)
    exp, lime_res = explain(task_key, inputs), explain_lime(task_key, inputs)
    cmp = comparison_frame(task_key, exp, lime_res)
    assert len(cmp) == len(TASKS[task_key].features)
    assert set(cmp["agreement"]) <= {"Same direction", "Opposite direction", "Only one method", "Both negligible"}
    assert cmp["shap_share"].abs().sum() == pytest.approx(1.0)
    assert cmp["lime_share"].abs().sum() == pytest.approx(1.0)
    rho = rank_correlation(cmp)
    assert -1 <= rho <= 1
    text = agreement_summary(task_key, cmp, lime_res)
    assert "SHAP" in text and "LIME" in text
    assert ("agree" in text) or ("different" in text)
    assert isinstance(comparison_chart(cmp), alt.TopLevelMixin)


def test_agreement_summary_flags_opposite_directions():
    import pandas as pd

    from core.lime_explain import agreement_summary

    cmp = pd.DataFrame({
        "feature": ["Glucose", "BMI", "Age"],
        "label": ["Plasma glucose = 150 mg/dL", "Body mass index = 30 kg/m²", "Age = 50 years"],
        "shap": [0.2, 0.05, -0.03], "lime": [0.15, -0.04, -0.02],
        "shap_rank": [1, 2, 3], "lime_rank": [1, 2, 3],
        "agreement": ["Same direction", "Opposite direction", "Same direction"],
    })
    text = agreement_summary("diabetes", cmp, {"score": 0.8})
    assert "disagree on direction" in text and "Body mass index" in text


# ---- PDF report --------------------------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_pdf_report_builds(task_key):
    from core.explain import explain
    from core.models import predict
    from core.report import build_pdf

    inputs = _defaults(task_key)
    proba, predicted = predict(task_key, inputs)
    data = build_pdf(task_key, inputs, proba, predicted, 0.5, explain(task_key, inputs), "Test model",
                     record_id=7, username="tester")
    assert data[:5] == b"%PDF-"
    assert data.rstrip().endswith(b"%%EOF")
    assert data.count(b"/Type /Page") >= 2  # pages object + at least one page
    assert len(data) > 10_000  # includes the embedded SHAP chart


def test_pdf_text_is_latin1_safe():
    from core.report import _t, risk_band

    assert _t("score ≥ 50% — “ok” ✓") == 'score >= 50% - "ok" '
    assert _t("kg/m²") == "kg/m²"
    assert (risk_band(0.1), risk_band(0.5), risk_band(0.9)) == ("Low", "Intermediate", "High")


# ---- Held-out evaluation and threshold metrics ---------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_held_out_split_reproduces_saved_test_metrics(task_key):
    from core.evaluation import held_out_scores, metrics_at, roc_frame

    report = json.loads((MODELS / task_key / "metrics.json").read_text(encoding="utf-8"))
    saved = report["test_metrics"]
    s = held_out_scores(task_key)
    assert s["matches_saved"]
    assert s["n"] == report["dataset"]["test_rows"]
    m = metrics_at(s["y"], s["proba"], 0.5)
    assert m["matrix"] == saved["confusion_matrix"]["matrix"]
    for k in ("accuracy", "precision", "recall", "specificity", "f1"):
        assert m[k] == pytest.approx(saved[k])
    assert roc_frame(s["y"], s["proba"])[1] == pytest.approx(saved["roc_auc"])


def test_metrics_at_threshold_extremes_and_curves():
    from core.evaluation import calibration_frame, metrics_at, pr_frame, threshold_sweep

    y = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 0])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.2, 0.6, 0.7, 0.55, 0.05])
    low, high = metrics_at(y, p, 0.0), metrics_at(y, p, 1.0)
    assert low["recall"] == 1.0 and low["fn"] == 0
    assert high["tp"] == 0 and high["specificity"] == 1.0 and high["f1"] == 0.0
    m = metrics_at(y, p, 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (4, 1, 1, 4)
    sweep = threshold_sweep(y, p)
    assert sweep["recall"].is_monotonic_decreasing
    pr, ap = pr_frame(y, p)
    assert 0 < ap <= 1 and len(pr) > 2
    cal, brier = calibration_frame(y, p, n_bins=2)
    assert len(cal) == 2 and 0 <= brier <= 1


def test_missing_dataset_gives_safe_error(monkeypatch, tmp_path):
    from core import evaluation

    monkeypatch.setattr(evaluation, "DATASETS_DIR", tmp_path)
    with pytest.raises(evaluation.EvaluationUnavailable, match="Dataset file not found"):
        evaluation.held_out_split("heart")


# ---- Configurable threshold ------------------------------------------------------------

def test_threshold_defaults_to_half_and_admin_can_change_it():
    from core.models import get_threshold, predict

    admin = _user(auth.register("thr_admin", "password123"))
    db.set_role(admin["id"], "admin")
    admin = _user(admin["id"])
    plain = _user(auth.register("thr_user", "password123"))

    for key in TASKS:
        assert get_threshold(key) == 0.5

    inputs = _defaults("heart")
    proba, label = predict("heart", inputs)
    assert label == int(proba >= 0.5)

    with pytest.raises(PermissionError):
        auth.admin_set_threshold(plain, "heart", 0.3)
    with pytest.raises(ValueError):
        auth.admin_set_threshold(admin, "heart", 0.99)
    with pytest.raises(ValueError):
        auth.admin_set_threshold(admin, "nope", 0.3)

    new_t = round(max(min(proba - 0.05, 0.95), 0.05), 2)  # just under this record's score
    auth.admin_set_threshold(admin, "heart", new_t)
    assert get_threshold("heart") == new_t
    assert get_threshold("diabetes") == 0.5  # per module
    assert predict("heart", inputs)[1] == 1
    logs = db.list_audit_logs()
    assert logs[0]["action"] == "set_threshold" and json.loads(logs[0]["metadata_json"])["new"] == new_t

    auth.admin_set_threshold(admin, "heart", 0.5)
    assert get_threshold("heart") == 0.5
    assert db.get_setting("threshold:heart") is None


def test_corrupt_threshold_setting_falls_back_to_default():
    from core.models import get_threshold

    db.set_setting("threshold:lung", "abc")
    assert get_threshold("lung") == 0.5
    db.set_setting("threshold:lung", "0.99")
    assert get_threshold("lung") == 0.5


def test_prediction_records_store_threshold_and_old_db_is_migrated(tmp_path, monkeypatch):
    uid = auth.register("thr_store", "password123")
    pid = db.save_prediction(uid, "lung", 0.7, 1, "LR", False, threshold=0.6)
    assert db.get_prediction(pid, uid)["threshold"] == 0.6

    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.executescript(
        """CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, password_hash TEXT, role TEXT,
                                is_active INTEGER DEFAULT 1, created_at TEXT);
           CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, task TEXT,
               inputs_json TEXT, inputs_consented INTEGER NOT NULL DEFAULT 0, probability REAL, predicted INTEGER,
               model_name TEXT, is_placeholder INTEGER, created_at TEXT);
           INSERT INTO users VALUES (1, 'old', 'x', 'user', 1, '2026-01-01');
           INSERT INTO predictions (user_id, task, probability, predicted, model_name, is_placeholder, created_at)
               VALUES (1, 'heart', 0.4, 0, 'LR', 0, '2026-01-01');"""
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(db, "DB_PATH", old)
    db.init_db()
    row = db.list_predictions(1)[0]
    assert row["threshold"] is None and row["probability"] == 0.4


# ---- What-if helpers ----------------------------------------------------------------------

def test_changed_inputs_and_whatif_chart():
    import altair as alt

    from core.explain import explain
    from core.ui import changed_inputs, whatif_shap_chart

    a = _defaults("heart")
    b = {**a, "chol": 300, "cp": 1}
    diff = changed_inputs("heart", a, b)
    assert set(diff["Input"]) == {"Serum cholesterol (mg/dL)", "Chest pain type"}
    assert diff.loc[diff["Input"] == "Chest pain type", "What-if"].item() == "Typical angina"
    assert changed_inputs("heart", a, dict(a)).empty
    assert isinstance(whatif_shap_chart("heart", explain("heart", a), explain("heart", b)), alt.TopLevelMixin)


# ---- Pages (AppTest) ------------------------------------------------------------------------

def _signed_in_app(username, role="user"):
    from streamlit.testing.v1 import AppTest

    uid = auth.register(username, "password123")
    if role == "admin":
        db.set_role(uid, "admin")
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.text_input[0].input(username)
    at.text_input[1].input("password123")
    at.button[0].click().run()
    assert at.session_state["user"]["username"] == username
    return at


def _downloads(at):
    return [e for e in at.get("download_button") if e.label == "Download PDF report"]


def test_prediction_page_has_lime_compare_pdf_and_whatif():
    at = _signed_in_app("feat_user")
    at.switch_page("views/heart.py").run()
    next(b for b in at.button if b.label == "Run prediction").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs][:3] == ["SHAP", "LIME", "Compare SHAP vs LIME"]
    assert any(s.value == "What-if analysis" for s in at.subheader)
    assert len(_downloads(at)) == 1
    saved = db.list_predictions(at.session_state["user"]["id"])[0]
    assert saved["threshold"] == 0.5

    original = next(m for m in at.metric if m.label == "Original score").value
    assert next(m for m in at.metric if m.label == "What-if score").value == original
    chol = next(s for s in at.slider if s.label == "Serum cholesterol (mg/dL)")
    chol.set_value(560).run()
    assert not at.exception
    cp = next(s for s in at.selectbox if s.label == "Chest pain type" and s.key and s.key.startswith("whatif_"))
    cp.set_value(1).run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "What-if score").value != original
    # What-if runs are not saved.
    assert len(db.list_predictions(at.session_state["user"]["id"])) == 1


def test_history_record_with_inputs_offers_pdf():
    at = _signed_in_app("hist_pdf")
    at.switch_page("views/lung.py").run()
    at.checkbox(key="lung_consent_store").check()
    next(b for b in at.button if b.label == "Run prediction").click().run()
    at.switch_page("views/history.py").run()
    assert not at.exception
    btn = next(b for b in at.button if b.label == "Create PDF report")
    assert not btn.disabled
    btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(_downloads(at)) == 1


def test_history_record_without_inputs_disables_pdf():
    at = _signed_in_app("hist_nopdf")
    at.switch_page("views/lung.py").run()
    next(b for b in at.button if b.label == "Run prediction").click().run()
    at.switch_page("views/history.py").run()
    assert next(b for b in at.button if b.label == "Create PDF report").disabled


def test_threshold_page_for_user_and_admin():
    from core.models import get_threshold

    at = _signed_in_app("thr_page_user")
    at.switch_page("views/thresholds.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert {"Precision", "Recall (sensitivity)", "F1-score"} <= {m.label for m in at.metric}
    assert not any(b.label.startswith("Use ") for b in at.button)

    at = _signed_in_app("thr_page_admin", role="admin")
    at.switch_page("views/thresholds.py").run()
    assert not at.exception
    at.slider(key="thr_heart").set_value(0.35).run()
    assert not at.exception
    next(b for b in at.button if b.key == "apply_heart").click().run()
    assert not at.exception
    assert get_threshold("heart") == 0.35

    at.switch_page("views/heart.py").run()
    next(b for b in at.button if b.label == "Run prediction").click().run()
    assert db.list_predictions(at.session_state["user"]["id"])[0]["threshold"] == 0.35

    at.switch_page("views/thresholds.py").run()
    next(b for b in at.button if b.key == "reset_heart").click().run()
    assert get_threshold("heart") == 0.5
