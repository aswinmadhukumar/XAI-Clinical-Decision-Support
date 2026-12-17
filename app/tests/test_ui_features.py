"""Tests for the UI layer: explanation summaries, charts, evaluation views, admin
record management, password change, and every page rendering through AppTest."""
import json
import tempfile
from pathlib import Path

import pytest

from core import auth, db
from core.schemas import TASKS

APP = str(Path(__file__).resolve().parent.parent / "app.py")
ALL_PAGES = [
    "views/dashboard.py", "views/diabetes.py", "views/heart.py", "views/lung.py", "views/batch.py", "views/datasets.py",
    "views/explanation.py", "views/history.py", "views/performance.py", "views/thresholds.py", "views/about.py",
    "views/account.py", "views/admin.py",
]


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "ui_test.db"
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


# ---- Schemas -----------------------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_form_groups_cover_every_feature_once(task_key):
    names = [f.name for _, feats in TASKS[task_key].form_groups() for f in feats]
    assert sorted(names) == sorted(TASKS[task_key].feature_names)
    assert len(names) == len(set(names))


@pytest.mark.parametrize("task_key", list(TASKS))
def test_numeric_inputs_have_help_text(task_key):
    for f in TASKS[task_key].features:
        if f.kind == "number":
            assert f.help, f"{task_key}.{f.name} has no help text"


# ---- Explanation helpers -----------------------------------------------------

@pytest.mark.parametrize("task_key", list(TASKS))
def test_plain_language_summary_and_chart(task_key):
    import altair as alt

    from core.explain import contribution_frame, explain, plain_language_summary, shap_bar_chart
    from core.models import predict

    inputs = _defaults(task_key)
    proba, predicted = predict(task_key, inputs)
    exp = explain(task_key, inputs)

    frame = contribution_frame(task_key, exp)
    assert len(frame) == len(TASKS[task_key].features)
    assert list(frame["shap"].abs()) == sorted(frame["shap"].abs(), reverse=True)

    text = plain_language_summary(task_key, exp, proba)
    assert f"{proba:.0%}" in text
    assert ("positive" if predicted else "negative") in text
    assert "not medical causes" in text

    chart = shap_bar_chart(task_key, exp, max_display=5)
    assert isinstance(chart, alt.LayerChart)
    assert len(chart.to_dict()["datasets"]) >= 1


def test_summary_mentions_direction_of_large_contributions():
    import numpy as np
    import shap

    from core.explain import plain_language_summary

    names = TASKS["diabetes"].feature_names
    values = np.zeros(len(names))
    values[names.index("Glucose")] = 0.20
    values[names.index("Age")] = -0.10
    exp = shap.Explanation(values=values, base_values=0.35, feature_names=names,
                           data=np.array([_defaults("diabetes")[n] for n in names], dtype=object))
    text = plain_language_summary("diabetes", exp, 0.45)
    assert "**up** most were Plasma glucose = 110 mg/dL (+20 pts)" in text
    assert "**down** most were Age = 35 years (-10 pts)" in text
    assert "below the 50% threshold" in text


# ---- UI components -----------------------------------------------------------

def test_gauge_svg_clamps_and_labels():
    from core.ui import gauge_svg

    assert ">0%<" in gauge_svg(-1)
    assert ">100%<" in gauge_svg(2)
    assert "Low model score" in gauge_svg(0.1)
    assert "Intermediate model score" in gauge_svg(0.5)
    assert "High model score" in gauge_svg(0.9)


@pytest.mark.parametrize("task_key", list(TASKS))
def test_lr_vs_rf_comparison_built_from_metrics(task_key):
    from core.models import load_bundle
    from core.ui import (
        confusion_matrix_chart,
        cv_comparison_chart,
        cv_comparison_frame,
        cv_comparison_table,
        fold_scores_chart,
        global_importance_chart,
    )

    meta = load_bundle(task_key)["meta"]
    df = cv_comparison_frame(meta)
    assert set(df["Model"]) == {"Logistic Regression", "Random Forest"}
    assert len(df) == 12  # 6 metrics x 2 models
    table = cv_comparison_table(df, meta["chosen_model_key"])
    assert sum("chosen" in c for c in table.columns) == 1
    cv_comparison_chart(df).to_dict()

    assert meta["cv_scores"] is not None
    fold_scores_chart(meta["cv_scores"], "roc_auc").to_dict()
    confusion_matrix_chart(meta["confusion_matrix"]).to_dict()
    global_importance_chart(task_key, meta["global_importance"]["feature_importance"]).to_dict()
    assert sum(meta["class_counts"].values()) == meta["rows_used"]


# ---- Admin records and account -------------------------------------------------

def test_admin_record_management_hides_inputs_and_is_audited():
    admin_id = auth.register("boss_admin", "password123")
    db.set_role(admin_id, "admin")
    user_id = auth.register("patient_x", "password123")
    pid = db.save_prediction(user_id, "heart", 0.7, 1, "Random Forest", False,
                             inputs=_defaults("heart"), consent_store_inputs=True)

    with pytest.raises(PermissionError):
        auth.admin_list_prediction_records(_user(user_id))
    with pytest.raises(PermissionError):
        auth.admin_delete_prediction(_user(user_id), pid)

    records = auth.admin_list_prediction_records(_user(admin_id))
    assert len(records) == 1
    assert "inputs_json" not in records[0].keys()
    assert records[0]["username"] == "patient_x"

    auth.admin_delete_prediction(_user(admin_id), pid)
    assert db.list_predictions(user_id) == []
    assert db.list_audit_logs()[0]["action"] == "delete_prediction"
    with pytest.raises(ValueError):
        auth.admin_delete_prediction(_user(admin_id), pid)


def test_change_password():
    uid = auth.register("pw_user", "password123")
    me = _user(uid)
    with pytest.raises(PermissionError):
        auth.change_password(me, "wrong-password", "newpassword9", "newpassword9")
    with pytest.raises(ValueError, match="at least"):
        auth.change_password(me, "password123", "short", "short")
    with pytest.raises(ValueError, match="do not match"):
        auth.change_password(me, "password123", "newpassword9", "newpassword8")
    with pytest.raises(ValueError, match="different"):
        auth.change_password(me, "password123", "password123", "password123")
    auth.change_password(me, "password123", "newpassword9", "newpassword9")
    row = db.get_user_by_username("pw_user")
    assert auth.verify_password("newpassword9", row["password_hash"])
    assert not auth.verify_password("password123", row["password_hash"])


# ---- Whole app through AppTest -------------------------------------------------

def _signed_in_app(username="tester", role="user"):
    from streamlit.testing.v1 import AppTest

    uid = auth.register(username, "password123")
    if role == "admin":
        db.set_role(uid, "admin")
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.text_input[0].input(username)
    at.text_input[1].input("password123")
    at.button[0].click().run()
    assert at.session_state["user"]["username"] == username
    return at


def test_every_page_renders_for_admin_with_disclaimer():
    at = _signed_in_app("pages_admin", role="admin")
    for page in ALL_PAGES:
        at.switch_page(page).run()
        assert not at.exception, f"{page}: {[e.value for e in at.exception]}"
        if page not in ("views/account.py",):
            text = " ".join(w.value for w in [*at.warning, *at.error])
            assert "not a diagnostic tool" in text, page


def test_logged_out_deep_link_shows_sign_in_not_page():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page("views/heart.py").run()
    assert not at.exception
    assert "user" not in at.session_state
    assert [t.label for t in at.text_input][:2] == ["Username", "Password"]
    assert not any(b.label == "Run prediction" for b in at.button)


def test_admin_page_blocked_for_normal_user():
    at = _signed_in_app("plain_user")
    # The admin page is not even registered in a normal user's navigation.
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        at.switch_page("views/admin.py")


def test_history_filters_and_exports():
    at = _signed_in_app("hist_user")
    for page in ("views/diabetes.py", "views/heart.py"):
        at.switch_page(page).run()
        next(b for b in at.button if b.label == "Run prediction").click().run()
        assert not at.exception

    at.switch_page("views/history.py").run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Matching records").value == "2 of 2"
    assert {"Module", "Dataset label", "Date range (UTC)"} <= {
        *[w.label for w in at.multiselect], *[w.label for w in at.selectbox], *[w.label for w in at.date_input]
    }

    at.multiselect[0].set_value(["heart"]).run()
    assert next(m for m in at.metric if m.label == "Matching records").value == "1 of 2"

    heart_p = db.list_predictions(at.session_state["user"]["id"], task="heart")[0]["probability"]
    lo = 0.95 if heart_p < 0.95 else 0.0
    at.slider[0].set_value((lo, 1.0)).run()
    assert not at.exception
    expected = int(lo <= heart_p)
    assert next(m for m in at.metric if m.label == "Matching records").value == f"{expected} of 2"


def test_empty_states_for_new_user():
    at = _signed_in_app("fresh_user")
    for page in ("views/history.py", "views/explanation.py"):
        at.switch_page(page).run()
        assert not at.exception
    at.switch_page("views/dashboard.py").run()
    assert next(m for m in at.metric if m.label == "Your predictions").value == "0"


def test_prediction_page_shows_metrics_strip_and_explanation():
    at = _signed_in_app("pred_user")
    at.switch_page("views/lung.py").run()
    labels = {m.label for m in at.metric}
    assert {"ROC-AUC", "Recall (sensitivity)", "Specificity"} <= labels
    next(b for b in at.button if b.label == "Run prediction").click().run()
    assert not at.exception
    assert any(s.value == "Why the model gave this output" for s in at.subheader)
    saved = db.list_predictions(user_id=at.session_state["user"]["id"])
    assert len(saved) == 1 and saved[0]["task"] == "lung"
    assert json.loads(json.dumps(dict(saved[0])))["inputs_json"] is None
