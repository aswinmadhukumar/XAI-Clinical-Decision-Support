"""End-to-end Streamlit AppTest smoke & integration tests."""
import json
import tempfile
from pathlib import Path

import pytest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "test.db"
    monkeypatch.setenv("XAI_CDS_DB", str(path))
    monkeypatch.delenv("XAI_ADMIN_BOOTSTRAP_SECRET", raising=False)
    import core.db
    monkeypatch.setattr(core.db, "DB_PATH", path)
    yield path


def test_password_hashing():
    from core.auth import hash_password, verify_password
    h = hash_password("correct horse")
    assert h != "correct horse" and h.startswith("$2")
    assert verify_password("correct horse", h)
    assert not verify_password("wrong", h)


def test_register_login_and_predict_all_tasks_privacy_default():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input[2].input("alice")
    at.text_input[3].input("password123")
    at.text_input[4].input("password123")
    at.checkbox[0].check()
    at.button[1].click().run()
    at.text_input[0].input("alice")
    at.text_input[1].input("password123")
    at.button[0].click().run()

    assert at.session_state["user"]["role"] == "user"

    for page in ("views/diabetes.py", "views/heart.py", "views/lung.py"):
        at.switch_page(page).run()
        next(b for b in at.button if b.label == "Run prediction").click().run()
        assert not at.exception
        assert any(m.label == "Model probability of positive label" for m in at.metric)

    from core import db
    preds = db.list_predictions(user_id=1)
    assert {p["task"] for p in preds} == {"diabetes", "heart", "lung"}
    # Privacy default (FR-062): raw inputs are NOT stored unless user opted in.
    assert all(p["inputs_json"] is None and p["inputs_consented"] == 0 for p in preds)
    assert all(p["is_placeholder"] == 0 for p in preds)


def test_consented_input_storage_and_explanation_viewer():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_input[2].input("carol")
    at.text_input[3].input("password123")
    at.text_input[4].input("password123")
    at.checkbox[0].check()
    at.button[1].click().run()
    at.text_input[0].input("carol")
    at.text_input[1].input("password123")
    at.button[0].click().run()

    at.switch_page("views/diabetes.py").run()
    consent_cb = next(c for c in at.checkbox if "Consent to save" in c.label)
    consent_cb.check()
    next(b for b in at.button if b.label == "Run prediction").click().run()
    assert not at.exception

    from core import db
    preds = db.list_predictions(user_id=1)
    assert len(preds) == 1
    assert preds[0]["inputs_consented"] == 1
    assert json.loads(preds[0]["inputs_json"])["Glucose"] == 110

    at.switch_page("views/explanation.py").run()
    assert not at.exception
    assert any(m.label == "Predicted dataset label" for m in at.metric)


def test_wrong_password_rejected_and_throttled():
    from core import db
    from core.auth import MAX_LOGIN_ATTEMPTS, hash_password
    db.init_db()
    db.create_user("bob", hash_password("password123"))

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP).run()
    for _ in range(MAX_LOGIN_ATTEMPTS):
        at.text_input[0].input("bob")
        at.text_input[1].input("nope")
        at.button[0].click().run()
        assert "user" not in at.session_state

    # Even with the right password, server-side throttling blocks login now.
    at.text_input[0].input("bob")
    at.text_input[1].input("password123")
    at.button[0].click().run()
    assert "user" not in at.session_state
