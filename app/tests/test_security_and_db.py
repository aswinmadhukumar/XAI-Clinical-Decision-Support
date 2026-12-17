"""Security, authorization, SQLite privacy, and migration tests."""
import sqlite3
import tempfile
from pathlib import Path

import pytest

from core import auth, db


@pytest.fixture(autouse=True)
def temp_db(monkeypatch):
    path = Path(tempfile.mkdtemp()) / "security_test.db"
    monkeypatch.setenv("XAI_CDS_DB", str(path))
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.delenv("XAI_ADMIN_BOOTSTRAP_SECRET", raising=False)
    db.init_db()
    yield path


def test_duplicate_registration_and_sql_injection_safe():
    uid = auth.register("alice_1", "strongpassword1")
    assert uid > 0
    assert auth.validate_new_account("alice_1", "strongpassword1", "strongpassword1") is not None
    assert auth.validate_new_account("ALICE_1", "strongpassword1", "strongpassword1") is not None

    # SQL injection payload rejected by username regex and parameterized queries return None
    assert auth.validate_new_account("admin' OR '1'='1", "strongpassword1", "strongpassword1") is not None
    assert db.get_user_by_username("alice_1' OR '1'='1") is None


def test_admin_bootstrap_requires_secret_and_is_one_time(monkeypatch):
    # Without env secret, bootstrap fails
    with pytest.raises(PermissionError):
        auth.bootstrap_admin("rootadmin", "password123", "password123", "anything")

    monkeypatch.setenv("XAI_ADMIN_BOOTSTRAP_SECRET", "s3cr3t-local-key")
    with pytest.raises(PermissionError, match="Invalid"):
        auth.bootstrap_admin("rootadmin", "password123", "password123", "wrong-secret")

    admin_id = auth.bootstrap_admin("rootadmin", "password123", "password123", "s3cr3t-local-key")
    assert db.get_user_by_id(admin_id)["role"] == "admin"
    assert len(db.list_audit_logs()) == 1

    # Second bootstrap attempt blocked once an active admin exists
    with pytest.raises(PermissionError, match="already exists"):
        auth.bootstrap_admin("secondadmin", "password123", "password123", "s3cr3t-local-key")


def test_history_isolation_and_privacy_defaults():
    u1_id = auth.register("user_one", "password123")
    u2_id = auth.register("user_two", "password123")
    u1 = {"id": u1_id, "username": "user_one", "role": "user"}
    u2 = {"id": u2_id, "username": "user_two", "role": "user"}

    # Default saves no raw inputs
    p1 = db.save_prediction(u1_id, "diabetes", 0.42, 0, "Logistic Regression", False)
    rec = auth.user_get_prediction(u1, p1)
    assert rec["inputs_json"] is None
    assert rec["inputs_consented"] == 0

    # User 2 cannot read or delete User 1's record
    with pytest.raises(PermissionError):
        auth.user_get_prediction(u2, p1)
    with pytest.raises(PermissionError):
        auth.user_delete_prediction(u2, p1)

    # Clear history only affects owning user
    p2 = db.save_prediction(u2_id, "heart", 0.71, 1, "Logistic Regression", False)
    assert auth.user_clear_history(u1) == 1
    assert len(auth.user_list_predictions(u1)) == 0
    assert len(auth.user_list_predictions(u2)) == 1
    assert auth.user_get_prediction(u2, p2)["id"] == p2


def test_authorization_guards_on_admin_operations(monkeypatch):
    monkeypatch.setenv("XAI_ADMIN_BOOTSTRAP_SECRET", "top-secret-key")
    admin_id = auth.bootstrap_admin("admin1", "password123", "password123", "top-secret-key")
    user_id = auth.register("normal1", "password123")

    admin_actor = {"id": admin_id, "username": "admin1", "role": "admin"}
    normal_actor = {"id": user_id, "username": "normal1", "role": "user"}

    # Unauthenticated and normal users blocked
    for actor in (None, normal_actor):
        with pytest.raises(PermissionError):
            auth.admin_set_role(actor, user_id, "admin")
        with pytest.raises(PermissionError):
            auth.admin_set_active(actor, user_id, False)
        with pytest.raises(PermissionError):
            auth.admin_delete_user(actor, user_id)

    # Admin cannot self-demote/deactivate/delete
    with pytest.raises(ValueError):
        auth.admin_set_role(admin_actor, admin_id, "user")
    with pytest.raises(ValueError):
        auth.admin_set_active(admin_actor, admin_id, False)
    with pytest.raises(ValueError):
        auth.admin_delete_user(admin_actor, admin_id)

    # Valid admin action succeeds and writes audit log
    auth.admin_set_active(admin_actor, user_id, False)
    assert db.get_user_by_id(user_id)["is_active"] == 0
    logs = db.list_audit_logs()
    assert logs[0]["action"] == "set_active"
    assert logs[0]["target_id"] == str(user_id)


def test_legacy_predictions_table_migration(monkeypatch):
    legacy_path = Path(tempfile.mkdtemp()) / "legacy.db"
    conn = sqlite3.connect(legacy_path)
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            task TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            probability REAL NOT NULL,
            predicted INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            is_placeholder INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        INSERT INTO users (username, password_hash, role, created_at) VALUES ('legacy', 'hash', 'user', '2026-01-01');
        INSERT INTO predictions (user_id, task, inputs_json, probability, predicted, model_name, is_placeholder, created_at)
        VALUES (1, 'diabetes', '{"Glucose": 120}', 0.55, 1, 'LR', 0, '2026-01-01');
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(db, "DB_PATH", legacy_path)
    db.init_db()

    # Now saving without inputs succeeds and legacy row retains consented=1
    new_id = db.save_prediction(1, "heart", 0.3, 0, "LR", False)
    assert db.get_prediction(new_id, user_id=1)["inputs_json"] is None
    assert db.get_prediction(1, user_id=1)["inputs_consented"] == 1
