"""SQLite storage for users, prediction history, login throttling, and admin audit logs."""
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(os.environ.get("XAI_CDS_DB", Path(__file__).resolve().parent.parent / "app.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    task             TEXT    NOT NULL,
    inputs_json      TEXT,
    inputs_consented INTEGER NOT NULL DEFAULT 0,
    probability      REAL    NOT NULL,
    predicted        INTEGER NOT NULL,
    model_name       TEXT    NOT NULL,
    is_placeholder   INTEGER NOT NULL,
    created_at       TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, created_at);

CREATE TABLE IF NOT EXISTS audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    action        TEXT    NOT NULL,
    target_type   TEXT    NOT NULL,
    target_id     TEXT,
    metadata_json TEXT,
    created_at    TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at);

CREATE TABLE IF NOT EXISTS login_attempts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    username_key TEXT    NOT NULL,
    attempted_at REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_attempts_user_time ON login_attempts(username_key, attempted_at);

CREATE TABLE IF NOT EXISTS app_settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_predictions_if_needed(conn: sqlite3.Connection) -> None:
    cols = {row["name"]: row for row in conn.execute("PRAGMA table_info(predictions)").fetchall()}
    if not cols:
        return
    needs_migration = "inputs_consented" not in cols or bool(cols["inputs_json"]["notnull"])
    if not needs_migration:
        return
    conn.executescript(
        """
        CREATE TABLE predictions_new (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id          INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            task             TEXT    NOT NULL,
            inputs_json      TEXT,
            inputs_consented INTEGER NOT NULL DEFAULT 0,
            probability      REAL    NOT NULL,
            predicted        INTEGER NOT NULL,
            model_name       TEXT    NOT NULL,
            is_placeholder   INTEGER NOT NULL,
            created_at       TEXT    NOT NULL
        );
        INSERT INTO predictions_new
            (id, user_id, task, inputs_json, inputs_consented, probability, predicted, model_name, is_placeholder, created_at)
        SELECT id, user_id, task, inputs_json,
               CASE WHEN inputs_json IS NOT NULL THEN 1 ELSE 0 END,
               probability, predicted, model_name, is_placeholder, created_at
        FROM predictions;
        DROP TABLE predictions;
        ALTER TABLE predictions_new RENAME TO predictions;
        CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, created_at);
        """
    )


def _add_threshold_column_if_needed(conn: sqlite3.Connection) -> None:
    """Older databases have no per-record threshold; those rows used the fixed 0.5."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()}
    if cols and "threshold" not in cols:
        conn.execute("ALTER TABLE predictions ADD COLUMN threshold REAL")


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)
        _migrate_predictions_if_needed(conn)
        _add_threshold_column_if_needed(conn)


# ---- app settings ----------------------------------------------------------

def get_setting(key: str, default: str | None = None) -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def get_setting_row(key: str):
    with connect() as conn:
        return conn.execute(
            """SELECT s.key, s.value, s.updated_at, u.username AS updated_by
               FROM app_settings s LEFT JOIN users u ON u.id = s.updated_by WHERE s.key = ?""",
            (key,),
        ).fetchone()


def set_setting(key: str, value: str, updated_by: int | None = None) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO app_settings (key, value, updated_by, updated_at) VALUES (?, ?, ?, ?)
               ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_by = excluded.updated_by,
                                              updated_at = excluded.updated_at""",
            (key, value, updated_by, _now()),
        )


def delete_setting(key: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM app_settings WHERE key = ?", (key,))


# ---- users -----------------------------------------------------------------

def create_user(username: str, password_hash: str, role: str = "user") -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, password_hash, role, _now()),
        )
        return int(cur.lastrowid)


def get_user_by_username(username: str):
    with connect() as conn:
        return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def get_user_by_id(user_id: int):
    with connect() as conn:
        return conn.execute(
            "SELECT id, username, role, is_active, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()


def list_users():
    with connect() as conn:
        return conn.execute(
            """SELECT u.id, u.username, u.role, u.is_active, u.created_at,
                      COUNT(p.id) AS predictions
               FROM users u LEFT JOIN predictions p ON p.user_id = u.id
               GROUP BY u.id ORDER BY u.id"""
        ).fetchall()


def count_admins() -> int:
    with connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND is_active = 1").fetchone()[0])


def set_role(user_id: int, role: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))


def set_password_hash(user_id: int, password_hash: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))


def set_active(user_id: int, active: bool) -> None:
    with connect() as conn:
        conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (int(active), user_id))


def delete_user(user_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


# ---- login throttling ------------------------------------------------------

def record_failed_login(username: str) -> None:
    key = username.strip().lower()
    now = time.time()
    with connect() as conn:
        conn.execute("INSERT INTO login_attempts (username_key, attempted_at) VALUES (?, ?)", (key, now))


def count_recent_failed_logins(username: str, window_seconds: int) -> int:
    key = username.strip().lower()
    cutoff = time.time() - window_seconds
    with connect() as conn:
        conn.execute("DELETE FROM login_attempts WHERE attempted_at < ?", (cutoff,))
        row = conn.execute(
            "SELECT COUNT(*) FROM login_attempts WHERE username_key = ? AND attempted_at >= ?",
            (key, cutoff),
        ).fetchone()
        return int(row[0])


def clear_failed_logins(username: str) -> None:
    key = username.strip().lower()
    with connect() as conn:
        conn.execute("DELETE FROM login_attempts WHERE username_key = ?", (key,))


# ---- predictions -----------------------------------------------------------

def save_prediction(
    user_id: int,
    task: str,
    probability: float,
    predicted: int,
    model_name: str,
    is_placeholder: bool,
    inputs: dict | None = None,
    consent_store_inputs: bool = False,
    threshold: float | None = None,
) -> int:
    stored_json = json.dumps(inputs) if (consent_store_inputs and inputs is not None) else None
    consented = 1 if (consent_store_inputs and inputs is not None) else 0
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO predictions
               (user_id, task, inputs_json, inputs_consented, probability, predicted, model_name, is_placeholder,
                created_at, threshold)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                user_id,
                task,
                stored_json,
                consented,
                float(probability),
                int(predicted),
                model_name,
                int(is_placeholder),
                _now(),
                None if threshold is None else float(threshold),
            ),
        )
        return int(cur.lastrowid)


def list_predictions(user_id: int, task: str | None = None):
    sql = """SELECT p.*, u.username FROM predictions p JOIN users u ON u.id = p.user_id WHERE p.user_id = ?"""
    args: list = [user_id]
    if task:
        sql += " AND p.task = ?"
        args.append(task)
    sql += " ORDER BY p.created_at DESC, p.id DESC"
    with connect() as conn:
        return conn.execute(sql, args).fetchall()


def get_prediction(pred_id: int, user_id: int):
    with connect() as conn:
        return conn.execute(
            "SELECT * FROM predictions WHERE id = ? AND user_id = ?",
            (pred_id, user_id),
        ).fetchone()


def delete_prediction(pred_id: int, user_id: int) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?",
            (pred_id, user_id),
        )
        return cur.rowcount > 0


def clear_user_history(user_id: int) -> int:
    with connect() as conn:
        cur = conn.execute("DELETE FROM predictions WHERE user_id = ?", (user_id,))
        return int(cur.rowcount)


def list_prediction_metadata(limit: int = 500):
    """All users' prediction records for the admin view. Never returns stored input values."""
    with connect() as conn:
        return conn.execute(
            """SELECT p.id, p.created_at, u.username, p.task, p.probability, p.predicted,
                      p.model_name, p.is_placeholder, p.inputs_consented
               FROM predictions p JOIN users u ON u.id = p.user_id
               ORDER BY p.created_at DESC, p.id DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()


def admin_delete_prediction(pred_id: int) -> bool:
    with connect() as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        return cur.rowcount > 0


def aggregate_prediction_counts() -> dict[str, int]:
    with connect() as conn:
        rows = conn.execute("SELECT task, COUNT(*) AS cnt FROM predictions GROUP BY task").fetchall()
        return {row["task"]: int(row["cnt"]) for row in rows}


# ---- audit log -------------------------------------------------------------

def record_audit(
    actor_user_id: int | None,
    action: str,
    target_type: str,
    target_id: str | int | None = None,
    metadata: dict | None = None,
) -> int:
    meta_json = json.dumps(metadata) if metadata else None
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO audit_log (actor_user_id, action, target_type, target_id, metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                actor_user_id,
                action,
                target_type,
                str(target_id) if target_id is not None else None,
                meta_json,
                _now(),
            ),
        )
        return int(cur.lastrowid)


def list_audit_logs(limit: int = 100):
    with connect() as conn:
        return conn.execute(
            """SELECT a.id, a.created_at, u.username AS actor_username, a.action,
                      a.target_type, a.target_id, a.metadata_json
               FROM audit_log a
               LEFT JOIN users u ON u.id = a.actor_user_id
               ORDER BY a.id DESC
               LIMIT ?""",
            (limit,),
        ).fetchall()
