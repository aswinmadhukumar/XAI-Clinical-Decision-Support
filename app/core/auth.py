"""Registration, sign-in, server-side authorization, and admin bootstrap."""
import hmac
import logging
import os
import re

import bcrypt
import streamlit as st

from core import db

logger = logging.getLogger("xai_cds.auth")

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_BYTES = 72
MAX_LOGIN_ATTEMPTS = 5
LOGIN_WINDOW_SECONDS = 300
PLACEHOLDER_BOOTSTRAP_SECRETS = {"", "change-me-local-only", "changeme"}


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def validate_new_account(username: str, password: str, confirm: str) -> str | None:
    """Return an error message, or None if the details are acceptable."""
    if not USERNAME_RE.match(username):
        return "Username must be 3-32 characters: letters, digits, '.', '_' or '-'."
    if len(password) < MIN_PASSWORD_LEN:
        return f"Password must be at least {MIN_PASSWORD_LEN} characters."
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        return f"Password is too long (at most {MAX_PASSWORD_BYTES} bytes)."
    if password != confirm:
        return "Passwords do not match."
    if db.get_user_by_username(username):
        return "That username is already taken."
    return None


def register(username: str, password: str) -> int:
    user_id = db.create_user(username, hash_password(password), role="user")
    logger.info("User registered: user_id=%s", user_id)
    return user_id


def admin_bootstrap_available() -> bool:
    secret = os.environ.get("XAI_ADMIN_BOOTSTRAP_SECRET", "").strip()
    return secret not in PLACEHOLDER_BOOTSTRAP_SECRETS and db.count_admins() == 0


def bootstrap_admin(username: str, password: str, confirm: str, supplied_secret: str) -> int:
    """One-time admin creation gated by XAI_ADMIN_BOOTSTRAP_SECRET."""
    expected = os.environ.get("XAI_ADMIN_BOOTSTRAP_SECRET", "").strip()
    if expected in PLACEHOLDER_BOOTSTRAP_SECRETS:
        raise PermissionError("Admin bootstrap is not configured in the environment.")
    if db.count_admins() > 0:
        raise PermissionError("An active administrator account already exists.")
    if not supplied_secret or not hmac.compare_digest(supplied_secret, expected):
        logger.warning("Failed admin bootstrap attempt.")
        raise PermissionError("Invalid bootstrap secret.")

    err = validate_new_account(username, password, confirm)
    if err:
        raise ValueError(err)

    user_id = db.create_user(username, hash_password(password), role="admin")
    db.record_audit(user_id, "bootstrap_admin", "user", target_id=user_id)
    logger.info("Admin account bootstrapped: user_id=%s", user_id)
    return user_id


def is_login_throttled(username: str) -> bool:
    if not username.strip():
        return False
    return db.count_recent_failed_logins(username, LOGIN_WINDOW_SECONDS) >= MAX_LOGIN_ATTEMPTS


def login(username: str, password: str) -> bool:
    clean_user = username.strip()
    if not clean_user or is_login_throttled(clean_user):
        logger.warning("Login rejected (throttled or empty).")
        return False

    row = db.get_user_by_username(clean_user)
    if row is None or not row["is_active"] or not verify_password(password, row["password_hash"]):
        db.record_failed_login(clean_user)
        logger.warning("Failed login attempt.")
        return False

    db.clear_failed_logins(clean_user)
    st.session_state["user"] = {"id": row["id"], "username": row["username"], "role": row["role"]}
    logger.info("User signed in: user_id=%s", row["id"])
    return True


def logout() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def current_user() -> dict | None:
    session_user = st.session_state.get("user")
    if not session_user:
        return None
    row = db.get_user_by_id(session_user["id"])
    if row is None or not row["is_active"]:
        logout()
        return None
    refreshed = {"id": row["id"], "username": row["username"], "role": row["role"]}
    st.session_state["user"] = refreshed
    return refreshed


def is_admin() -> bool:
    user = current_user()
    return bool(user and user["role"] == "admin")


# ---- Backend authorization guards ------------------------------------------

def require_authenticated(actor: dict | None) -> dict:
    if not actor or "id" not in actor:
        raise PermissionError("Authentication required.")
    row = db.get_user_by_id(int(actor["id"]))
    if row is None or not row["is_active"]:
        raise PermissionError("Account is inactive or unavailable.")
    return {"id": row["id"], "username": row["username"], "role": row["role"]}


def require_admin(actor: dict | None) -> dict:
    verified = require_authenticated(actor)
    if verified["role"] != "admin":
        logger.warning("Unauthorized admin action attempt by user_id=%s", verified["id"])
        raise PermissionError("Administrator privileges required.")
    return verified


def admin_set_role(actor: dict | None, target_user_id: int, new_role: str) -> None:
    admin = require_admin(actor)
    if new_role not in ("user", "admin"):
        raise ValueError("Invalid role.")
    if admin["id"] == target_user_id:
        raise ValueError("Administrators cannot change their own role.")
    target = db.get_user_by_id(target_user_id)
    if target is None:
        raise ValueError("Target user does not exist.")
    if target["role"] == "admin" and new_role == "user" and db.count_admins() <= 1:
        raise ValueError("Cannot demote the last active administrator.")
    db.set_role(target_user_id, new_role)
    db.record_audit(admin["id"], "set_role", "user", target_id=target_user_id, metadata={"new_role": new_role})
    logger.info("Admin user_id=%s changed role of target_id=%s to %s", admin["id"], target_user_id, new_role)


def admin_set_active(actor: dict | None, target_user_id: int, active: bool) -> None:
    admin = require_admin(actor)
    if admin["id"] == target_user_id:
        raise ValueError("Administrators cannot deactivate themselves.")
    target = db.get_user_by_id(target_user_id)
    if target is None:
        raise ValueError("Target user does not exist.")
    if target["role"] == "admin" and not active and db.count_admins() <= 1:
        raise ValueError("Cannot deactivate the last active administrator.")
    db.set_active(target_user_id, active)
    db.record_audit(admin["id"], "set_active", "user", target_id=target_user_id, metadata={"is_active": active})
    logger.info("Admin user_id=%s set active=%s on target_id=%s", admin["id"], active, target_user_id)


def admin_delete_user(actor: dict | None, target_user_id: int) -> None:
    admin = require_admin(actor)
    if admin["id"] == target_user_id:
        raise ValueError("Administrators cannot delete themselves.")
    target = db.get_user_by_id(target_user_id)
    if target is None:
        raise ValueError("Target user does not exist.")
    if target["role"] == "admin" and db.count_admins() <= 1:
        raise ValueError("Cannot delete the last active administrator.")
    db.delete_user(target_user_id)
    db.record_audit(admin["id"], "delete_user", "user", target_id=target_user_id)
    logger.info("Admin user_id=%s deleted target_id=%s", admin["id"], target_user_id)


def admin_list_prediction_records(actor: dict | None, limit: int = 500):
    """Prediction metadata across all users (no stored input values)."""
    require_admin(actor)
    return db.list_prediction_metadata(limit=limit)


def admin_delete_prediction(actor: dict | None, pred_id: int) -> None:
    admin = require_admin(actor)
    if not db.admin_delete_prediction(int(pred_id)):
        raise ValueError("Prediction record does not exist.")
    db.record_audit(admin["id"], "delete_prediction", "prediction", target_id=pred_id)
    logger.info("Admin user_id=%s deleted prediction id=%s", admin["id"], pred_id)


def admin_set_threshold(actor: dict | None, task_key: str, value: float) -> float:
    """Change the decision threshold predictions use for one module (0.5 resets it). Audited."""
    from core.models import get_threshold, set_threshold

    admin = require_admin(actor)
    old = get_threshold(task_key)
    new = set_threshold(task_key, value, updated_by=admin["id"])
    db.record_audit(admin["id"], "set_threshold", "model", target_id=task_key,
                    metadata={"old": old, "new": new})
    logger.info("Admin user_id=%s set %s threshold %.2f -> %.2f", admin["id"], task_key, old, new)
    return new


def change_password(actor: dict | None, current: str, new: str, confirm: str) -> None:
    """Let a signed-in user change their own password after re-entering the current one."""
    verified = require_authenticated(actor)
    row = db.get_user_by_username(verified["username"])
    if row is None or not verify_password(current, row["password_hash"]):
        raise PermissionError("Current password is incorrect.")
    if len(new) < MIN_PASSWORD_LEN:
        raise ValueError(f"New password must be at least {MIN_PASSWORD_LEN} characters.")
    if len(new.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise ValueError(f"New password is too long (at most {MAX_PASSWORD_BYTES} bytes).")
    if new != confirm:
        raise ValueError("New passwords do not match.")
    if new == current:
        raise ValueError("New password must be different from the current one.")
    db.set_password_hash(verified["id"], hash_password(new))
    db.record_audit(verified["id"], "change_password", "user", target_id=verified["id"])
    logger.info("Password changed for user_id=%s", verified["id"])


def user_list_predictions(actor: dict | None, task: str | None = None):
    verified = require_authenticated(actor)
    return db.list_predictions(user_id=verified["id"], task=task)


def user_get_prediction(actor: dict | None, pred_id: int):
    verified = require_authenticated(actor)
    rec = db.get_prediction(pred_id, user_id=verified["id"])
    if rec is None:
        raise PermissionError("Prediction record not found for the authenticated user.")
    return rec


def user_delete_prediction(actor: dict | None, pred_id: int) -> bool:
    verified = require_authenticated(actor)
    deleted = db.delete_prediction(pred_id, user_id=verified["id"])
    if not deleted:
        raise PermissionError("Prediction record not found for the authenticated user.")
    return True


def user_clear_history(actor: dict | None) -> int:
    verified = require_authenticated(actor)
    return db.clear_user_history(verified["id"])
