# Security & Privacy

> This document records the security and privacy controls implemented in `app/` per `docs/PROJECT_SPECIFICATION.md` (Section 11), along with documented local-prototype limitations.

## 1. Implemented Controls

- **Password hashing (`app/core/auth.py`):** Uses `bcrypt` (`bcrypt.gensalt()`), rejects passwords under 8 characters or over 72 bytes, and never stores or logs plaintext passwords or hashes.
- **Generic login errors & throttling (`app/core/auth.py`, `app/core/db.py`):** Failed logins return a generic message that does not reveal account existence. Server-side failed-login attempts are tracked per normalized username in SQLite (`login_attempts` table; `MAX_LOGIN_ATTEMPTS = 5` within `LOGIN_WINDOW_SECONDS = 300`).
- **Admin bootstrap (`app/core/auth.py`, `app/views/login.py`):** Normal user registration always assigns `role = 'user'`. One-time admin creation requires `XAI_ADMIN_BOOTSTRAP_SECRET` (non-empty, non-placeholder) verified via `hmac.compare_digest` and is blocked once an active admin exists.
- **Server-side authorization & session revalidation (`app/core/auth.py`):** `current_user()`, `require_authenticated()`, `require_admin()`, `admin_set_role()`, `admin_set_active()`, `admin_delete_user()`, `user_get_prediction()`, `user_delete_prediction()`, and `user_clear_history()` revalidate identity, active status, and role/ownership against SQLite on the server side. Admins cannot demote, deactivate, or delete themselves or the last active admin.
- **History privacy & isolation (`app/core/db.py`, `app/core/ui.py`, `app/views/history.py`, `app/views/explanation.py`, `app/views/admin.py`):**
  - By default (`FR-062`), predictions save only minimal metadata (`inputs_json = NULL`, `inputs_consented = 0`). Raw input snapshots are stored only when the user checks the explicit opt-in consent box.
  - `get_prediction`, `delete_prediction`, and `list_predictions` always enforce `user_id` ownership.
  - `views/admin.py` displays aggregate prediction counts per task and user account metadata only—never another user's health inputs or individual prediction records.
- **SQLite & audit logging (`app/core/db.py`):** Parameterized SQL exclusively (`?` placeholders), `PRAGMA foreign_keys = ON`, transactional context manager with rollback on exception, and `audit_log` recording privileged admin actions without health data.
- **Server-side input & artifact validation (`app/core/schemas.py`, `app/core/models.py`):** `validate_inputs()` rejects missing/extra keys, booleans, `NaN`, `Inf`, out-of-range values, decimals on integer fields, and unknown select categories before inference. `load_bundle()` checks `feature_schema.json` and `metrics.json` against the expected schema (`ModelArtifactError`). No file upload widgets or model uploads exist.
- **Security logging & safe errors (`app/app.py`, `app/core/auth.py`, `app/core/ui.py`):** Python `logging` logs failed logins and admin actions without logging secrets, passwords, or raw health values; UI surfaces generic safe error messages without stack traces.
- **Persistent disclaimers (`app/core/ui.py`, `app/views/*.py`):** `disclaimer_banner()` is displayed on login, dashboard, all three prediction pages, explanation viewer, history, and admin pages.

---

## 2. Documented Local-Prototype Limitations

- **Throttling scope:** Login throttling keys on normalized username in SQLite rather than client IP (local Streamlit sessions do not reliably expose verified client IP without a reverse proxy).
- **Session management:** Relies on Streamlit's server-side `st.session_state` over localhost HTTP; public deployment would require HTTPS via a trusted reverse proxy and external security review.
- **No regulatory compliance claim:** This academic prototype does not claim compliance with HIPAA, GDPR, or India's DPDP Act.

---

## 3. Verification Checklist (Section 11.10)

Verified by automated tests in `app/tests/test_app.py`, `app/tests/test_security_and_db.py`, and `app/tests/test_validation_and_inference.py` (`19 passed`):

- [x] Plaintext passwords are never stored (`test_password_hashing`).
- [x] Password hashes use `bcrypt` (`test_password_hashing`).
- [x] Duplicate account registration is rejected (`test_duplicate_registration_and_sql_injection_safe`).
- [x] Login errors do not reveal account existence (`views/login.py`).
- [x] Repeated login attempts are throttled server-side (`test_wrong_password_rejected_and_throttled`).
- [x] Unauthenticated users cannot access protected actions (`test_authorization_guards_on_admin_operations`, `app.py`).
- [x] Normal users cannot access admin functions (`test_authorization_guards_on_admin_operations`).
- [x] A user cannot view or delete another user's history by changing an ID (`test_history_isolation_and_privacy_defaults`).
- [x] SQL injection attempts are safely handled via parameterized queries (`test_duplicate_registration_and_sql_injection_safe`).
- [x] Invalid, `NaN`, `Inf`, and extreme inputs are rejected server-side (`test_validate_inputs_rejects_invalid_and_extreme_values`).
- [x] Secrets and local database files are excluded from Git (`.gitignore`).
- [x] Arbitrary model uploads are not accepted (no upload widgets or model-upload endpoints).
- [x] Only trusted local model artifacts are loaded and schema-validated (`test_missing_or_mismatched_model_artifact_raises_safe_error`).
- [x] Error messages do not expose stack traces or internal details (`app/core/ui.py`, `app/views/*.py`).
- [x] Educational disclaimer is visible on all prediction and application pages (`app/views/*.py`).
