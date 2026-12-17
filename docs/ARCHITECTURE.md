# Architecture

## 1. Layered Design

Following `docs/PROJECT_SPECIFICATION.md` (Section 8), the system separates responsibilities into five layers:

1. **Presentation Layer (`app/app.py`, `app/views/`, `app/core/ui.py`)**
   - Streamlit multipage navigation, educational disclaimers, module input forms, results, SHAP charts, history table, and admin view.
   - Must not make authorization, model-selection, or ownership decisions in UI widgets alone.
2. **Application / Service Layer (`app/core/auth.py`, prediction & history services)**
   - User registration, login/logout, session checks, server-side role/ownership verification, and prediction orchestration.
3. **ML Layer (`training/`, `app/core/schemas.py`, `app/core/models.py`, `app/core/explain.py`)**
   - Dataset-specific feature schemas and validation rules.
   - Leakage-free Scikit-learn `Pipeline` + `ColumnTransformer` training scripts (separate from inference).
   - Trusted local artifact loading (`pipeline.joblib`, `metrics.json`, `shap_background.csv`, `feature_schema.json`).
   - SHAP local (and planned global) explainability.
4. **Persistence Layer (`app/core/db.py`)**
   - Local SQLite database (`app/app.db` by default, or `XAI_CDS_DB`) using parameterized SQL and foreign-key constraints.
5. **Configuration Layer (`.env`, `app/.streamlit/config.toml`)**
   - Environment variables for DB path, models path (`XAI_CDS_MODELS`), and admin bootstrap secret.

---

## 2. Prediction Request Data Flow

```text
User Input (Streamlit form)
  └─> Server-side schema & range validation (task-specific)
        └─> Trusted local Pipeline (imputation + encoding/scaling + classifier)
              └─> Prediction output (dataset label + estimated probability)
                    ├─> SHAP Explainer (permutation on raw fields + background sample)
                    └─> Minimal history record in SQLite (scoped to authenticated user_id)
```

---

## 3. Existing Structure vs. Target Structure

The existing partial progress uses:

- `app/` for the Streamlit UI, SQLite/auth/inference/SHAP core (`app/core/`), views (`app/views/`), placeholder models (`app/models/`), and `app/tests/test_app.py`.
- `training/` at the repository root for the real training scripts (`common.py`, `train_diabetes.py`, `train_heart.py`, `train_lung.py`, `train_all.py`).

The target layout in `docs/PROJECT_SPECIFICATION.md` (Section 9) places `src/`, `datasets/`, `artifacts/`, `reports/`, `tests/`, and `docs/` at the root with `run.py`. Before consolidating or moving existing `app/` and `training/` files, confirm the refactoring approach recorded in `OPEN_QUESTIONS.md`.
