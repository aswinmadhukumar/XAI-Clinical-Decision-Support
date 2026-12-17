# Open Questions & Decisions Log

This file tracks unresolved and resolved design, dataset, dependency, and security decisions per `docs/PROJECT_SPECIFICATION.md` (Section 15).

| # | Topic | Resolution / Current Status | Status |
|---|---|---|---|
| 1 | **Repository layout consolidation** | Keep and harden the existing `app/` + `training/` layout with root `docs/`, `datasets/`, and `reports/`. | **Resolved (User confirmed)** |
| 2 | **Datasets acquisition (Milestone 1)** | Diabetes via OpenML #37 (`diabetes.csv`), Heart via UCI (`processed.cleveland.data`), Lung via verified HuggingFace mirror `nateraw/lung-cancer` (`nancyalaswad90/lung-cancer`, CC-BY-NC-SA-4.0, `survey_lung_cancer.csv`). | **Resolved (User confirmed & audited)** |
| 3 | **Python version & dependencies** | `.venv` created on Python 3.13.5; `streamlit-1.68.0`, `shap-0.54.1`, `scikit-learn-1.10.0`, `bcrypt-4.3.0`, `pytest-8.4.2` verified with existing smoke tests (`3 passed`). | **Resolved** |
| 4 | **Admin account bootstrap** | Replace first-user-becomes-admin with an env-var bootstrap secret (`XAI_ADMIN_BOOTSTRAP_SECRET`) per Section 11.1. | **Resolved (User confirmed)** |
| 5 | **Storing raw inputs in prediction history** | Store only minimal metadata by default; require an explicit opt-in consent checkbox to save raw inputs (`FR-062`). | **Resolved (User confirmed)** |
| 6 | **Password hashing algorithm** | `bcrypt` (`4.3.0`) already implemented and allowed as fallback in Section 11.1 (`Argon2id` optional future upgrade). | **Resolved (Keep `bcrypt`)** |
| 7 | **Optional XGBoost experiment** | Deferred until required Logistic Regression & Random Forest pipelines and tests are verified. | **Deferred** |
| 8 | **IEEE reference paper & XQS metric** | Not present in workspace. Per Section 6.5, do not claim XQS or paper reproduction unless the full paper and formula are supplied. | **Closed (Not claimed)** |
