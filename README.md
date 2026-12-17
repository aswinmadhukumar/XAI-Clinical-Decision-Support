# Explainable AI-Driven Clinical Decision Support for Multi-Disease Detection

> **Educational prototype, not a diagnostic tool.**  
> All outputs come from machine-learning models trained on small, historical, or survey-based public datasets and predict each dataset's recorded label only. They must not be used to diagnose, rule out, or treat any medical condition, and they do not substitute for a qualified healthcare professional.

---

## Project Overview

This academic research prototype brings three independent tabular classification tasks into a single Streamlit + SQLite web application, comparing Logistic Regression and Random Forest pipelines and providing local and global SHAP explanations:

1. **Diabetes** — Pima Indians Diabetes dataset (`Outcome`)
2. **Heart Disease** — UCI Cleveland Heart Disease dataset (`num = 0` vs `num > 0`)
3. **Lung Cancer (Survey Label)** — Kaggle lung-cancer survey dataset (`LUNG_CANCER` self-reported survey label only)

Each disease module uses its own dataset, schema, validation rules, preprocessing pipeline, trained model artifact, evaluation report, and SHAP explainer. The datasets are never merged.

---

## Setup & Installation (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` (never commit `.env` or `.db` files). To enable one-time administrator creation on the sign-in page, set a strong non-placeholder `XAI_ADMIN_BOOTSTRAP_SECRET` in your environment before launching Streamlit.

---

## Running Training, Audits, Tests & App

```powershell
# 1. Audit the three raw datasets (generates reports/dataset_audits/ and class-distribution plots)
.\.venv\Scripts\python.exe training\audit_datasets.py

# 2. Train and evaluate all three pipelines (writes artifacts to app/models/<task>/ and reports/evaluation/model_comparison.md)
.\.venv\Scripts\python.exe training\train_all.py

# 3. Run the automated test suite (19 tests)
cd app
..\.venv\Scripts\python.exe -m pytest -v

# 4. Launch the Streamlit application on localhost
..\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501`, create a user account (or use the **Admin bootstrap** tab if `XAI_ADMIN_BOOTSTRAP_SECRET` is set and no admin exists yet), and sign in.

---

## Key Limitations

- Small, historical, or self-reported datasets (`768` Diabetes rows, `303` Cleveland Heart rows, `276` deduplicated Lung survey rows) do not establish clinical validity or generalization to broader populations.
- The Lung Cancer module predicts a self-reported survey label (`LUNG_CANCER`) only and is not equivalent to CT imaging, pathology, or clinical diagnosis.
- SHAP values explain how features affected the trained model's mathematical score relative to reference background data; they do not establish medical causation.

---

## Documentation Index

- [docs/PROJECT_SPECIFICATION.md](docs/PROJECT_SPECIFICATION.md) — Full PRD, SRS, technical brief, and security requirements
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layered architecture and prediction data flow
- [docs/SECURITY.md](docs/SECURITY.md) — Implemented security/privacy controls, limitations, and verification checklist
- [docs/ML_METHODOLOGY.md](docs/ML_METHODOLOGY.md) — Leakage-free training, evaluation metrics, and SHAP methodology
- [datasets/DATASET_SOURCES.md](datasets/DATASET_SOURCES.md) — Verified dataset provenance, licenses, and audit summaries
- [reports/evaluation/model_comparison.md](reports/evaluation/model_comparison.md) — Observed CV and held-out test metrics across all three tasks
- [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) — Decisions log
