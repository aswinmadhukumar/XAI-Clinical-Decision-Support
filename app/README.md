# Explainable AI Clinical Decision Support (Streamlit App)

A Streamlit + SQLite prototype with three separately trained models (diabetes, heart disease, lung cancer survey label), local and global SHAP explanations, LIME with a SHAP comparison, counterfactual explanations, what-if analysis, real sample records, batch CSV scoring, a dataset explorer, PDF reports, a threshold and calibration page, server-side input/schema validation, and privacy-first prediction history.

> **Educational prototype, not a diagnostic tool.** Outputs must not be used to diagnose, rule out, or treat any disease.

## Run it (from `app/`)

```powershell
..\.venv\Scripts\python.exe -m pytest -v
..\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501`, create an account, and sign in. To enable the one-time **Admin bootstrap** tab on the login screen (when no active admin exists yet), set a strong `XAI_ADMIN_BOOTSTRAP_SECRET` environment variable before starting Streamlit.

## Configuration

- `XAI_CDS_DB`: SQLite file path (default: `app/app.db`)
- `XAI_CDS_MODELS`: Model artifact directory (default: `app/models`)
- `XAI_ADMIN_BOOTSTRAP_SECRET`: One-time secret for creating the initial administrator account

## Pages

- **Sign in / Create account**: bcrypt-hashed passwords, throttled sign-in, optional one-time admin bootstrap.
- **Dashboard**: your activity (predictions per day and your scores by module), one card per module with the chosen
  model and its test metrics, and quick links.
- **Diabetes / Heart disease / Lung cancer (survey)**: grouped input forms with units and help text, a model-score
  gauge, a plain-language SHAP summary, tabs for SHAP, LIME and a side-by-side SHAP vs LIME comparison with a
  plain-language note on where they agree or differ, a **What would flip it?** counterfactual tab (the smallest
  realistic single change, or a short combined path, that would give the other label; inputs a person cannot change
  are left out unless switched on), a downloadable PDF report (now including the counterfactual), and a what-if panel (sliders and
  selects) that updates the score and SHAP contributions live against the original. What-if runs are not saved.
  Buttons above the form load a typical positive, typical negative or borderline **real record from the held-out
  test set**, or reset to defaults.
- **Batch prediction (CSV)**: download a per-module template, upload up to 1000 rows (2 MB), and every row is
  validated like the form. Bad rows are listed with the reason; good rows get a score and label. Includes a score
  histogram, results download, and a demo mode on the held-out test records that compares against their recorded
  labels. Nothing from a batch is saved.
- **Explanation viewer**: reopen the SHAP and LIME explanations (and PDF report) for saved predictions that stored
  inputs (with consent).
- **Prediction history**: filter by module, label, date and score; export CSV or JSON; view, reopen or delete records;
  create a PDF report for records with stored inputs. Each record keeps the decision threshold it was labelled with.
- **Model performance**: Logistic Regression vs Random Forest cross-validation comparison, per-fold scores,
  held-out test metrics, confusion matrix, chosen hyperparameters and global SHAP importance for each module.
- **Threshold & calibration**: per module, a threshold slider with the confusion matrix, precision, recall, F1,
  specificity and accuracy at that threshold, metrics across all thresholds, ROC, precision-recall and calibration
  curves (with Brier score). Admins can set the threshold predictions use (default 0.5; audited). The curves come
  from re-scoring the saved pipeline on the training scripts' own held-out split (same cleaning, seed 42,
  stratified 20%), rebuilt from `datasets/raw/` without retraining; the page checks that it reproduces the saved
  confusion matrix at 0.5. Set `XAI_CDS_DATASETS` to read the raw files from another folder.
- **Dataset explorer**: per dataset, record count, class balance, missing values, each input's correlation with the
  label, and the distribution of any input by label (with your last entry marked).
- **About & limitations**: datasets, method, limitations, privacy, and the not-a-diagnosis disclaimer.
- **My account**: account details and password change.
- **Admin** (admins only): users, all prediction records (metadata only, never inputs), usage and the audit log.

## Layout

```text
app.py                 navigation, sign-in gate, theme CSS, sidebar
.streamlit/config.toml theme (Inter body text, Montserrat headings via Google Fonts; Coolvetica if installed)
assets/                logo and sidebar mark (SVG)
core/schemas.py        features, labels, units, help text, form groups, server-side validate_inputs()
core/db.py             SQLite: users, predictions (with threshold), app_settings, audit_log, login_attempts
core/auth.py           bcrypt hashing, throttling, admin bootstrap, password change, authz guards
core/models.py         schema-validated local artifact loading (pipeline.joblib, shap_background.csv,
                       metrics.json, cv_scores.csv, shap_global_importance.json), predict()
core/explain.py        SHAP (permutation explainer on raw inputs), plain-language summary, bar chart, waterfall
core/lime_explain.py   LIME (tabular, seeded) on raw inputs, SHAP vs LIME comparison and agreement note
core/counterfactual.py label-flipping counterfactual search (single changes + greedy path) on the saved pipeline
core/samples.py        typical positive / negative / borderline records from the held-out test set
core/batch.py          CSV template, per-row validation and batch scoring
core/report.py         PDF report per prediction (fpdf2 + matplotlib SHAP chart + counterfactual)
core/evaluation.py     rebuilds the held-out test split, threshold metrics, ROC / PR / calibration data
core/ui.py             CSS, headers, empty states, metric cards, gauge, form, result, evaluation charts
core/login_ui.py       sign-in / registration / bootstrap screen
views/                 dashboard, 3 prediction pages, batch, explanation viewer, history, performance, dataset
                       explorer, thresholds,
                       about, account, admin
tests/                 unit, integration, security, UI and AppTest suites
```
