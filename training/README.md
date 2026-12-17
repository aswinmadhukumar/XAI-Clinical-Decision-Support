# Per-Disease Audit & Training Scripts

Each task has its own dataset, column specification, and training script. Datasets are never merged.

## Commands (run from repository root)

```powershell
# Audit all three raw datasets (writes reports/dataset_audits/ and reports/figures/)
.\.venv\Scripts\python.exe training\audit_datasets.py

# Train and evaluate individual or all tasks (writes to app/models/<task>/ and reports/evaluation/)
.\.venv\Scripts\python.exe training\train_diabetes.py
.\.venv\Scripts\python.exe training\train_heart.py
.\.venv\Scripts\python.exe training\train_lung.py
.\.venv\Scripts\python.exe training\train_all.py
```

## Outputs (per task in `app/models/<task>/`)

- `pipeline.joblib`: chosen, tuned preprocessing + model pipeline (grid search inside nested stratified CV on the training split) (scaling enabled for Logistic Regression, omitted for Random Forest).
- `metrics.json`: dataset SHA-256 and counts, search grids and best hyperparameters, nested-CV mean/std per model (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC), chosen model and reason, held-out test metrics, confusion matrix, global SHAP summary, and package versions.
- `cv_scores.csv`: fold-by-fold scores for both candidates.
- `confusion_matrix.png`: held-out confusion matrix plot.
- `feature_schema.json`: column order, types, training ranges, and categories.
- `shap_background.csv`: 100 raw training rows for SHAP reference.
- `shap_global_importance.json`, `shap_global_bar.png`, `shap_global_beeswarm.png`: bounded global SHAP summaries on held-out test data.

Educational prototype only. Not for diagnosis or treatment decisions.
