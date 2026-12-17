# Model Training & Evaluation Summary

> **Disclaimer:** All metrics below are generated directly from the local training runs on public benchmark/survey datasets. They do not establish clinical validity or diagnostic safety.

## Nested Cross-Validation (Stratified 5-Fold, Training Split Only)

Each candidate is tuned with a ROC-AUC grid search inside every outer training fold, so these
scores estimate the *tuned* model's performance without touching the held-out test set.

| Task | Candidate | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `diabetes` | `logistic_regression` | 0.787 ± 0.023 | 0.759 ± 0.064 | 0.575 ± 0.017 | 0.900 ± 0.033 | 0.653 ± 0.029 | 0.844 ± 0.016 |
| `diabetes` | `random_forest` | 0.775 ± 0.023 | 0.734 ± 0.075 | 0.575 ± 0.056 | 0.882 ± 0.046 | 0.640 ± 0.033 | 0.833 ± 0.020 |
| `heart` | `logistic_regression` | 0.822 ± 0.021 | 0.850 ± 0.032 | 0.747 ± 0.064 | 0.885 ± 0.035 | 0.793 ± 0.032 | 0.897 ± 0.025 |
| `heart` | `random_forest` | 0.818 ± 0.036 | 0.819 ± 0.054 | 0.783 ± 0.089 | 0.847 ± 0.065 | 0.796 ± 0.046 | 0.896 ± 0.025 |
| `lung` | `logistic_regression` | 0.845 ± 0.036 | 0.959 ± 0.013 | 0.858 ± 0.046 | 0.767 ± 0.082 | 0.905 ± 0.025 | 0.929 ± 0.025 |
| `lung` | `random_forest` | 0.868 ± 0.042 | 0.936 ± 0.024 | 0.911 ± 0.049 | 0.600 ± 0.170 | 0.922 ± 0.026 | 0.885 ± 0.045 |

## Held-Out Test Set (20% Stratified Split, Evaluated Once)

| Task | Chosen Model | Selection Reason | Best Hyperparameters | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `diabetes` | `logistic_regression` | highest mean CV roc_auc | `alpha=10.0`, `l1_ratio=0.0` | 0.688 | 0.565 | 0.481 | 0.800 | 0.520 | 0.810 | `[[80, 20], [28, 26]]` |
| `heart` | `random_forest` | CV roc_auc within 0.005; picked higher CV f1 | `max_depth=4`, `max_features=sqrt`, `min_samples_leaf=2` | 0.885 | 0.839 | 0.929 | 0.848 | 0.881 | 0.953 | `[[28, 5], [2, 26]]` |
| `lung` | `logistic_regression` | highest mean CV roc_auc | `alpha=30.0`, `l1_ratio=0.0` | 0.893 | 1.000 | 0.875 | 1.000 | 0.933 | 0.971 | `[[8, 0], [6, 42]]` |
