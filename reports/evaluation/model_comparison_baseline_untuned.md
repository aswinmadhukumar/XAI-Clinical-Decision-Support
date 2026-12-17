# Model Training & Evaluation Summary (BASELINE, before tuning: fixed hyperparameters, plain 5-fold CV)

> **Disclaimer:** All metrics below are generated directly from the local training runs on public benchmark/survey datasets. They do not establish clinical validity or diagnostic safety.

## Cross-Validation (5-Fold Stratified, Training Split Only)

| Task | Candidate | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| `diabetes` | `logistic_regression` | 0.788 ± 0.019 | 0.764 ± 0.060 | 0.575 ± 0.023 | 0.903 ± 0.031 | 0.655 ± 0.024 | 0.843 ± 0.019 |
| `diabetes` | `random_forest` | 0.764 ± 0.016 | 0.706 ± 0.061 | 0.570 ± 0.062 | 0.867 ± 0.044 | 0.626 ± 0.027 | 0.826 ± 0.025 |
| `heart` | `logistic_regression` | 0.843 ± 0.018 | 0.859 ± 0.050 | 0.792 ± 0.038 | 0.885 ± 0.049 | 0.822 ± 0.017 | 0.907 ± 0.019 |
| `heart` | `random_forest` | 0.814 ± 0.027 | 0.814 ± 0.036 | 0.774 ± 0.087 | 0.847 ± 0.043 | 0.790 ± 0.041 | 0.897 ± 0.027 |
| `lung` | `logistic_regression` | 0.855 ± 0.042 | 0.955 ± 0.021 | 0.874 ± 0.045 | 0.733 ± 0.133 | 0.912 ± 0.027 | 0.922 ± 0.032 |
| `lung` | `random_forest` | 0.868 ± 0.051 | 0.936 ± 0.025 | 0.911 ± 0.054 | 0.600 ± 0.170 | 0.922 ± 0.031 | 0.895 ± 0.043 |

## Held-Out Test Set (20% Stratified Split, Evaluated Once)

| Task | Chosen Model | Selection Reason | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `diabetes` | `logistic_regression` | highest mean CV roc_auc | 0.708 | 0.600 | 0.500 | 0.820 | 0.545 | 0.813 | `[[82, 18], [27, 27]]` |
| `heart` | `logistic_regression` | highest mean CV roc_auc | 0.869 | 0.812 | 0.929 | 0.818 | 0.867 | 0.958 | `[[27, 6], [2, 26]]` |
| `lung` | `logistic_regression` | highest mean CV roc_auc | 0.893 | 1.000 | 0.875 | 1.000 | 0.933 | 0.958 | `[[8, 0], [6, 42]]` |
