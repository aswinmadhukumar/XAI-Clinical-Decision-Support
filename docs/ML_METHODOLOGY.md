# Machine-Learning Methodology

## 1. Separation of Tasks

Three independent binary classification tasks are modeled separately. **Datasets are never merged.**

1. **Diabetes (`diabetes`)**: Pima Indians Diabetes dataset (`Outcome`: `0` / `1`, `768` rows).
2. **Heart Disease (`heart`)**: UCI Cleveland Heart Disease dataset (`num = 0` -> `0`; `num` in `1..4` -> `1`, `303` rows).
3. **Lung Cancer Survey Label (`lung`)**: Kaggle lung-cancer survey dataset via `nateraw/lung-cancer` (`LUNG_CANCER`: `NO` -> `0`, `YES` -> `1`, `309` raw rows / `276` after exact deduplication). Predicts the dataset-recorded survey label only; **not** a clinical diagnosis or imaging/pathology assessment.

---

## 2. Leakage-Free Preprocessing & Training Pipeline

Implemented in `training/common.py` and task scripts (`train_diabetes.py`, `train_heart.py`, `train_lung.py`):

1. **Deduplication:** Exact duplicate rows are dropped prior to splitting (`33` duplicates removed in `lung`; `0` in `diabetes` and `heart`) so identical records cannot span train and test sets.
2. **Train / Held-Out Test Split:** Stratified 80/20 split (`random_state=42`). The 20% test set is held out until model selection is complete.
3. **In-Fold Preprocessing (`ColumnTransformer` inside `Pipeline`):**
   - **Logistic Regression (`scale_numeric=True`):** Median imputation (plus `missing_values=0` imputation for Diabetes physiological columns `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) followed by `StandardScaler()`, and `most_frequent` + `OneHotEncoder(handle_unknown="ignore")` for categorical columns.
   - **Random Forest (`scale_numeric=False`):** Same imputation and one-hot encoding without unnecessary numeric scaling (`Section 6.2`).
4. **Hyperparameter Tuning & Model Comparison (nested CV):**
   - Candidates: `LogisticRegression(max_iter=5000, random_state=42)` and `RandomForestClassifier(n_estimators=300, random_state=42)`, each wrapped in a `GridSearchCV` scored by ROC-AUC (grids in `PARAM_GRIDS`, `training/common.py`):
     - Logistic Regression: `alpha` (= 1/C in scikit-learn 1.10) in `{0.01 … 100}`, `l1_ratio` in `{0 (L2), 0.5 (elastic net), 1 (L1)}`.
     - Random Forest: `max_depth` in `{None, 4, 8}`, `min_samples_leaf` in `{1, 2, 4, 8}`, `max_features` in `{sqrt, 0.5}`.
     - Each grid includes the earlier fixed baseline settings.
   - Class weighting is fixed per task, not tuned (`balanced` for lung; none for diabetes and heart).
   - Performance of the *tuned* models is estimated on the 80% training split with **nested stratified 5-fold CV**: the grid search is re-run inside each outer training fold, and the outer fold only scores the result. Reported metrics: Accuracy, Precision, Recall, Specificity, F1, ROC-AUC (mean ± std). Each outer fold's chosen hyperparameters are saved in `metrics.json`.
   - Selection uses mean nested-CV ROC-AUC (tie-break by F1 within `0.005`), avoiding accuracy-only selection.
5. **Final Evaluation & Artifacts:**
   - The grid search for the chosen model is re-run on the full 80% training split, the best pipeline is refitted there, and it is evaluated **once** on the 20% held-out test set. The test set is never used for tuning or selection.
   - Observed metrics are recorded in `app/models/<task>/metrics.json` and summarized in [reports/evaluation/model_comparison.md](../reports/evaluation/model_comparison.md).

---

## 3. Explainability (SHAP)

- **Local Explanations (`app/core/explain.py`):** Uses `shap.Explainer(..., algorithm="permutation")` on raw input columns with `shap.maskers.Independent` backed by `shap_background.csv` (100 sampled training rows). Categorical text fields (such as `GENDER`) are encoded/decoded transparently so grouped raw fields are explained directly via a waterfall plot and sorted contribution table.
- **Global Explanations (`training/common.py`, `app/core/ui.py`):** During training, bounded global SHAP values (up to 100 held-out test rows) are computed for the selected pipeline and saved as `shap_global_bar.png`, `shap_global_beeswarm.png`, and `shap_global_importance.json`, displayed inside each prediction page's model card.
- **Interpretation Caveat:** SHAP values quantify how features influenced the trained model's output relative to the background reference sample; they **do not** establish medical causation.

---

## 4. Research Integrity

- All metrics in `reports/evaluation/model_comparison.md` and `app/models/*/metrics.json` come directly from actual training runs on the audited local datasets.
- No external paper numbers or unverified metrics (such as XQS) are claimed.
