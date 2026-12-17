# Dataset Sources & Audit Status

> **Rule:** Never merge the three datasets into one training table. All three files below have been acquired, inspected, and audited in `reports/dataset_audits/`.

| Module | File | Authoritative Source & Access Date | License | Rows (Raw / Dedup) | Columns | Audit Report |
|---|---|---|---|---|---|---|
| **Diabetes** | `datasets/raw/diabetes.csv` | OpenML Dataset ID 37 (`diabetes`, originally NIDDK / UCI Pima Indians Diabetes Database), accessed `2026-12-12` | Public / Academic benchmark | 768 / 768 | 9 | [diabetes_audit.md](../reports/dataset_audits/diabetes_audit.md) |
| **Heart Disease** | `datasets/raw/processed.cleveland.data` | UCI Machine Learning Repository (`https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`), accessed `2026-12-12` | CC BY 4.0 | 303 / 303 | 14 | [heart_audit.md](../reports/dataset_audits/heart_audit.md) |
| **Lung Cancer (Survey)** | `datasets/raw/survey_lung_cancer.csv` | HuggingFace `nateraw/lung-cancer` mirror of Kaggle `nancyalaswad90/lung-cancer`, accessed `2026-12-12` | CC-BY-NC-SA-4.0 | 309 / 276 (33 duplicates) | 16 | [lung_audit.md](../reports/dataset_audits/lung_audit.md) |

---

## Verified Audit Highlights

1. **Diabetes (`datasets/raw/diabetes.csv`)**
   - SHA-256: `123ce738f394095a201da0f65c5e174cdcb19cdf5ec1535aee65e2b0e1e2aae2`
   - Columns: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`, `Outcome`.
   - Class counts: `Outcome = 0`: `500`, `Outcome = 1`: `268`.
   - Physiological zeros (treated as missing and median-imputed inside training folds): `Glucose=5`, `BloodPressure=35`, `SkinThickness=227`, `Insulin=374`, `BMI=11`. (`Pregnancies=0` is kept as valid.)

2. **Heart Disease (`datasets/raw/processed.cleveland.data`)**
   - SHA-256: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`
   - Columns (14, no header in raw UCI file): `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `num`.
   - `?` missing values: `ca=4`, `thal=2`.
   - Target mapping: `num = 0` (`164`) -> `0`; `num` in `1..4` (`55 + 36 + 35 + 13 = 139`) -> `1`.

3. **Lung Cancer Survey (`datasets/raw/survey_lung_cancer.csv`)**
   - SHA-256: `4ae438a5cfac3742491552749fedea29fb0a92680609d1c51dcfd9abcc9bea7a`
   - Columns (16; trailing spaces on `'FATIGUE '` and `'ALLERGY '` stripped on load): `GENDER`, `AGE`, `SMOKING`, `YELLOW_FINGERS`, `ANXIETY`, `PEER_PRESSURE`, `CHRONIC DISEASE`, `FATIGUE`, `ALLERGY`, `WHEEZING`, `ALCOHOL CONSUMING`, `COUGHING`, `SHORTNESS OF BREATH`, `SWALLOWING DIFFICULTY`, `CHEST PAIN`, `LUNG_CANCER`.
   - Symptom coding verified strictly `{1, 2}` (`1` = No, `2` = Yes). `GENDER` strictly `{'M': 162, 'F': 147}`.
   - Class counts: Raw `YES=270, NO=39`; after dropping 33 exact duplicate rows: `YES=238, NO=38`.
   - **Important limitation:** Self-reported survey label only; not equivalent to CT scans, pathology, or clinical lung cancer diagnosis.
