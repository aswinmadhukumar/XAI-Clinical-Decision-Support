# Dataset Audit Report: Pima Indians Diabetes Dataset

## 1. Provenance & File Metadata
- **Source:** OpenML Dataset ID 37 (originally NIDDK / UCI Machine Learning Repository)
- **Source URL:** https://www.openml.org/d/37
- **Access Date (UTC):** 2026-12-12
- **Local File:** `datasets/raw/diabetes.csv`
- **SHA-256:** `123ce738f394095a201da0f65c5e174cdcb19cdf5ec1535aee65e2b0e1e2aae2`
- **License:** Public / Academic benchmark (UCI / NIDDK origin)

## 2. Dimensions & Duplicates
- **Raw row count:** 768
- **Column count:** 9
- **Exact duplicate rows:** 0
- **Rows after exact deduplication:** 768

## 3. Target Definition & Class Counts
- **Target definition:** `Outcome`: `0` = negative (no diabetes recorded), `1` = positive (diabetes recorded under WHO criteria)
- **Raw class counts:** `{'Outcome=0': 500, 'Outcome=1': 268}`
- **Deduplicated class counts:** `{'Outcome=0': 500, 'Outcome=1': 268}`
- **Class distribution plot:** `reports/figures/diabetes_class_distribution.png`

## 4. Feature Schema & Summary Statistics
| Column | Dtype | Missing (NaN) | Summary / Values |
|---|---|---:|---|
| `Pregnancies` | `int64` | 0 | min=0, median=3, max=17, zeros=111 |
| `Glucose` | `int64` | 0 | min=0, median=117, max=199, zeros=5 |
| `BloodPressure` | `int64` | 0 | min=0, median=72, max=122, zeros=35 |
| `SkinThickness` | `int64` | 0 | min=0, median=23, max=99, zeros=227 |
| `Insulin` | `int64` | 0 | min=0, median=30.5, max=846, zeros=374 |
| `BMI` | `float64` | 0 | min=0, median=32, max=67.1, zeros=11 |
| `DiabetesPedigreeFunction` | `float64` | 0 | min=0.078, median=0.3725, max=2.42, zeros=0 |
| `Age` | `int64` | 0 | min=21, median=29, max=81, zeros=0 |
| `Outcome` | `int64` | 0 | min=0, median=0, max=1, zeros=500 |

## 5. Invalid, Missing, or Unusual Values
- Zero values in physiological columns (treated as missing in pipeline): `{'Glucose': 5, 'BloodPressure': 35, 'SkinThickness': 227, 'Insulin': 374, 'BMI': 11}`

## 6. Known Sampling & Representativeness Limitations
- Small, single-population historical cohort (females >= 21 years of Pima Indian heritage near Phoenix, Arizona).
- Physiological zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI represent unrecorded measurements.
- Findings do not generalize to broader clinical populations without external validation.
