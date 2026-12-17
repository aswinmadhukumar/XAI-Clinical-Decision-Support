# Dataset Audit Report: UCI Cleveland Heart Disease Dataset

## 1. Provenance & File Metadata
- **Source:** UCI Machine Learning Repository — Heart Disease (Cleveland processed subset)
- **Source URL:** https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
- **Access Date (UTC):** 2026-12-12
- **Local File:** `datasets/raw/processed.cleveland.data`
- **SHA-256:** `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`
- **License:** CC BY 4.0 (UCI Machine Learning Repository)

## 2. Dimensions & Duplicates
- **Raw row count:** 303
- **Column count:** 14
- **Exact duplicate rows:** 0
- **Rows after exact deduplication:** 303

## 3. Target Definition & Class Counts
- **Target definition:** Raw `num` in `{0, 1, 2, 3, 4}` mapped to binary `target`: `0` (`num == 0`, no recorded angiographic narrowing >= 50%), `1` (`num in 1..4`)
- **Raw class counts:** `{'target=0': 164, 'target=1': 139}`
- **Deduplicated class counts:** `{'target=0': 164, 'target=1': 139}`
- **Class distribution plot:** `reports/figures/heart_class_distribution.png`

## 4. Feature Schema & Summary Statistics
| Column | Dtype | Missing (NaN) | Summary / Values |
|---|---|---:|---|
| `age` | `float64` | 0 | min=29, median=56, max=77, zeros=0 |
| `sex` | `float64` | 0 | min=0, median=1, max=1, zeros=97 |
| `cp` | `float64` | 0 | min=1, median=3, max=4, zeros=0 |
| `trestbps` | `float64` | 0 | min=94, median=130, max=200, zeros=0 |
| `chol` | `float64` | 0 | min=126, median=241, max=564, zeros=0 |
| `fbs` | `float64` | 0 | min=0, median=0, max=1, zeros=258 |
| `restecg` | `float64` | 0 | min=0, median=1, max=2, zeros=151 |
| `thalach` | `float64` | 0 | min=71, median=153, max=202, zeros=0 |
| `exang` | `float64` | 0 | min=0, median=0, max=1, zeros=204 |
| `oldpeak` | `float64` | 0 | min=0, median=0.8, max=6.2, zeros=99 |
| `slope` | `float64` | 0 | min=1, median=2, max=3, zeros=0 |
| `ca` | `float64` | 4 | min=0, median=0, max=3, zeros=176 |
| `thal` | `float64` | 2 | min=3, median=3, max=7, zeros=0 |
| `num` | `int64` | 0 | min=0, median=0, max=4, zeros=164 |

## 5. Invalid, Missing, or Unusual Values
- Raw `num` multi-class distribution (0–4): `{0: 164, 1: 55, 2: 36, 3: 35, 4: 13}`
- `?` missing values parsed as NaN: `{'ca': 4, 'thal': 2}`

## 6. Known Sampling & Representativeness Limitations
- Small sample size (303 records) collected from a single clinical center (Cleveland Clinic Foundation) in the 1980s.
- Missing values coded as `?` in `ca` and `thal`.
- Binary grouping collapses severity levels 1–4 into a single positive label.
