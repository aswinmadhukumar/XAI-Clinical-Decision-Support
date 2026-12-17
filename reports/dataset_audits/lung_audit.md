# Dataset Audit Report: Kaggle Lung Cancer Survey Dataset (via HuggingFace mirror)

## 1. Provenance & File Metadata
- **Source:** HuggingFace `nateraw/lung-cancer` mirror of Kaggle `nancyalaswad90/lung-cancer`
- **Source URL:** https://huggingface.co/datasets/nateraw/lung-cancer
- **Access Date (UTC):** 2026-12-12
- **Local File:** `datasets/raw/survey_lung_cancer.csv`
- **SHA-256:** `4ae438a5cfac3742491552749fedea29fb0a92680609d1c51dcfd9abcc9bea7a`
- **License:** CC-BY-NC-SA-4.0 (academic/non-commercial use)

## 2. Dimensions & Duplicates
- **Raw row count:** 309
- **Column count:** 16
- **Exact duplicate rows:** 33
- **Rows after exact deduplication:** 276

## 3. Target Definition & Class Counts
- **Target definition:** `LUNG_CANCER`: `'NO'` -> `0`, `'YES'` -> `1` (self-reported survey label only, NOT a clinical diagnosis)
- **Raw class counts:** `{'LUNG_CANCER=YES': 270, 'LUNG_CANCER=NO': 39}`
- **Deduplicated class counts:** `{'LUNG_CANCER=YES': 238, 'LUNG_CANCER=NO': 38}`
- **Class distribution plot:** `reports/figures/lung_class_distribution.png`

## 4. Feature Schema & Summary Statistics
| Column | Dtype | Missing (NaN) | Summary / Values |
|---|---|---:|---|
| `GENDER` | `object` | 0 | values={'M': 162, 'F': 147} |
| `AGE` | `int64` | 0 | min=21, median=62, max=87, zeros=0 |
| `SMOKING` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `YELLOW_FINGERS` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `ANXIETY` | `int64` | 0 | min=1, median=1, max=2, zeros=0 |
| `PEER_PRESSURE` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `CHRONIC DISEASE` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `FATIGUE` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `ALLERGY` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `WHEEZING` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `ALCOHOL CONSUMING` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `COUGHING` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `SHORTNESS OF BREATH` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `SWALLOWING DIFFICULTY` | `int64` | 0 | min=1, median=1, max=2, zeros=0 |
| `CHEST PAIN` | `int64` | 0 | min=1, median=2, max=2, zeros=0 |
| `LUNG_CANCER` | `object` | 0 | values={'YES': 270, 'NO': 39} |

## 5. Invalid, Missing, or Unusual Values
- Raw column names with trailing whitespace: `["'FATIGUE '", "'ALLERGY '"]`
- Unique coded values in symptom columns (1=No, 2=Yes): `All strictly {1, 2}`

## 6. Known Sampling & Representativeness Limitations
- Self-reported lifestyle and symptom survey answers rather than CT imaging, biopsy, or pathology records.
- Strong class imbalance (~87% YES) and duplicate rows that inflate naive splits if not deduplicated first.
- Provenance is an online survey dataset; outputs predict the survey label only and never diagnose cancer.
