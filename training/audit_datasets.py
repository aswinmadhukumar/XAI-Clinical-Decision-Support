"""Audit the three independent datasets and generate reports and class-distribution plots.

Usage (from repository root):
    python training/audit_datasets.py
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "datasets" / "raw"
AUDIT_DIR = ROOT / "reports" / "dataset_audits"
FIG_DIR = ROOT / "reports" / "figures"

HEART_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

DIABETES_ZERO_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@dataclass(frozen=True)
class DatasetMeta:
    key: str
    title: str
    filename: str
    source_name: str
    source_url: str
    license_name: str
    target_desc: str
    limitations: list[str]


DATASETS = [
    DatasetMeta(
        key="diabetes",
        title="Pima Indians Diabetes Dataset",
        filename="diabetes.csv",
        source_name="OpenML Dataset ID 37 (originally NIDDK / UCI Machine Learning Repository)",
        source_url="https://www.openml.org/d/37",
        license_name="Public / Academic benchmark (UCI / NIDDK origin)",
        target_desc="`Outcome`: `0` = negative (no diabetes recorded), `1` = positive (diabetes recorded under WHO criteria)",
        limitations=[
            "Small, single-population historical cohort (females >= 21 years of Pima Indian heritage near Phoenix, Arizona).",
            "Physiological zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI represent unrecorded measurements.",
            "Findings do not generalize to broader clinical populations without external validation.",
        ],
    ),
    DatasetMeta(
        key="heart",
        title="UCI Cleveland Heart Disease Dataset",
        filename="processed.cleveland.data",
        source_name="UCI Machine Learning Repository — Heart Disease (Cleveland processed subset)",
        source_url="https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        license_name="CC BY 4.0 (UCI Machine Learning Repository)",
        target_desc="Raw `num` in `{0, 1, 2, 3, 4}` mapped to binary `target`: `0` (`num == 0`, no recorded angiographic narrowing >= 50%), `1` (`num in 1..4`)",
        limitations=[
            "Small sample size (303 records) collected from a single clinical center (Cleveland Clinic Foundation) in the 1980s.",
            "Missing values coded as `?` in `ca` and `thal`.",
            "Binary grouping collapses severity levels 1–4 into a single positive label.",
        ],
    ),
    DatasetMeta(
        key="lung",
        title="Kaggle Lung Cancer Survey Dataset (via HuggingFace mirror)",
        filename="survey_lung_cancer.csv",
        source_name="HuggingFace `nateraw/lung-cancer` mirror of Kaggle `nancyalaswad90/lung-cancer`",
        source_url="https://huggingface.co/datasets/nateraw/lung-cancer",
        license_name="CC-BY-NC-SA-4.0 (academic/non-commercial use)",
        target_desc="`LUNG_CANCER`: `'NO'` -> `0`, `'YES'` -> `1` (self-reported survey label only, NOT a clinical diagnosis)",
        limitations=[
            "Self-reported lifestyle and symptom survey answers rather than CT imaging, biopsy, or pathology records.",
            "Strong class imbalance (~87% YES) and duplicate rows that inflate naive splits if not deduplicated first.",
            "Provenance is an online survey dataset; outputs predict the survey label only and never diagnose cancer.",
        ],
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_raw(key: str, path: Path) -> tuple[pd.DataFrame, list[str]]:
    if key == "diabetes":
        df = pd.read_csv(path)
        return df, list(df.columns)
    if key == "heart":
        df = pd.read_csv(path, header=None, names=HEART_COLUMNS, na_values="?", skipinitialspace=True)
        return df, HEART_COLUMNS
    if key == "lung":
        df = pd.read_csv(path)
        raw_cols = list(df.columns)
        df.columns = df.columns.str.strip()
        return df, raw_cols
    raise ValueError(f"Unknown dataset key: {key}")


def _save_class_plot(key: str, title: str, raw_counts: dict[str, int], dedup_counts: dict[str, int]) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = list(raw_counts.keys())
    raw_vals = [raw_counts[k] for k in labels]
    dedup_vals = [dedup_counts.get(k, 0) for k in labels]

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6, 4))
    b1 = ax.bar([i - width / 2 for i in x], raw_vals, width, label="Raw rows", color="#3b82f6")
    b2 = ax.bar([i + width / 2 for i in x], dedup_vals, width, label="After exact dedup", color="#64748b")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Row count")
    ax.set_title(f"{title}\nClass Distribution")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / f"{key}_class_distribution.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def audit_one(meta: DatasetMeta) -> dict:
    path = RAW_DIR / meta.filename
    if not path.exists():
        raise FileNotFoundError(f"Missing raw dataset file: {path}")

    df, raw_cols = _load_raw(meta.key, path)
    sha256 = _sha256(path)
    access_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    dup_count = int(df.duplicated().sum())
    df_dedup = df.drop_duplicates().copy()

    # Target counts
    if meta.key == "diabetes":
        raw_t = df["Outcome"].value_counts().sort_index()
        dedup_t = df_dedup["Outcome"].value_counts().sort_index()
        raw_counts = {f"Outcome={k}": int(v) for k, v in raw_t.items()}
        dedup_counts = {f"Outcome={k}": int(v) for k, v in dedup_t.items()}
    elif meta.key == "heart":
        raw_t = (pd.to_numeric(df["num"]) > 0).astype(int).value_counts().sort_index()
        dedup_t = (pd.to_numeric(df_dedup["num"]) > 0).astype(int).value_counts().sort_index()
        raw_counts = {f"target={k}": int(v) for k, v in raw_t.items()}
        dedup_counts = {f"target={k}": int(v) for k, v in dedup_t.items()}
    else:
        raw_t = df["LUNG_CANCER"].astype(str).str.strip().str.upper().value_counts()
        dedup_t = df_dedup["LUNG_CANCER"].astype(str).str.strip().str.upper().value_counts()
        raw_counts = {f"LUNG_CANCER={k}": int(v) for k, v in raw_t.items()}
        dedup_counts = {f"LUNG_CANCER={k}": int(v) for k, v in dedup_t.items()}

    plot_path = _save_class_plot(meta.key, meta.title, raw_counts, dedup_counts)

    # Column profile
    col_lines = []
    for col in df.columns:
        s = df[col]
        na_cnt = int(s.isna().sum())
        if pd.api.types.is_numeric_dtype(s):
            zero_cnt = int((s == 0).sum())
            stats = f"min={s.min():.4g}, median={s.median():.4g}, max={s.max():.4g}, zeros={zero_cnt}"
        else:
            vc = s.astype(str).value_counts().to_dict()
            stats = f"values={vc}"
        col_lines.append(f"| `{col}` | `{s.dtype}` | {na_cnt} | {stats} |")

    unusual_notes = []
    if meta.key == "diabetes":
        zeros = {c: int((df[c] == 0).sum()) for c in DIABETES_ZERO_MISSING}
        unusual_notes.append(f"Zero values in physiological columns (treated as missing in pipeline): `{zeros}`")
    elif meta.key == "heart":
        num_breakdown = df["num"].value_counts().sort_index().to_dict()
        missing_cols = {c: int(v) for c, v in df.isna().sum().items() if v}
        unusual_notes.append(f"Raw `num` multi-class distribution (0–4): `{num_breakdown}`")
        unusual_notes.append(f"`?` missing values parsed as NaN: `{missing_cols}`")
    elif meta.key == "lung":
        whitespace_cols = [repr(c) for c in raw_cols if c != c.strip()]
        unusual_notes.append(f"Raw column names with trailing whitespace: `{whitespace_cols}`")
        symptom_vals = {
            c: sorted(df[c].dropna().unique().tolist())
            for c in df.columns if c not in ("GENDER", "AGE", "LUNG_CANCER")
        }
        unusual_notes.append(f"Unique coded values in symptom columns (1=No, 2=Yes): `{ {k: v for k, v in symptom_vals.items() if v != [1, 2]} or 'All strictly {1, 2}' }`")

    md = [
        f"# Dataset Audit Report: {meta.title}",
        "",
        "## 1. Provenance & File Metadata",
        f"- **Source:** {meta.source_name}",
        f"- **Source URL:** {meta.source_url}",
        f"- **Access Date (UTC):** {access_date}",
        f"- **Local File:** `datasets/raw/{meta.filename}`",
        f"- **SHA-256:** `{sha256}`",
        f"- **License:** {meta.license_name}",
        "",
        "## 2. Dimensions & Duplicates",
        f"- **Raw row count:** {len(df)}",
        f"- **Column count:** {df.shape[1]}",
        f"- **Exact duplicate rows:** {dup_count}",
        f"- **Rows after exact deduplication:** {len(df_dedup)}",
        "",
        "## 3. Target Definition & Class Counts",
        f"- **Target definition:** {meta.target_desc}",
        f"- **Raw class counts:** `{raw_counts}`",
        f"- **Deduplicated class counts:** `{dedup_counts}`",
        f"- **Class distribution plot:** `reports/figures/{plot_path.name}`",
        "",
        "## 4. Feature Schema & Summary Statistics",
        "| Column | Dtype | Missing (NaN) | Summary / Values |",
        "|---|---|---:|---|",
        *col_lines,
        "",
        "## 5. Invalid, Missing, or Unusual Values",
        *[f"- {n}" for n in unusual_notes],
        "",
        "## 6. Known Sampling & Representativeness Limitations",
        *[f"- {lim}" for lim in meta.limitations],
        "",
    ]

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = AUDIT_DIR / f"{meta.key}_audit.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    return {
        "key": meta.key,
        "rows_raw": len(df),
        "cols": df.shape[1],
        "duplicates": dup_count,
        "rows_dedup": len(df_dedup),
        "raw_counts": raw_counts,
        "dedup_counts": dedup_counts,
        "sha256": sha256,
        "report": str(report_path.relative_to(ROOT)),
        "plot": str(plot_path.relative_to(ROOT)),
    }


def main() -> None:
    for meta in DATASETS:
        res = audit_one(meta)
        print(f"[{res['key']}] rows={res['rows_raw']} cols={res['cols']} dup={res['duplicates']} "
              f"dedup_rows={res['rows_dedup']} raw={res['raw_counts']} dedup={res['dedup_counts']}")


if __name__ == "__main__":
    main()
