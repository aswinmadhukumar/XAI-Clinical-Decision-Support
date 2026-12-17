"""Run all three training scripts and generate the evaluation comparison report."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "app" / "models"
EVAL_DIR = ROOT / "reports" / "evaluation"


def _fmt_params(params: dict | None) -> str:
    if not params:
        return "fixed baseline"
    return ", ".join(f"`{k}={v}`" for k, v in params.items())


def build_evaluation_report() -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model Training & Evaluation Summary",
        "",
        "> **Disclaimer:** All metrics below are generated directly from the local training runs on public benchmark/survey datasets. They do not establish clinical validity or diagnostic safety.",
        "",
        "## Nested Cross-Validation (Stratified 5-Fold, Training Split Only)",
        "",
        "Each candidate is tuned with a ROC-AUC grid search inside every outer training fold, so these",
        "scores estimate the *tuned* model's performance without touching the held-out test set.",
        "",
        "| Task | Candidate | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    test_lines = [
        "",
        "## Held-Out Test Set (20% Stratified Split, Evaluated Once)",
        "",
        "| Task | Chosen Model | Selection Reason | Best Hyperparameters | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for task in ("diabetes", "heart", "lung"):
        report_path = MODELS_DIR / task / "metrics.json"
        if not report_path.exists():
            continue
        r = json.loads(report_path.read_text(encoding="utf-8"))
        for model_name, cv in r["cv_summary"].items():
            lines.append(
                f"| `{task}` | `{model_name}` | "
                f"{cv['accuracy_mean']:.3f} ± {cv['accuracy_std']:.3f} | "
                f"{cv['precision_mean']:.3f} ± {cv['precision_std']:.3f} | "
                f"{cv['recall_mean']:.3f} ± {cv['recall_std']:.3f} | "
                f"{cv['specificity_mean']:.3f} ± {cv['specificity_std']:.3f} | "
                f"{cv['f1_mean']:.3f} ± {cv['f1_std']:.3f} | "
                f"{cv['roc_auc_mean']:.3f} ± {cv['roc_auc_std']:.3f} |"
            )

        tm = r["test_metrics"]
        cm = tm["confusion_matrix"]["matrix"]
        test_lines.append(
            f"| `{task}` | `{r['chosen_model']}` | {r['selection_reason']} | "
            f"{_fmt_params(r.get('best_params'))} | "
            f"{tm['accuracy']:.3f} | {tm['precision']:.3f} | {tm['recall']:.3f} | "
            f"{tm['specificity']:.3f} | {tm['f1']:.3f} | {tm['roc_auc']:.3f} | `{cm}` |"
        )

    out_path = EVAL_DIR / "model_comparison.md"
    out_path.write_text("\n".join(lines + test_lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    here = Path(__file__).parent
    for script in ["train_diabetes.py", "train_heart.py", "train_lung.py"]:
        subprocess.run([sys.executable, str(here / script)], check=True)
    report_path = build_evaluation_report()
    print(f"Wrote evaluation summary: {report_path}")


if __name__ == "__main__":
    main()
