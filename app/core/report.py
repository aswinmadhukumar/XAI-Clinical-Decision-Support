"""Downloadable PDF report for one prediction (fpdf2 + a matplotlib SHAP chart)."""
import io
import re
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from fpdf import FPDF  # noqa: E402

from core.explain import _display_value, contribution_frame, plain_language_summary  # noqa: E402
from core.schemas import TASKS  # noqa: E402

DISCLAIMER_TEXT = (
    "Educational prototype, not a diagnostic tool. Outputs come from models trained on small public datasets "
    "and only estimate each dataset's recorded label. They must not be used to diagnose, rule out or treat any "
    "disease, and they do not replace assessment by a qualified healthcare professional."
)

TEAL = (15, 118, 110)
SLATE = (51, 65, 85)
MUTED = (100, 116, 139)

# The built-in PDF fonts are Latin-1 only; map the few other characters the app uses.
_REPLACE = {"—": "-", "–": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "≥": ">=", "≤": "<=", "…": "...",
            "✓": "", "•": "-", "→": "->"}


def _t(text) -> str:
    s = str(text)
    for a, b in _REPLACE.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def risk_band(proba: float) -> str:
    return "Low" if proba < 0.3 else ("Intermediate" if proba < 0.7 else "High")


def shap_chart_png(task_key: str, exp, max_display: int = 10) -> bytes:
    df = contribution_frame(task_key, exp).head(max_display).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.38 * len(df) + 1.0), dpi=160)
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in df["shap"]]
    ax.barh(df["label"], df["shap"] * 100, color=colors)
    ax.axvline(0, color="#64748b", linewidth=0.8)
    for y, v in enumerate(df["shap"] * 100):
        ax.text(v + (0.3 if v >= 0 else -0.3), y, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7, color="#334155")
    ax.set_xlabel("Contribution to model score (percentage points)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    lo, hi = ax.get_xlim()
    pad = (hi - lo) * 0.12
    ax.set_xlim(lo - pad, hi + pad)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


class _Report(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*TEAL)
        self.cell(0, 6, "XAI Clinical Decision Support - prediction report", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*TEAL)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*MUTED)
        self.multi_cell(0, 3.5, _t("Not a medical device. Do not use for diagnosis or treatment decisions. "
                                    f"Page {self.page_no()}/{{nb}}"), align="C")


def _heading(pdf: FPDF, text: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, _t(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*SLATE)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(226, 232, 240)


def build_pdf(
    task_key: str,
    inputs: dict,
    proba: float,
    predicted: int,
    threshold: float,
    exp,
    model_name: str = "unknown",
    created_at: str | None = None,
    record_id: int | None = None,
    username: str | None = None,
    is_placeholder: bool = False,
    counterfactual: dict | None = None,
) -> bytes:
    """Build the report and return its bytes."""
    task = TASKS[task_key]
    pdf = _Report(format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(16, 14, 16)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 10, _t(f"{task.title} prediction"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*MUTED)
    when = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = [f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", f"Prediction time {when.replace('T', ' ')[:16]} UTC"]
    if record_id is not None:
        meta.append(f"Record #{record_id}")
    if username:
        meta.append(f"User {username}")
    pdf.cell(0, 5, _t(" | ".join(meta)), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, _t(f"Model: {model_name} | Dataset: {task.dataset}"), new_x="LMARGIN", new_y="NEXT")

    # Disclaimer box
    pdf.ln(3)
    pdf.set_fill_color(254, 243, 199)
    pdf.set_draw_color(253, 230, 138)
    pdf.set_text_color(146, 64, 14)
    pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(0, 4.6, _t("Not a diagnosis. " + DISCLAIMER_TEXT), border=1, fill=True, padding=2.5)
    if is_placeholder:
        pdf.ln(1.5)
        pdf.set_fill_color(254, 226, 226)
        pdf.set_text_color(153, 27, 27)
        pdf.multi_cell(0, 4.6, "Placeholder model trained on random data: these outputs mean nothing.",
                       border=1, fill=True, padding=2.5)

    # Result
    _heading(pdf, "Result")
    label = task.positive_label if predicted else task.negative_label
    rows = [
        ("Model probability of positive label", f"{proba:.1%}"),
        ("Risk band (model score)", f"{risk_band(proba)} (bands: under 30%, 30-70%, 70% and over)"),
        ("Predicted dataset label", f"{'Positive' if predicted else 'Negative'}: {label}"),
        ("Decision threshold", f"{threshold:.0%} (positive when the score is at least this)"),
    ]
    with pdf.table(col_widths=(62, 116), text_align="LEFT", line_height=6, first_row_as_headings=False,
                   borders_layout="HORIZONTAL_LINES", cell_fill_mode="ROWS") as table:
        for k, v in rows:
            r = table.row()
            r.cell(_t(k))
            r.cell(_t(v))
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(0, 4.2, _t("The probability is the model's score for this dataset's recorded label. "
                              "It is not a personal risk estimate and not a diagnosis."))

    # Inputs
    _heading(pdf, "Inputs entered")
    with pdf.table(col_widths=(110, 68), text_align="LEFT", line_height=5.4,
                   borders_layout="HORIZONTAL_LINES", cell_fill_mode="ROWS") as table:
        head = table.row()
        head.cell("Input")
        head.cell("Value")
        for f in task.features:
            v = inputs.get(f.name)
            shown = _display_value(task_key, f.name, v) if v is not None else "-"
            unit = f" {f.unit}" if f.unit and f.kind == "number" and f.unit != "count" else ""
            r = table.row()
            r.cell(_t(f.label))
            r.cell(_t(f"{shown}{unit}"))

    # Explanation
    _heading(pdf, "Why the model gave this output (SHAP)")
    summary = re.sub(r"\*\*(.+?)\*\*", r"\1", plain_language_summary(task_key, exp, proba, threshold))
    pdf.multi_cell(0, 4.8, _t(summary))
    pdf.ln(2)
    png = shap_chart_png(task_key, exp)
    width = 150
    pdf.image(io.BytesIO(png), x=(pdf.w - width) / 2, w=width)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(0, 4.2, _t(
        "Red bars pushed the score up and blue bars pulled it down, in percentage points from the model's average "
        f"score on reference data ({float(exp.base_values):.0%}). SHAP explains the model, not the disease."),
        new_x="LMARGIN", new_y="NEXT")

    if counterfactual is not None:
        _counterfactual_section(pdf, task_key, counterfactual)

    if task.caveat:
        pdf.ln(1)
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(0, 4.2, _t(f"Dataset caveat: {task.caveat}"), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


def _counterfactual_section(pdf: FPDF, task_key: str, res: dict) -> None:
    from core.counterfactual import display, single_frame, summary_text

    _heading(pdf, "What would flip the label (counterfactual)")
    pdf.multi_cell(0, 4.8, _t(re.sub(r"\*\*(.+?)\*\*", r"\1", summary_text(task_key, res))), new_x="LMARGIN", new_y="NEXT")
    table = single_frame(task_key, res, top=6)
    if not table.empty:
        pdf.ln(1.5)
        with pdf.table(col_widths=(62, 36, 40, 40), text_align="LEFT", line_height=5.4,
                       borders_layout="HORIZONTAL_LINES", cell_fill_mode="ROWS") as t:
            head = t.row()
            for h in ("Input", "Current", "Would need", "New score"):
                head.cell(h)
            for r in table.itertuples(index=False):
                row = t.row()
                row.cell(_t(r[0]))
                row.cell(_t(r[1]))
                row.cell(_t(r[2]))
                row.cell(f"{r[4]:.0%}")
    elif res.get("path"):
        pdf.ln(1)
        for i, c in enumerate(res["path"], 1):
            pdf.multi_cell(0, 4.8, _t(f"{i}. {c.label}: {display(task_key, c.feature, c.original)} -> "
                                      f"{display(task_key, c.feature, c.new)} (score {c.proba:.0%})"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(*MUTED)
    pdf.multi_cell(0, 4.2, _t("A counterfactual shows how the model reacts to changed inputs. It is not advice on "
                              "how anyone should change their health."), new_x="LMARGIN", new_y="NEXT")


def report_filename(task_key: str, record_id: int | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    rid = f"-record{record_id}" if record_id is not None else ""
    return f"{task_key}-prediction{rid}-{stamp}.pdf"
