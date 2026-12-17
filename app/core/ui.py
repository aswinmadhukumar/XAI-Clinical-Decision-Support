"""Shared UI pieces: theme CSS, headers, disclaimers, metric cards, risk gauge,
prediction form, result block, SHAP/LIME explanations, what-if analysis, PDF
report buttons, and model-performance charts."""
import html
import json
import logging
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from core import db
from core.auth import current_user
from core.counterfactual import counterfactuals, display as cf_display, single_frame, summary_text
from core.explain import contribution_table, explain, plain_language_summary, shap_bar_chart, waterfall_figure
from core.lime_explain import agreement_summary, comparison_chart, comparison_frame, explain_lime, lime_bar_chart
from core.models import ModelArtifactError, get_threshold, label_for, load_bundle, model_dir, predict
from core.report import build_pdf, report_filename
from core.samples import SAMPLE_LABELS, sample_records
from core.schemas import TASKS

logger = logging.getLogger("xai_cds.ui")

DISCLAIMER = (
    "**Educational prototype, not a diagnostic tool.** Outputs come from models trained on small public "
    "datasets and only estimate each dataset's recorded label. They must not be used to diagnose, rule out "
    "or treat any disease, and they do not replace assessment by a qualified healthcare professional."
)

PAGES = {"diabetes": "views/diabetes.py", "heart": "views/heart.py", "lung": "views/lung.py"}

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall (sensitivity)",
    "specificity": "Specificity",
    "f1": "F1-score",
}
METRIC_HELP = {
    "roc_auc": "How well the model ranks positive records above negative ones (0.5 = chance, 1.0 = perfect).",
    "accuracy": "Share of held-out test records the model labelled correctly.",
    "precision": "Of the records the model called positive, the share that really were positive.",
    "recall": "Of the truly positive records, the share the model caught.",
    "specificity": "Of the truly negative records, the share the model correctly called negative.",
    "f1": "Balance of precision and recall (their harmonic mean).",
}
MODEL_NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}
MODEL_COLORS = {"Logistic Regression": "#0ea5e9", "Random Forest": "#0f766e"}

CSS = """
<style>
:root {
  --xai-ink: #0f172a; --xai-muted: #64748b; --xai-line: #e5e7eb; --xai-card: #ffffff;
  --xai-teal: #0f766e; --xai-teal-soft: #ecfdf8; --xai-display: "Coolvetica", "Montserrat", "Inter", sans-serif;
}
/* Open letter spacing for readability. Icon fonts are reset: spacing breaks their ligatures. */
.stApp {letter-spacing: 0.02em; word-spacing: 0.04em;}
.stApp input, .stApp textarea, .stApp button, .stApp [data-baseweb="select"] {letter-spacing: 0.02em;}
[data-testid="stIconMaterial"], .stApp [class*="material-symbols"] {letter-spacing: normal !important; word-spacing: normal !important;}
.block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px;}
h1, h2, h3, h4, .xai-display {font-family: var(--xai-display) !important; letter-spacing: 0.035em !important; word-spacing: 0.08em; color: var(--xai-ink);}
h2, h3 {margin-top: 0.6rem;}
[data-testid="stHeadingWithActionElements"] h3 {font-size: 1.3rem;}

/* Cards: metrics and bordered containers */
[data-testid="stMetric"] {
  background: var(--xai-card); border: 1px solid var(--xai-line); border-radius: 14px; padding: 0.85rem 1rem;
}
[data-testid="stMetricLabel"] p {
  font-size: 0.8rem; color: var(--xai-muted); letter-spacing: 0.01em; font-weight: 600;
}
[data-testid="stMetricLabel"] .stMarkdownEllipsis, [data-testid="stMetricLabel"] p {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stPageLink"] a span, [data-testid="stPageLink"] a p, [data-testid="stPageLink"] .stMarkdownEllipsis {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
[data-testid="stMetricValue"] {font-size: 1.55rem; font-family: var(--xai-display); letter-spacing: 0.02em;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][class*="border"] {border-radius: 16px;}
div[data-testid="stForm"] {border: none; padding: 0;}

/* Buttons and tabs */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button, [data-testid="stPopover"] button {
  font-weight: 600; letter-spacing: 0.01em; transition: transform 0.08s ease, box-shadow 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  transform: translateY(-1px); box-shadow: 0 4px 14px rgba(15, 118, 110, 0.14);
}
.stTabs [data-baseweb="tab-list"] {gap: 1.4rem; border-bottom: 1px solid var(--xai-line);}
.stTabs [data-baseweb="tab"] {padding-left: 0; padding-right: 0; font-weight: 600;}
[data-testid="stAlert"] {border-radius: 12px;}

/* Sidebar */
[data-testid="stSidebarNav"] a span {font-weight: 500;}
[data-testid="stSidebarNavSeparator"] {display: none;}
.xai-brand {display: flex; align-items: center; gap: 0.6rem; margin: 0.2rem 0 0.4rem 0;}
.xai-brand .mark {
  width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; color: #fff; font-weight: 800;
  background: linear-gradient(135deg, #0f766e, #0ea5e9); font-family: var(--xai-display); font-size: 0.95rem;
}
.xai-brand .name {font-family: var(--xai-display); font-weight: 700; font-size: 1.02rem; line-height: 1.1; color: var(--xai-ink);}
.xai-brand .tag {font-size: 0.72rem; color: var(--xai-muted); letter-spacing: 0.04em;}
.xai-user {
  display: flex; align-items: center; gap: 0.6rem; background: #f6f8f9; border: 1px solid var(--xai-line);
  border-radius: 12px; padding: 0.55rem 0.7rem; margin: 0.4rem 0 0.6rem 0;
}
.xai-user .avatar {
  width: 30px; height: 30px; border-radius: 50%; background: var(--xai-teal-soft); color: var(--xai-teal);
  display: grid; place-items: center; font-weight: 700; font-size: 0.85rem; border: 1px solid #a7f3d0;
}
.xai-user .who {font-weight: 600; font-size: 0.88rem; color: var(--xai-ink); line-height: 1.1;}
.xai-user .role {font-size: 0.72rem; color: var(--xai-muted);}
.xai-side-note {font-size: 0.74rem; color: var(--xai-muted); line-height: 1.45;}

/* Hero and page headers */
.xai-hero {
  position: relative; overflow: hidden; background: var(--xai-card); border: 1px solid var(--xai-line);
  border-radius: 20px; padding: 1.7rem 1.9rem; margin-bottom: 1.1rem;
}
.xai-hero::after {
  content: ""; position: absolute; right: -80px; top: -90px; width: 300px; height: 300px; border-radius: 50%;
  background: radial-gradient(circle, rgba(14,165,233,0.16) 0%, rgba(15,118,110,0.10) 45%, rgba(255,255,255,0) 70%);
}
.xai-eyebrow {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: var(--xai-teal);
  margin-bottom: 0.35rem;
}
.xai-hero h1 {font-size: 2.15rem; margin: 0 0 0.35rem 0; padding: 0; line-height: 1.12;}
.xai-hero h1 .accent {
  background: linear-gradient(90deg, #0f766e, #0ea5e9); -webkit-background-clip: text; background-clip: text;
  color: transparent;
}
.xai-hero p {color: var(--xai-muted); margin: 0; font-size: 1rem; max-width: 760px; position: relative; z-index: 1;}
.xai-page-head {display: flex; align-items: center; gap: 0.85rem; margin-bottom: 0.25rem;}
.xai-page-head .icon {
  font-size: 1.45rem; line-height: 1; width: 48px; height: 48px; display: grid; place-items: center;
  background: var(--xai-card); border: 1px solid var(--xai-line); border-radius: 14px;
}
.xai-page-head h1 {margin: 0; padding: 0; font-size: 2rem; line-height: 1.15;}
.xai-sub {color: var(--xai-muted); margin: 0.15rem 0 1rem 0; font-size: 0.98rem; max-width: 820px;}

/* Chips, empty states, callouts */
.xai-chip {
  display: inline-block; padding: 0.16rem 0.62rem; border-radius: 999px; font-size: 0.76rem;
  font-weight: 600; margin: 0 0.35rem 0.25rem 0; border: 1px solid transparent;
}
.xai-chip.teal {background: #ecfdf8; color: #0f5f58; border-color: #a7f3d0;}
.xai-chip.slate {background: #f3f5f7; color: #334155; border-color: #e5e7eb;}
.xai-chip.red {background: #fff1f2; color: #9f1239; border-color: #fecdd3;}
.xai-chip.blue {background: #eff6ff; color: #1e40af; border-color: #bfdbfe;}
.xai-chip.amber {background: #fffbeb; color: #92400e; border-color: #fde68a;}
.xai-empty {
  text-align: center; border: 1px dashed #cbd5e1; border-radius: 16px; padding: 2.2rem 1rem;
  background: var(--xai-card); color: var(--xai-muted);
}
.xai-empty .icon {font-size: 2.2rem;}
.xai-empty h4 {margin: 0.4rem 0 0.2rem 0;}
.xai-summary {
  background: var(--xai-teal-soft); border: 1px solid #a7f3d0; border-left: 4px solid var(--xai-teal);
  border-radius: 12px; padding: 0.95rem 1.1rem; color: #134e4a; line-height: 1.6;
}
.xai-compare {
  background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #f59e0b;
  border-radius: 12px; padding: 0.95rem 1.1rem; color: #78350f; line-height: 1.6;
}
.xai-cf {
  background: #f5f7ff; border: 1px solid #c7d2fe; border-left: 4px solid #6366f1;
  border-radius: 12px; padding: 0.95rem 1.1rem; color: #312e81; line-height: 1.6;
}
.xai-gauge {text-align: center;}
.xai-step {display: flex; gap: 0.7rem; align-items: flex-start; margin: 0.35rem 0;}
.xai-step .n {
  flex: 0 0 26px; height: 26px; border-radius: 50%; background: var(--xai-ink); color: #fff; font-size: 0.78rem;
  font-weight: 700; display: grid; place-items: center; font-family: var(--xai-display);
}
.xai-step .t {font-size: 0.93rem; color: var(--xai-ink); padding-top: 0.15rem;}
.xai-footer {color: #94a3b8; font-size: 0.76rem; margin-top: 2.4rem; border-top: 1px solid var(--xai-line); padding-top: 0.8rem;}
</style>
"""


# ---- Layout helpers ----------------------------------------------------------

def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, eyebrow: str = "", accent: str = "") -> None:
    """Large page intro card. `accent` is appended to the title in the gradient colour."""
    eyebrow_html = f'<div class="xai-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    accent_html = f' <span class="accent">{html.escape(accent)}</span>' if accent else ""
    st.markdown(
        f'<div class="xai-hero">{eyebrow_html}<h1>{html.escape(title)}{accent_html}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def sidebar_brand(user: dict) -> None:
    """The signed-in user card for the sidebar (the logo comes from st.logo in app.py)."""
    role = "Administrator" if user.get("role") == "admin" else "User"
    name = str(user.get("username", ""))
    initial = html.escape(name[:1].upper() or "?")
    st.markdown(
        f'<div class="xai-user"><div class="avatar">{initial}</div><div><div class="who">{html.escape(name)}</div>'
        f'<div class="role">{role}</div></div></div>',
        unsafe_allow_html=True,
    )


def steps(items: list[str]) -> None:
    """A numbered list of short steps, rendered as small circles with text."""
    st.markdown(
        "".join(f'<div class="xai-step"><div class="n">{i}</div><div class="t">{_md_bold(t)}</div></div>'
                for i, t in enumerate(items, 1)),
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    icon_html = f'<span class="icon">{icon}</span>' if icon else ""
    st.markdown(f'<div class="xai-page-head">{icon_html}<h1>{html.escape(title)}</h1></div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="xai-sub">{html.escape(subtitle)}</p>', unsafe_allow_html=True)


def chip(text: str, tone: str = "slate") -> str:
    return f'<span class="xai-chip {tone}">{html.escape(text)}</span>'


def chips(*items: tuple[str, str]) -> None:
    st.markdown("".join(chip(t, tone) for t, tone in items), unsafe_allow_html=True)


def empty_state(title: str, body: str = "", icon: str = "🗂️") -> None:
    st.markdown(
        f'<div class="xai-empty"><div class="icon">{icon}</div><h4>{html.escape(title)}</h4>'
        f"<div>{html.escape(body)}</div></div>",
        unsafe_allow_html=True,
    )


def disclaimer_banner() -> None:
    st.warning(DISCLAIMER, icon="⚠️")


def footer() -> None:
    st.markdown(
        '<div class="xai-footer">Explainable AI Clinical Decision Support · BCA academic prototype · '
        "Not a medical device. Do not use for diagnosis or treatment decisions.</div>",
        unsafe_allow_html=True,
    )


def require_user() -> dict:
    user = current_user()
    if user is None:
        st.error("Please sign in to continue.")
        st.stop()
    return user


def safe_bundle(task_key: str) -> tuple[dict | None, str | None]:
    """Load a model bundle, returning (bundle, error message) without raising."""
    try:
        bundle = load_bundle(task_key)
    except ModelArtifactError as exc:
        logger.exception("Failed loading model bundle for task=%s", task_key)
        return None, f"Model files are invalid: {exc}"
    except Exception:  # noqa: BLE001 - surface a safe message, log the detail
        logger.exception("Unexpected error loading model bundle for task=%s", task_key)
        return None, "The model could not be loaded. Check the server logs."
    if bundle is None:
        return None, "No trained model found. Run the training scripts to create it."
    return bundle, None


def placeholder_notice(bundle: dict) -> None:
    if bundle["meta"].get("is_placeholder"):
        st.error(
            "**Placeholder model.** This model was trained on randomly generated data so the app can be "
            "demonstrated end to end. Its outputs and explanations mean nothing yet. Replace it by running "
            "the training scripts once the real dataset is downloaded.",
            icon="🧪",
        )


# ---- Metric cards ------------------------------------------------------------

def fmt_metric(v) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"


def metric_cards(metrics: dict, keys=("roc_auc", "accuracy", "recall", "specificity", "precision", "f1"),
                 per_row: int = 3) -> None:
    keys = [k for k in keys if k in metrics]
    for start in range(0, len(keys), per_row):
        cols = st.columns(per_row)
        for col, k in zip(cols, keys[start:start + per_row]):
            col.metric(METRIC_LABELS[k], fmt_metric(metrics.get(k)), help=METRIC_HELP.get(k))


# ---- Risk gauge --------------------------------------------------------------

def _arc(cx, cy, r, f0, f1) -> str:
    a0, a1 = math.pi * (1 - f0), math.pi * (1 - f1)
    x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    return f"M {x0:.1f} {y0:.1f} A {r} {r} 0 0 1 {x1:.1f} {y1:.1f}"


def gauge_svg(proba: float, threshold: float = 0.5) -> str:
    """Semicircular gauge for a model probability, with the decision threshold marked."""
    p = min(max(float(proba), 0.0), 1.0)
    cx, cy, r = 120, 115, 90
    bands = [(0.0, 0.3, "#22c55e"), (0.3, 0.7, "#f59e0b"), (0.7, 1.0, "#ef4444")]
    arcs = "".join(
        f'<path d="{_arc(cx, cy, r, a, b)}" stroke="{c}" stroke-width="20" fill="none" opacity="0.9"/>'
        for a, b, c in bands
    )
    ang = math.pi * (1 - p)
    nx, ny = cx + (r - 22) * math.cos(ang), cy - (r - 22) * math.sin(ang)
    ta = math.pi * (1 - threshold)
    t0 = (cx + (r - 14) * math.cos(ta), cy - (r - 14) * math.sin(ta))
    t1 = (cx + (r + 14) * math.cos(ta), cy - (r + 14) * math.sin(ta))
    band = "Low" if p < 0.3 else ("Intermediate" if p < 0.7 else "High")
    return f"""
<div class="xai-gauge">
<svg viewBox="0 0 240 150" width="100%" style="max-width:320px" role="img"
     aria-label="Model score {p:.0%}, {band.lower()} band">
  {arcs}
  <line x1="{t0[0]:.1f}" y1="{t0[1]:.1f}" x2="{t1[0]:.1f}" y2="{t1[1]:.1f}" stroke="#0f172a" stroke-width="2"
        stroke-dasharray="3 2"/>
  <text x="{t1[0]:.1f}" y="{t1[1] - 4:.1f}" font-size="9" text-anchor="middle" fill="#334155">threshold</text>
  <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0f172a" stroke-width="4" stroke-linecap="round"/>
  <circle cx="{cx}" cy="{cy}" r="7" fill="#0f172a"/>
  <text x="{cx}" y="{cy + 30}" font-size="26" font-weight="700" text-anchor="middle" fill="#0f172a">{p:.0%}</text>
  <text x="{cx - r}" y="{cy + 16}" font-size="10" text-anchor="middle" fill="#64748b">0%</text>
  <text x="{cx + r}" y="{cy + 16}" font-size="10" text-anchor="middle" fill="#64748b">100%</text>
</svg>
<div style="font-size:0.85rem;color:#475569;margin-top:-0.2rem">{band} model score</div>
</div>"""


# ---- Model card on prediction pages -----------------------------------------

def model_strip(task_key: str, bundle: dict) -> None:
    task = TASKS[task_key]
    meta = bundle["meta"]
    with st.container(border=True):
        c1, c2 = st.columns([2, 3])
        with c1:
            st.markdown("**Model in use**")
            chips(
                (meta.get("model_name", "unknown"), "teal"),
                (f"{meta.get('rows_used') or '?'} records", "slate"),
                (f"target: {task.target}", "slate"),
                (f"threshold {get_threshold(task_key):.0%}", "amber" if get_threshold(task_key) != 0.5 else "slate"),
            )
            st.caption(task.dataset)
            st.page_link("views/performance.py", label="Full evaluation & LR vs RF comparison",
                         icon=":material/monitoring:")
            st.page_link("views/thresholds.py", label="Threshold & calibration", icon=":material/tune:")
        with c2:
            m = meta.get("metrics") or {}
            if m and not meta.get("is_placeholder"):
                cols = st.columns(3)
                for col, k in zip(cols, ("roc_auc", "recall", "specificity")):
                    col.metric(METRIC_LABELS[k], fmt_metric(m.get(k)), help=METRIC_HELP[k])
                st.caption("Held-out test-set metrics for the chosen model.")
            else:
                st.caption("No evaluation metrics available for this model.")


# ---- Prediction form ---------------------------------------------------------

def _input_widget(task_key: str, feat):
    key = f"{task_key}_{feat.name}"
    # When a preset has put a value in session state, the widget must not also get a default value.
    preset = key in st.session_state
    if feat.kind == "select":
        values = list(feat.options.keys())
        return st.selectbox(
            feat.label,
            values,
            format_func=lambda v: feat.options[v],
            key=key,
            help=feat.help or None,
            **({} if preset else {"index": values.index(feat.default)}),
        )
    is_int = all(isinstance(x, int) for x in (feat.min, feat.max, feat.default, feat.step) if x is not None)
    cast = int if is_int else float
    rng = f" Allowed range: {feat.min:g} to {feat.max:g}." if feat.min is not None and feat.max is not None else ""
    return st.number_input(
        feat.label,
        min_value=cast(feat.min),
        max_value=cast(feat.max),
        step=cast(feat.step),
        key=key,
        help=(feat.help + rng).strip() or None,
        **({} if preset else {"value": cast(feat.default)}),
    )


def _apply_values(task_key: str, values: dict) -> None:
    """Callback: write a full set of input values into the form's widget state."""
    for feat in TASKS[task_key].features:
        v = values[feat.name]
        if feat.kind == "number":
            is_int = all(isinstance(x, int) for x in (feat.min, feat.max, feat.default, feat.step) if x is not None)
            v = int(v) if is_int else float(v)
        st.session_state[f"{task_key}_{feat.name}"] = v
    st.session_state[f"{task_key}_preset_note"] = values.get("_note")


def preset_bar(task_key: str) -> None:
    """Buttons that fill the form with defaults or a real held-out record."""
    task = TASKS[task_key]
    samples = sample_records(task_key, get_threshold(task_key))
    defaults = {f.name: f.default for f in task.features}
    cols = st.columns([1.1, 1, 1, 1])
    cols[0].button("Reset to defaults", icon=":material/restart_alt:", key=f"{task_key}_preset_default",
                   on_click=_apply_values, args=(task_key, {**defaults, "_note": None}), width="stretch")
    for col, kind in zip(cols[1:], SAMPLE_LABELS):
        sample = samples.get(kind)
        note = None
        if sample:
            truth = task.positive_label if sample["label"] else task.negative_label
            note = f"Loaded a {SAMPLE_LABELS[kind].lower()} from the held-out test set. Recorded label: {truth}."
        col.button(SAMPLE_LABELS[kind], key=f"{task_key}_preset_{kind}", disabled=sample is None,
                   icon=":material/person_search:", width="stretch",
                   help="A real record from the held-out test set (never used for training)." if sample
                   else "Dataset file not available, so sample records cannot be loaded.",
                   on_click=_apply_values,
                   args=(task_key, {**(sample["inputs"] if sample else defaults), "_note": note}))
    note = st.session_state.get(f"{task_key}_preset_note")
    if note:
        st.caption(f"ℹ️ {note}")


def prediction_form(task_key: str) -> tuple[dict, bool] | None:
    task = TASKS[task_key]
    with st.form(f"{task_key}_form", border=False):
        inputs = {}
        for title, feats in task.form_groups():
            with st.container(border=True):
                st.markdown(f"**{title}**")
                cols = st.columns(3)
                for i, feat in enumerate(feats):
                    with cols[i % 3]:
                        inputs[feat.name] = _input_widget(task_key, feat)
        consent = st.checkbox(
            "Consent to save entered feature values with this history record (optional — needed only to re-run SHAP later)",
            value=False,
            key=f"{task_key}_consent_store",
            help="By default only the result is saved. Tick this to also store the values you entered, "
                 "so you can reopen the explanation from your history.",
        )
        submitted = st.form_submit_button("Run prediction", type="primary", icon=":material/play_arrow:")
    return (inputs, bool(consent)) if submitted else None


# ---- Result and explanation --------------------------------------------------

def show_result(task_key: str, proba: float, predicted: int, threshold: float = 0.5) -> None:
    task = TASKS[task_key]
    label = task.positive_label if predicted else task.negative_label
    g, m = st.columns([1, 1.3])
    with g:
        st.markdown(gauge_svg(proba, threshold), unsafe_allow_html=True)
    with m:
        c1, c2 = st.columns(2)
        c1.metric("Model probability of positive label", f"{proba:.1%}",
                  help="The model's score for the positive dataset label. It is not a personal risk estimate.")
        c2.metric("Predicted dataset label", "Positive" if predicted else "Negative",
                  help=f"Positive when the score is at least {threshold:.0%}.")
        chips((label, "red" if predicted else "blue"))
        st.caption(
            f"Decision threshold {threshold:.0%}. A probability is the model's score on this dataset's label, "
            "not a personal risk and not a diagnosis."
        )


def _model_version(task_key: str) -> float:
    path = model_dir(task_key) / "pipeline.joblib"
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False, max_entries=256)
def _cached_shap(task_key: str, inputs_json: str, version: float):
    return explain(task_key, json.loads(inputs_json))


@st.cache_data(show_spinner=False, max_entries=256)
def _cached_lime(task_key: str, inputs_json: str, version: float):
    return explain_lime(task_key, json.loads(inputs_json))


@st.cache_data(show_spinner=False, max_entries=256)
def _cached_cf(task_key: str, inputs_json: str, threshold: float, include_fixed: bool, version: float):
    return counterfactuals(task_key, json.loads(inputs_json), threshold=threshold, include_fixed=include_fixed)


def cf_for(task_key: str, inputs: dict, threshold: float, include_fixed: bool = False) -> dict:
    return _cached_cf(task_key, json.dumps(inputs, sort_keys=True, default=str), float(threshold), include_fixed,
                      _model_version(task_key))


def shap_for(task_key: str, inputs: dict):
    """SHAP explanation, cached per input set and model version (what-if reruns stay fast)."""
    return _cached_shap(task_key, json.dumps(inputs, sort_keys=True, default=str), _model_version(task_key))


def lime_for(task_key: str, inputs: dict) -> dict:
    return _cached_lime(task_key, json.dumps(inputs, sort_keys=True, default=str), _model_version(task_key))


def _shap_tab(task_key: str, exp) -> None:
    st.altair_chart(shap_bar_chart(task_key, exp), width="stretch")
    st.caption(
        "Red bars pushed the score up and blue bars pulled it down, measured in percentage points from the model's "
        f"average score on reference data ({float(exp.base_values):.0%}). SHAP explains the model, not the disease."
    )
    with st.expander("Detailed SHAP table and waterfall plot"):
        st.dataframe(
            contribution_table(task_key, exp),
            hide_index=True,
            width="stretch",
            column_config={"SHAP value": st.column_config.NumberColumn(format="%.3f")},
        )
        st.pyplot(waterfall_figure(task_key, exp), clear_figure=True)


def _lime_tab(lime_res: dict) -> None:
    st.altair_chart(lime_bar_chart(lime_res), width="stretch")
    st.caption(
        "LIME scores thousands of slightly changed copies of this record and fits a simple local rule to them. "
        "Each bar is the weight of one rule, such as a value range or category, in percentage points of the model "
        f"score. Local fit R² {lime_res['score']:.2f} (closer to 1 means the simple rule tracks the model well)."
    )
    with st.expander("Detailed LIME table"):
        table = lime_res["frame"][["label", "condition", "lime"]].rename(
            columns={"label": "Your input", "condition": "LIME rule", "lime": "LIME weight"})
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={"LIME weight": st.column_config.NumberColumn(format="%+.3f")})


def _compare_tab(task_key: str, exp, lime_res: dict) -> None:
    cmp = comparison_frame(task_key, exp, lime_res)
    st.markdown(f'<div class="xai-compare">{_md_bold(agreement_summary(task_key, cmp, lime_res))}</div>',
                unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("**Side by side: each method's share of total influence**")
        st.altair_chart(comparison_chart(cmp), width="stretch")
    with right:
        st.markdown("**Ranks and agreement**")
        table = cmp[["label", "shap_rank", "lime_rank", "agreement"]].rename(columns={
            "label": "Input", "shap_rank": "SHAP", "lime_rank": "LIME", "agreement": "Agreement"})
        table["Input"] = table["Input"].str.split(" = ").str[0]
        st.dataframe(table, hide_index=True, width="stretch", height=min(36 * len(table) + 40, 460))
    st.caption(
        "Shares are each input's signed weight divided by the sum of absolute weights for that method, so the two "
        "methods can be compared on one scale. Agreement ignores inputs with less than 0.5 points of effect."
    )


def _counterfactual_tab(task_key: str, inputs: dict, threshold: float, key: str) -> None:
    include_fixed = st.toggle("Also change inputs a person cannot change (age, sex, pregnancies, family history)",
                              value=False, key=f"cf_fixed_{key}")
    try:
        with st.spinner("Searching for the smallest changes that flip the label..."):
            res = cf_for(task_key, inputs, threshold, include_fixed)
    except Exception:  # noqa: BLE001
        logger.exception("Counterfactual search failed for task=%s", task_key)
        st.error("The counterfactual search could not be run for this record.")
        return
    st.markdown(f'<div class="xai-cf">{_md_bold(summary_text(task_key, res))}</div>', unsafe_allow_html=True)
    st.write("")
    table = single_frame(task_key, res)
    if not table.empty:
        st.markdown("**Single changes that would flip the label** (closest first)")
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "New score": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0)})
    elif res["path"]:
        st.markdown("**Changing several inputs together**" + ("" if res["path_flips"] else " (label still not flipped)"))
        steps([f"**{c.label.split(' (')[0]}**: {cf_display(task_key, c.feature, c.original)} → "
               f"**{cf_display(task_key, c.feature, c.new)}** · score now {c.proba:.0%}" for c in res["path"]])
    note = f"Left out: {', '.join(res['excluded'])}. " if res["excluded"] else ""
    st.caption(
        f"{note}Values are searched inside the range seen in the model's training data (2nd to 98th percentile) and "
        "'not measured' zeros are never suggested. A counterfactual shows how the model reacts, not how anyone "
        "should change their health."
    )


def show_explanation(task_key: str, inputs: dict, proba: float | None = None, threshold: float = 0.5,
                     key: str = "main"):
    """SHAP, LIME and a comparison, in tabs. Returns the SHAP explanation (or None on failure)."""
    st.subheader("Why the model gave this output")
    try:
        with st.spinner("Computing SHAP values..."):
            exp = shap_for(task_key, inputs)
    except Exception:  # noqa: BLE001
        logger.exception("SHAP explanation failed for task=%s", task_key)
        st.error("The explanation could not be computed for this record. The prediction itself is unaffected.")
        return None
    if proba is None:
        proba = float(exp.base_values + exp.values.sum())
    st.markdown(
        f'<div class="xai-summary">{_md_bold(plain_language_summary(task_key, exp, proba, threshold))}</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    lime_res, lime_error = None, None
    try:
        with st.spinner("Computing LIME weights..."):
            lime_res = lime_for(task_key, inputs)
    except Exception:  # noqa: BLE001
        logger.exception("LIME explanation failed for task=%s", task_key)
        lime_error = "LIME could not be computed for this record. The SHAP explanation is unaffected."

    t_shap, t_lime, t_cmp, t_cf = st.tabs(["SHAP", "LIME", "Compare SHAP vs LIME", "What would flip it?"])
    with t_shap:
        _shap_tab(task_key, exp)
    with t_lime:
        if lime_error:
            st.error(lime_error)
        else:
            _lime_tab(lime_res)
    with t_cmp:
        if lime_error:
            st.error(lime_error)
        else:
            _compare_tab(task_key, exp, lime_res)
    with t_cf:
        _counterfactual_tab(task_key, inputs, threshold, f"{task_key}_{key}")
    return exp


def pdf_download(task_key: str, inputs: dict, proba: float, predicted: int, threshold: float, exp, bundle: dict,
                 key: str, created_at: str | None = None, record_id: int | None = None) -> None:
    """A download button for the prediction's PDF report."""
    user = current_user() or {}
    try:
        cf = cf_for(task_key, inputs, threshold)
    except Exception:  # noqa: BLE001 - the report is still useful without this section
        logger.warning("Counterfactual for PDF failed for task=%s", task_key, exc_info=True)
        cf = None
    try:
        data = build_pdf(
            task_key, inputs, proba, predicted, threshold, exp,
            model_name=bundle["meta"].get("model_name", "unknown"), created_at=created_at, record_id=record_id,
            username=user.get("username"), is_placeholder=bool(bundle["meta"].get("is_placeholder")),
            counterfactual=cf,
        )
    except Exception:  # noqa: BLE001
        logger.exception("PDF report failed for task=%s", task_key)
        st.error("The PDF report could not be created.")
        return
    st.download_button("Download PDF report", data, report_filename(task_key, record_id), "application/pdf",
                       icon=":material/picture_as_pdf:", key=key, type="secondary")


# ---- What-if analysis ----------------------------------------------------------

def _whatif_widget(task_key: str, feat, value, key: str):
    if feat.kind == "select":
        values = list(feat.options.keys())
        idx = next((i for i, v in enumerate(values) if str(v) == str(value)), 0)
        return st.selectbox(feat.label, values, index=idx, format_func=lambda v: feat.options[v], key=key)
    is_int = all(isinstance(x, int) for x in (feat.min, feat.max, feat.step) if x is not None)
    cast = int if is_int else float
    return st.slider(feat.label, min_value=cast(feat.min), max_value=cast(feat.max), value=cast(value),
                     step=cast(feat.step), key=key, help=feat.help or None)


def whatif_shap_chart(task_key: str, exp_a, exp_b, max_display: int = 10):
    """Grouped bars: original vs what-if SHAP contributions per input."""
    from core.explain import contribution_frame

    a = contribution_frame(task_key, exp_a).set_index("feature")
    b = contribution_frame(task_key, exp_b).set_index("feature")
    order = (a["shap"].abs() + b["shap"].abs()).sort_values(ascending=False).head(max_display).index
    labels = {f.name: f.label.split(" (")[0] for f in TASKS[task_key].features}
    rows = []
    for name in order:
        rows.append({"Input": labels[name], "Version": "Original", "points": a.at[name, "shap"] * 100})
        rows.append({"Input": labels[name], "Version": "What-if", "points": b.at[name, "shap"] * 100})
    df = pd.DataFrame(rows)
    return alt.Chart(df).mark_bar(cornerRadius=2).encode(
        y=alt.Y("Input:N", sort=[labels[n] for n in order], title=None, axis=alt.Axis(labelLimit=280)),
        yOffset=alt.YOffset("Version:N", sort=["Original", "What-if"]),
        x=alt.X("points:Q", title="SHAP contribution (percentage points)"),
        color=alt.Color("Version:N", scale=alt.Scale(domain=["Original", "What-if"], range=["#94a3b8", "#0f766e"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Input", "Version", alt.Tooltip("points:Q", format="+.1f", title="Points")],
    ).properties(height=max(44 * len(order), 140))


def changed_inputs(task_key: str, original: dict, modified: dict) -> pd.DataFrame:
    from core.explain import _display_value

    rows = []
    for f in TASKS[task_key].features:
        a, b = original[f.name], modified[f.name]
        same = str(a) == str(b) if f.kind == "select" else float(a) == float(b)
        if not same:
            rows.append({"Input": f.label, "Original": _display_value(task_key, f.name, a),
                         "What-if": _display_value(task_key, f.name, b)})
    return pd.DataFrame(rows, columns=["Input", "Original", "What-if"])


@st.fragment
def whatif_section(task_key: str, original: dict, proba: float, threshold: float, nonce: int) -> None:
    """Change inputs and see the score and explanation update live, compared with the original."""
    task = TASKS[task_key]
    st.subheader("What-if analysis")
    st.caption("Change any input below to see how the model's score and explanation would move. What-if runs are "
               "not saved to your history. They show model behaviour, not what would happen to a patient.")
    prefix = f"whatif_{task_key}_{nonce}"
    if st.button("Reset to original inputs", icon=":material/restart_alt:", key=f"{prefix}_reset"):
        for f in task.features:
            st.session_state.pop(f"{prefix}_{f.name}", None)

    modified = {}
    with st.container(border=True):
        for title, feats in task.form_groups():
            st.markdown(f"**{title}**")
            cols = st.columns(3)
            for i, feat in enumerate(feats):
                with cols[i % 3]:
                    modified[feat.name] = _whatif_widget(task_key, feat, original[feat.name],
                                                         f"{prefix}_{feat.name}")
    try:
        new_proba, _ = predict(task_key, modified)
    except ValueError as exc:
        st.error(f"Invalid what-if input: {exc}")
        return
    new_pred = label_for(new_proba, threshold)
    old_pred = label_for(proba, threshold)

    changes = changed_inputs(task_key, original, modified)
    c1, c2, c3 = st.columns(3)
    c1.metric("Original score", f"{proba:.1%}")
    c2.metric("What-if score", f"{new_proba:.1%}", delta=f"{(new_proba - proba) * 100:+.1f} pts",
              delta_color="inverse", help="Change in the model's score versus the original inputs.")
    c3.metric("What-if dataset label", "Positive" if new_pred else "Negative",
              help=f"Label at the {threshold:.0%} decision threshold.")
    c3.markdown(chip("Label flipped from original", "amber") if new_pred != old_pred
                else chip("Same label as original", "slate"), unsafe_allow_html=True)
    if changes.empty:
        st.info("No inputs changed yet. Move a slider or pick another option to compare.", icon="🎚️")
        return
    st.dataframe(changes, hide_index=True, width="stretch")

    try:
        exp_a = shap_for(task_key, original)
        exp_b = shap_for(task_key, modified)
    except Exception:  # noqa: BLE001
        logger.exception("What-if SHAP failed for task=%s", task_key)
        st.error("The what-if explanation could not be computed.")
        return
    g, ch = st.columns([1, 1.8])
    with g:
        st.markdown(gauge_svg(new_proba, threshold), unsafe_allow_html=True)
    with ch:
        st.markdown("**How each input's contribution changed**")
        st.altair_chart(whatif_shap_chart(task_key, exp_a, exp_b), width="stretch")
    st.markdown(
        f'<div class="xai-summary">{_md_bold(plain_language_summary(task_key, exp_b, new_proba, threshold))}</div>',
        unsafe_allow_html=True,
    )


def _md_bold(text: str) -> str:
    """Escape text for HTML and turn **bold** markers into <strong>."""
    out, bold = [], False
    for i, part in enumerate(html.escape(text).split("**")):
        if i:
            bold = not bold
        out.append(f"<strong>{part}</strong>" if bold else part)
    return "".join(out)


def prediction_page(task_key: str) -> None:
    task = TASKS[task_key]
    user = require_user()
    page_header(f"{task.title} prediction", task.summary, task.icon)
    disclaimer_banner()

    bundle, error = safe_bundle(task_key)
    if error:
        empty_state("Model unavailable", error, "🧩")
        return

    placeholder_notice(bundle)
    model_strip(task_key, bundle)
    if task.caveat:
        st.info(task.caveat, icon="ℹ️")

    st.subheader("Enter inputs")
    preset_bar(task_key)
    submission = prediction_form(task_key)
    if submission is not None:
        inputs, consent = submission
        try:
            threshold = get_threshold(task_key)
            proba, _ = predict(task_key, inputs)
            predicted = label_for(proba, threshold)
            db.save_prediction(
                user["id"],
                task_key,
                proba,
                predicted,
                bundle["meta"].get("model_name", "unknown"),
                bool(bundle["meta"].get("is_placeholder")),
                inputs=inputs,
                consent_store_inputs=consent,
                threshold=threshold,
            )
            nonce = st.session_state.get(f"{task_key}_nonce", 0) + 1
            st.session_state[f"{task_key}_nonce"] = nonce
            st.session_state[f"{task_key}_last"] = (inputs, proba, predicted, consent, threshold, nonce)
            st.toast("Prediction saved to your history.", icon="✅")
        except ValueError as exc:
            st.session_state.pop(f"{task_key}_last", None)
            st.error(f"Invalid input: {exc}")
        except Exception:
            st.session_state.pop(f"{task_key}_last", None)
            logger.exception("Prediction failed for task=%s", task_key)
            st.error("Unable to compute prediction right now. Please check inputs or contact the administrator.")

    last = st.session_state.get(f"{task_key}_last")
    if last:
        inputs, proba, predicted, consent, threshold, nonce = last
        st.divider()
        st.subheader("Result")
        show_result(task_key, proba, predicted, threshold)
        if consent:
            st.caption("Saved result and consented input values to your prediction history.")
        else:
            st.caption("Saved result metadata to your prediction history (input values were not stored).")
        exp = show_explanation(task_key, inputs, proba, threshold)
        if exp is not None:
            pdf_download(task_key, inputs, proba, predicted, threshold, exp, bundle, key=f"{task_key}_pdf_{nonce}")
            st.caption("The PDF holds your inputs, the score, the SHAP chart and the not-a-diagnosis disclaimer. "
                       "It is created on this device and is not stored on the server.")
        st.divider()
        whatif_section(task_key, inputs, proba, threshold, nonce)
    footer()


# ---- Model evaluation charts -------------------------------------------------

def cv_comparison_frame(meta: dict) -> pd.DataFrame:
    """Long frame: model, metric, mean, std from the training report's cv_summary."""
    rows = []
    for model_key, stats in (meta.get("cv_summary") or {}).items():
        for k in METRIC_LABELS:
            if f"{k}_mean" in stats:
                rows.append({
                    "model_key": model_key,
                    "Model": MODEL_NAMES.get(model_key, model_key.replace("_", " ").title()),
                    "metric": k,
                    "Metric": METRIC_LABELS[k],
                    "mean": float(stats[f"{k}_mean"]),
                    "std": float(stats.get(f"{k}_std", 0.0)),
                })
    return pd.DataFrame(rows)


def cv_comparison_table(df: pd.DataFrame, chosen_key: str) -> pd.DataFrame:
    wide = {}
    for r in df.itertuples():
        name = r.Model + (" ✓ chosen" if r.model_key == chosen_key else "")
        wide.setdefault(r.Metric, {})[name] = f"{r.mean:.3f} ± {r.std:.3f}"
    out = pd.DataFrame(wide).T
    out.index.name = "Metric (5-fold CV, mean ± std)"
    return out.reset_index()


def cv_comparison_chart(df: pd.DataFrame):
    df = df.copy()
    df["lo"] = (df["mean"] - df["std"]).clip(lower=0)
    df["hi"] = (df["mean"] + df["std"]).clip(upper=1)
    color = alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())),
                      legend=alt.Legend(orient="top", title=None))
    order = list(METRIC_LABELS.values())
    base = alt.Chart(df).encode(
        x=alt.X("Metric:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Model:N",
    )
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        y=alt.Y("mean:Q", title="Mean score across folds", scale=alt.Scale(domain=[0, 1])),
        color=color,
        tooltip=["Model", "Metric", alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("std:Q", format=".3f")],
    )
    errs = base.mark_rule(color="#0f172a").encode(y="lo:Q", y2="hi:Q")
    return (bars + errs).properties(height=320)


def fold_scores_chart(cv_scores: pd.DataFrame, metric: str):
    df = cv_scores[cv_scores["metric"] == metric].copy()
    df["Model"] = df["model"].map(lambda m: MODEL_NAMES.get(m, m))
    return alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70)).encode(
        x=alt.X("fold:O", title="Cross-validation fold", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("score:Q", title=METRIC_LABELS.get(metric, metric), scale=alt.Scale(zero=False)),
        color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Model", "fold", alt.Tooltip("score:Q", format=".3f")],
    ).properties(height=260)


def confusion_matrix_chart(cm: list[list[int]], neg: str = "Negative", pos: str = "Positive"):
    cells = [
        {"Actual": f"Actual {neg}", "Predicted": f"Predicted {neg}", "n": cm[0][0], "kind": "True negative"},
        {"Actual": f"Actual {neg}", "Predicted": f"Predicted {pos}", "n": cm[0][1], "kind": "False positive"},
        {"Actual": f"Actual {pos}", "Predicted": f"Predicted {neg}", "n": cm[1][0], "kind": "False negative"},
        {"Actual": f"Actual {pos}", "Predicted": f"Predicted {pos}", "n": cm[1][1], "kind": "True positive"},
    ]
    df = pd.DataFrame(cells)
    df["label"] = df["kind"] + "\n" + df["n"].astype(str)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=[f"Predicted {neg}", f"Predicted {pos}"], title=None,
                axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("Actual:N", sort=[f"Actual {neg}", f"Actual {pos}"], title=None),
    )
    rect = base.mark_rect(cornerRadius=6).encode(
        color=alt.Color("n:Q", scale=alt.Scale(scheme="teals"), legend=None),
        tooltip=["kind", "n"],
    )
    num = base.mark_text(fontSize=26, fontWeight="bold", dy=-6).encode(
        text="n:Q",
        color=alt.condition(alt.datum.n > max(max(cm[0]), max(cm[1])) / 2, alt.value("white"), alt.value("#0f172a")),
    )
    kind = base.mark_text(fontSize=11, dy=16).encode(
        text="kind:N",
        color=alt.condition(alt.datum.n > max(max(cm[0]), max(cm[1])) / 2, alt.value("white"), alt.value("#334155")),
    )
    return (rect + num + kind).properties(height=260)


def global_importance_chart(task_key: str, importance: list[dict], top: int = 12):
    labels = {f.name: f.label.split(" (")[0] for f in TASKS[task_key].features}
    df = pd.DataFrame(importance).head(top)
    df["Feature"] = df["feature"].map(lambda n: labels.get(n, n))
    df["points"] = df["mean_abs_shap"] * 100
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3, color="#0f766e").encode(
        x=alt.X("points:Q", title="Mean |SHAP| (percentage points of model score)"),
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["Feature", alt.Tooltip("points:Q", format=".2f", title="Mean |SHAP| (pts)")],
    ).properties(height=max(28 * len(df), 120))


def show_image(path: str | None, caption: str) -> None:
    if path and Path(path).exists():
        st.image(path, caption=caption, width="stretch")
