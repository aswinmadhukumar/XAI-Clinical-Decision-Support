import altair as alt
import pandas as pd
import streamlit as st

from core import db
from core.auth import admin_set_threshold, is_admin
from core.evaluation import (
    EvaluationUnavailable,
    calibration_frame,
    held_out_scores,
    metrics_at,
    pr_frame,
    roc_frame,
    threshold_sweep,
)
from core.models import DEFAULT_THRESHOLD, THRESHOLD_RANGE, get_threshold
from core.schemas import TASKS
from core.ui import (
    METRIC_HELP,
    METRIC_LABELS,
    chips,
    confusion_matrix_chart,
    disclaimer_banner,
    empty_state,
    fmt_metric,
    footer,
    page_header,
    require_user,
    safe_bundle,
)

user = require_user()
page_header(
    "Threshold & calibration",
    "See how the decision threshold trades missed cases against false alarms on each module's held-out test set, "
    "and how well the model's scores match observed rates.",
    "🎯",
)
disclaimer_banner()
st.caption(
    "Data source: the training reports store only summary metrics, so this page rebuilds the same held-out 20% "
    "test split the training scripts used (same cleaning, duplicate removal, seed 42 and stratification) and "
    "scores it with the saved model. Nothing is retrained. Test sets are small (56 to 154 records), so treat "
    "every curve as a rough guide."
)

SERIES_COLORS = {"Precision": "#0ea5e9", "Recall": "#dc2626", "F1": "#0f766e", "Specificity": "#7c3aed"}


def _point(x: float, y: float, label: str):
    return alt.Chart(pd.DataFrame({"x": [x], "y": [y], "label": [label]})).mark_point(
        size=140, filled=True, color="#f59e0b", stroke="#0f172a", strokeWidth=1.2
    ).encode(x="x:Q", y="y:Q", tooltip=["label:N", alt.Tooltip("x:Q", format=".2f"), alt.Tooltip("y:Q", format=".2f")])


def sweep_chart(sweep: pd.DataFrame, t: float):
    long = sweep.rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1",
                                 "specificity": "Specificity"}).melt("threshold", var_name="Metric", value_name="v")
    lines = alt.Chart(long).mark_line(strokeWidth=2.2).encode(
        x=alt.X("threshold:Q", title="Decision threshold", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("v:Q", title="Score on held-out test set", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Metric:N", scale=alt.Scale(domain=list(SERIES_COLORS), range=list(SERIES_COLORS.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Metric", alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("v:Q", format=".3f")],
    )
    rule = alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(color="#0f172a", strokeDash=[4, 3]).encode(x="t:Q")
    return (lines + rule).properties(height=280)


def roc_chart(df: pd.DataFrame, auc: float, fpr: float, tpr: float):
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#cbd5e1", strokeDash=[4, 4]).encode(
        x="x:Q", y="y:Q")
    curve = alt.Chart(df).mark_line(color="#0f766e", strokeWidth=2.5, interpolate="step-after").encode(
        x=alt.X("fpr:Q", title="False positive rate (1 - specificity)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("tpr:Q", title="True positive rate (recall)", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("fpr:Q", format=".2f"), alt.Tooltip("tpr:Q", format=".2f"),
                 alt.Tooltip("threshold:Q", format=".2f")],
    )
    return (diag + curve + _point(fpr, tpr, "Chosen threshold")).properties(
        height=300, title=f"ROC curve (AUC {auc:.3f})")


def pr_chart(df: pd.DataFrame, ap: float, base_rate: float, recall: float, precision: float):
    base = alt.Chart(pd.DataFrame({"y": [base_rate]})).mark_rule(color="#cbd5e1", strokeDash=[4, 4]).encode(y="y:Q")
    curve = alt.Chart(df).mark_line(color="#0ea5e9", strokeWidth=2.5, interpolate="step-after").encode(
        x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("recall:Q", format=".2f"), alt.Tooltip("precision:Q", format=".2f"),
                 alt.Tooltip("threshold:Q", format=".2f")],
    )
    layers = base + curve
    if pd.notna(precision):
        layers = layers + _point(recall, precision, "Chosen threshold")
    return layers.properties(height=300, title=f"Precision-recall curve (average precision {ap:.3f})")


def calibration_chart(df: pd.DataFrame, brier: float):
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#cbd5e1", strokeDash=[4, 4]).encode(
        x="x:Q", y="y:Q")
    point = alt.OverlayMarkDef(size=80, color="#f59e0b")
    line = alt.Chart(df).mark_line(color="#f59e0b", strokeWidth=2.5, point=point).encode(
        x=alt.X("mean_predicted:Q", title="Average model score in bin", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("observed:Q", title="Observed share positive", scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("mean_predicted:Q", format=".2f", title="Mean score"),
                 alt.Tooltip("observed:Q", format=".2f", title="Observed rate"),
                 alt.Tooltip("count:Q", title="Records")],
    )
    return (diag + line).properties(height=300, title=f"Calibration (Brier score {brier:.3f})")


def score_histogram(y, proba, t: float):
    df = pd.DataFrame({"score": proba, "Actual label": ["Positive" if v else "Negative" for v in y]})
    bars = alt.Chart(df).mark_bar(opacity=0.75).encode(
        x=alt.X("score:Q", bin=alt.Bin(maxbins=20), title="Model score", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("count():Q", title="Test records", stack=None),
        color=alt.Color("Actual label:N", scale=alt.Scale(domain=["Negative", "Positive"],
                                                           range=["#2563eb", "#dc2626"]),
                        legend=alt.Legend(orient="top", title=None)),
    )
    rule = alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(color="#0f172a", strokeDash=[4, 3]).encode(x="t:Q")
    return (bars + rule).properties(height=220)


tabs = st.tabs([f"{t.icon} {t.title}" for t in TASKS.values()])
for tab, (key, task) in zip(tabs, TASKS.items()):
    with tab:
        bundle, error = safe_bundle(key)
        if error:
            empty_state("Model unavailable", error, "🧩")
            continue
        try:
            with st.spinner("Scoring the held-out test set..."):
                scores = held_out_scores(key)
        except EvaluationUnavailable as exc:
            empty_state("Held-out test set unavailable", str(exc), "📉")
            continue
        except Exception:  # noqa: BLE001
            st.error("The held-out test set could not be rebuilt. Check the server logs.")
            continue

        y, proba = scores["y"], scores["proba"]
        active = get_threshold(key)
        chips(
            (f"Predictions use {active:.0%}", "amber" if active != DEFAULT_THRESHOLD else "teal"),
            (f"{scores['n']} test records", "slate"),
            (f"{int(y.sum())} positive / {int(len(y) - y.sum())} negative", "slate"),
            ("Matches saved test metrics at 50%" if scores["matches_saved"] else "Differs from saved metrics", "teal"
             if scores["matches_saved"] else "red"),
        )
        if not scores["matches_saved"]:
            st.warning("At the 50% threshold these scores do not reproduce the confusion matrix saved by training. "
                       "The dataset file or model may have changed since training, so these curves may not match "
                       "the Model performance page.")

        lo, hi = THRESHOLD_RANGE
        t = st.slider("Decision threshold", lo, hi, float(active), step=0.01, key=f"thr_{key}",
                      help="Records with a model score at or above this value are labelled positive.")
        m = metrics_at(y, proba, t)

        cols = st.columns(5)
        for col, k in zip(cols, ("precision", "recall", "f1", "specificity", "accuracy")):
            ref = metrics_at(y, proba, DEFAULT_THRESHOLD)[k]
            delta = None if abs(t - DEFAULT_THRESHOLD) < 1e-9 or pd.isna(m[k]) or pd.isna(ref) else f"{m[k] - ref:+.3f} vs 50%"
            col.metric(METRIC_LABELS[k], fmt_metric(m[k]), delta=delta, help=METRIC_HELP[k])

        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.markdown(f"**Confusion matrix at {t:.0%}**")
            st.altair_chart(confusion_matrix_chart(m["matrix"]), width="stretch")
        with c2:
            st.markdown(f"**At {t:.0%} on {scores['n']} test records**")
            st.markdown(
                f"- **{m['tp']}** positive records flagged, **{m['fn']}** missed\n"
                f"- **{m['fp']}** negative records wrongly flagged, **{m['tn']}** correctly cleared\n\n"
                "Lowering the threshold catches more positive records (higher recall) at the cost of more false "
                "alarms (lower precision); raising it does the opposite."
            )
            st.altair_chart(score_histogram(y, proba, t), width="stretch")

        st.markdown("**Precision, recall, F1 and specificity across thresholds**")
        st.altair_chart(sweep_chart(threshold_sweep(y, proba), t), width="stretch")

        roc_df, auc = roc_frame(y, proba)
        pr_df, ap = pr_frame(y, proba)
        cal_df, brier = calibration_frame(y, proba)
        r1, r2 = st.columns(2)
        with r1:
            st.altair_chart(roc_chart(roc_df, auc, 1 - m["specificity"], m["recall"]), width="stretch")
            st.caption("The orange dot marks the chosen threshold. The dashed diagonal is a model that guesses.")
        with r2:
            st.altair_chart(pr_chart(pr_df, ap, float(y.mean()), m["recall"], m["precision"]), width="stretch")
            st.caption(f"The dashed line is the share of positive records ({y.mean():.0%}), what guessing achieves.")
        k1, k2 = st.columns(2)
        with k1:
            st.altair_chart(calibration_chart(cal_df, brier), width="stretch")
        with k2:
            st.markdown("**Reading the calibration curve**")
            st.markdown(
                "Test records are split into five equal-sized groups by model score. Each point compares the "
                "group's average score with the share that were actually positive. Points on the dashed diagonal "
                "mean the scores can be read as rates; points above it mean the model under-states the rate, "
                "below it over-states it. The Brier score is the mean squared gap between score and outcome "
                "(0 is perfect, 0.25 is what a constant 50% score gets)."
            )
            st.dataframe(
                cal_df.rename(columns={"mean_predicted": "Mean score", "observed": "Observed rate", "count": "Records"}),
                hide_index=True, width="stretch",
                column_config={"Mean score": st.column_config.NumberColumn(format="%.2f"),
                               "Observed rate": st.column_config.NumberColumn(format="%.2f")},
            )

        # ---- Use for predictions --------------------------------------------------
        with st.container(border=True):
            st.markdown("**Threshold used by predictions**")
            row = db.get_setting_row(f"threshold:{key}")
            if row:
                st.caption(f"Set to {active:.0%} by {row['updated_by'] or 'an administrator'} on "
                           f"{row['updated_at'].replace('T', ' ')[:16]} UTC.")
            else:
                st.caption("Using the default 50% threshold.")
            st.caption(
                "Choosing a threshold on the same small test set it is judged on makes these numbers look better "
                "than they will on new data. Prefer round values with a clear reason, such as a minimum recall."
            )
            if is_admin():
                b1, b2, _ = st.columns([1.2, 1, 1.4])
                if b1.button(f"Use {t:.0%} for {task.title.lower()} predictions", key=f"apply_{key}", type="primary",
                             disabled=abs(t - active) < 1e-9, icon=":material/check:"):
                    try:
                        admin_set_threshold(user, key, t)
                        st.toast(f"{task.title} predictions now use a {t:.0%} threshold.")
                        st.rerun()
                    except (PermissionError, ValueError) as exc:
                        st.error(str(exc))
                if b2.button("Reset to 50%", key=f"reset_{key}", disabled=active == DEFAULT_THRESHOLD,
                             icon=":material/restart_alt:"):
                    admin_set_threshold(user, key, DEFAULT_THRESHOLD)
                    st.session_state.pop(f"thr_{key}", None)
                    st.toast(f"{task.title} predictions are back to the 50% threshold.")
                    st.rerun()
            else:
                st.caption("Only an administrator can change the threshold used for predictions.")

footer()
