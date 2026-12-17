import altair as alt
import pandas as pd
import streamlit as st

from core.batch import ID_COLUMN, MAX_ROWS, BatchError, column_guide, read_csv, score_frame, template_csv
from core.schemas import TASKS
from core.ui import disclaimer_banner, empty_state, footer, page_header, require_user, safe_bundle, steps

LABEL_COLUMN = "recorded_label"

require_user()
page_header("Batch prediction", "Score many records at once from a CSV file. Every row goes through the same checks "
            "as the prediction form, and nothing from a batch is saved.", "📄")
disclaimer_banner()

task_key = st.segmented_control("Prediction module", list(TASKS), format_func=lambda k: f"{TASKS[k].icon} "
                                f"{TASKS[k].title}", default="diabetes", key="batch_task") or "diabetes"
task = TASKS[task_key]
bundle, error = safe_bundle(task_key)
if error:
    empty_state("Model unavailable", error, "🧩")
    footer()
    st.stop()

left, right = st.columns([1, 1.4])
with left, st.container(border=True):
    st.markdown("**How it works**")
    steps([
        "Download the **CSV template** for this module.",
        f"Fill in one record per row (up to {MAX_ROWS}). Keep the header as it is.",
        "Upload the file, or try it first with **real held-out test records**.",
        "Review the scores and download the results.",
    ])
    st.download_button("Download CSV template", template_csv(task_key), f"{task_key}_batch_template.csv",
                       "text/csv", icon=":material/download:", width="stretch")
with right, st.container(border=True):
    st.markdown("**Columns for this module**")
    st.dataframe(column_guide(task_key), hide_index=True, width="stretch", height=260)
    st.caption(f"`{ID_COLUMN}` is optional and is copied to the results. An optional `{LABEL_COLUMN}` column (0 or 1) "
               "lets the page compare the model with known labels. Other columns are ignored.")

source = st.radio("Data source", ["Upload a CSV file", "Use held-out test records (demo)"], horizontal=True,
                  key=f"batch_source_{task_key}")
raw, name = None, None
if source == "Upload a CSV file":
    upload = st.file_uploader("CSV file", type=["csv"], key=f"batch_upload_{task_key}",
                              help="Up to 2 MB and 1000 rows. Values follow the coding shown in the column guide.")
    if upload is not None:
        raw, name = upload.getvalue(), upload.name
else:
    from core.evaluation import EvaluationUnavailable, held_out_split

    try:
        X_test, y_test = held_out_split(task_key)
        demo = X_test.copy().dropna()
        demo.insert(0, ID_COLUMN, [f"test-{i + 1}" for i in range(len(demo))])
        demo[LABEL_COLUMN] = y_test.loc[demo.index].to_numpy()
        raw, name = demo.to_csv(index=False).encode(), "held-out test records"
        st.caption(f"{len(demo)} records from the held-out test set (records with missing values left out). The "
                   "model never trained on them, and their recorded labels are included for comparison.")
    except EvaluationUnavailable as exc:
        st.warning(f"Demo records are unavailable: {exc}")

if raw is None:
    empty_state("No file yet", "Upload a CSV file to score it, or switch to the demo records.", "📥")
    footer()
    st.stop()

try:
    frame = read_csv(raw)
    with st.spinner(f"Scoring {len(frame)} rows..."):
        result = score_frame(task_key, frame)
except BatchError as exc:
    st.error(str(exc))
    footer()
    st.stop()

threshold = result.attrs["threshold"]
scored = result[result["Status"] == "Scored"]
errors = result[result["Status"] == "Error"]

st.subheader(f"Results for {name}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows read", len(result))
m2.metric("Scored", len(scored))
m3.metric("Rows with problems", len(errors))
m4.metric("Positive dataset labels", int((scored["Dataset label"] == "Positive").sum()),
          help=f"Rows with a model score of at least {threshold:.0%} (the current decision threshold).")
if result.attrs["ignored_columns"]:
    cols = [c for c in result.attrs["ignored_columns"] if c != LABEL_COLUMN]
    if cols:
        st.caption(f"Ignored columns: {', '.join(cols)}")

# Optional comparison with known labels.
label_col = next((c for c in frame.columns if c.lower() == LABEL_COLUMN), None)
if label_col is not None and not scored.empty:
    truth = pd.to_numeric(frame.loc[scored["Row"] - 1, label_col], errors="coerce").to_numpy()
    pred = (scored["Dataset label"] == "Positive").astype(int).to_numpy()
    ok = ~pd.isna(truth)
    if ok.any():
        t, p = truth[ok].astype(int), pred[ok]
        acc = float((t == p).mean())
        rec = float(((t == 1) & (p == 1)).sum() / max((t == 1).sum(), 1))
        spec = float(((t == 0) & (p == 0)).sum() / max((t == 0).sum(), 1))
        c1, c2, c3 = st.columns(3)
        c1.metric("Agreement with recorded labels", f"{acc:.0%}", help=f"Across {int(ok.sum())} rows with a label.")
        c2.metric("Recall on these rows", f"{rec:.0%}")
        c3.metric("Specificity on these rows", f"{spec:.0%}")

if not scored.empty:
    hist = alt.Chart(scored).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.9).encode(
        x=alt.X("Model score:Q", bin=alt.Bin(step=0.05, extent=[0, 1]), title="Model score",
                axis=alt.Axis(format="%")),
        y=alt.Y("count():Q", title="Rows"),
        color=alt.Color("Dataset label:N", scale=alt.Scale(domain=["Negative", "Positive"],
                                                            range=["#0ea5e9", "#e11d48"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("count():Q", title="Rows"), "Dataset label:N"],
    )
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(color="#0f172a", strokeDash=[4, 3]).encode(x="t:Q")
    st.markdown("**Score distribution**")
    st.altair_chart((hist + rule).properties(height=220), width="stretch")
    st.caption(f"Dashed line: the decision threshold ({threshold:.0%}).")

view = st.segmented_control("Show", ["All rows", "Scored", "Problems"], default="All rows",
                            key=f"batch_view_{task_key}") or "All rows"
shown = {"All rows": result, "Scored": scored, "Problems": errors}[view]
st.dataframe(
    shown, hide_index=True, width="stretch",
    column_config={"Model score": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0)},
)
st.download_button("Download results CSV", result.to_csv(index=False), f"{task_key}_batch_results.csv", "text/csv",
                   icon=":material/download:", type="primary")
st.caption("Results are created on this device and are not stored on the server. Scores estimate the dataset's "
           f"recorded label ({task.target}) and are not diagnoses.")
footer()
