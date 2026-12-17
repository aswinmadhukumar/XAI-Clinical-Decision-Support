import json
from datetime import date

import pandas as pd
import streamlit as st

from core.auth import user_clear_history, user_delete_prediction, user_list_predictions
from core.models import DEFAULT_THRESHOLD, predict
from core.schemas import TASKS
from core.ui import disclaimer_banner, empty_state, footer, page_header, pdf_download, require_user, safe_bundle, shap_for

user = require_user()
page_header("Prediction history", "Your saved model outputs. These are prototype logs, not medical records.", "🕘")
disclaimer_banner()

rows = user_list_predictions(user)
if not rows:
    empty_state("No predictions saved yet", "Run a prediction from the Diabetes, Heart disease or Lung cancer "
                "pages and it will appear here.", "🗂️")
    st.page_link("views/dashboard.py", label="Go to the dashboard", icon=":material/dashboard:")
    footer()
    st.stop()


def to_frame(records) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "ID": r["id"],
            "When (UTC)": pd.to_datetime(r["created_at"]),
            "task": r["task"],
            "Module": TASKS[r["task"]].title,
            "Model score": float(r["probability"]),
            "Dataset label": "Positive" if r["predicted"] else "Negative",
            "Model": r["model_name"] + (" (placeholder)" if r["is_placeholder"] else ""),
            "Threshold": float(r["threshold"]) if r["threshold"] is not None else DEFAULT_THRESHOLD,
            "Inputs stored": bool(r["inputs_consented"] and r["inputs_json"]),
        }
        for r in records
    ])


all_df = to_frame(rows)

# ---- Filters --------------------------------------------------------------------
with st.container(border=True):
    st.markdown("**Filters**")
    f1, f2, f3 = st.columns([1.4, 1, 1.4])
    tasks = f1.multiselect("Module", list(TASKS), default=list(TASKS), format_func=lambda k: TASKS[k].title)
    label = f2.selectbox("Dataset label", ["All", "Positive", "Negative"])
    lo_date = all_df["When (UTC)"].min().date()
    hi_date = all_df["When (UTC)"].max().date()
    dates = f3.date_input("Date range (UTC)", value=(lo_date, hi_date), min_value=lo_date,
                          max_value=max(hi_date, date.today()))
    g1, g2 = st.columns([2, 1])
    score = g1.slider("Model score range", 0.0, 1.0, (0.0, 1.0), step=0.05, format="%.2f")
    only_inputs = g2.toggle("Only records with stored inputs", value=False)

df = all_df[all_df["task"].isin(tasks)]
if label != "All":
    df = df[df["Dataset label"] == label]
if isinstance(dates, (list, tuple)) and len(dates) == 2:
    d0, d1 = dates
    df = df[(df["When (UTC)"].dt.date >= d0) & (df["When (UTC)"].dt.date <= d1)]
df = df[(df["Model score"] >= score[0]) & (df["Model score"] <= score[1])]
if only_inputs:
    df = df[df["Inputs stored"]]

# ---- Summary + table --------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Matching records", f"{len(df)} of {len(all_df)}")
m2.metric("Positive labels", int((df["Dataset label"] == "Positive").sum()))
m3.metric("Average model score", f"{df['Model score'].mean():.0%}" if len(df) else "—")
m4.metric("With stored inputs", int(df["Inputs stored"].sum()))

if df.empty:
    empty_state("No records match these filters", "Widen the date range or score range, or pick more modules.", "🔎")
    footer()
    st.stop()

shown = df.drop(columns=["task"])
st.dataframe(
    shown,
    hide_index=True,
    width="stretch",
    column_config={
        "When (UTC)": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"),
        "Model score": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
        "Threshold": st.column_config.NumberColumn(format="percent", help="Decision threshold used for this record."),
        "Inputs stored": st.column_config.CheckboxColumn(),
    },
)

export = shown.copy()
export["When (UTC)"] = export["When (UTC)"].dt.strftime("%Y-%m-%dT%H:%M:%S")
e1, e2, _ = st.columns([1, 1, 2])
e1.download_button("Export CSV", export.to_csv(index=False), "prediction_history.csv", "text/csv",
                   icon=":material/download:", width="stretch")
e2.download_button("Export JSON", export.to_json(orient="records", indent=2), "prediction_history.json",
                   "application/json", icon=":material/data_object:", width="stretch")
st.caption("Exports contain the filtered records shown above (result metadata only, never your input values).")

# ---- Record details -------------------------------------------------------------
st.subheader("Record details")
sel = st.selectbox(
    "Select a prediction",
    df["ID"].tolist(),
    format_func=lambda i: (lambda r: f"#{i} · {r['Module']} · {r['When (UTC)']:%Y-%m-%d %H:%M} · "
                                     f"{r['Model score']:.0%}")(df[df["ID"] == i].iloc[0]),
)
rec = next(r for r in rows if r["id"] == sel)
has_inputs = bool(rec["inputs_json"])
with st.container(border=True):
    if has_inputs:
        task = TASKS[rec["task"]]
        stored = json.loads(rec["inputs_json"])
        readable = []
        for f in task.features:
            v = stored.get(f.name)
            if f.kind == "select":
                v = next((t for k, t in f.options.items() if str(k) == str(v)), v)
            readable.append({"Input": f.label, "Value": str(v)})
        st.dataframe(pd.DataFrame(readable), hide_index=True, width="stretch")
    else:
        st.info("Input values were not stored for this record (privacy default), so its explanation "
                "cannot be reopened.", icon="🔒")

    c1, c2, c3 = st.columns(3)
    if c1.button("Open in Explanation viewer", type="primary", disabled=not has_inputs,
                 icon=":material/insights:", width="stretch"):
        st.session_state["explain_prediction_id"] = int(sel)
        st.switch_page("views/explanation.py")
    with c3.popover("Delete this prediction", icon=":material/delete:", width="stretch"):
        st.write(f"Delete record #{sel}? This cannot be undone.")
        if st.button("Yes, delete it", key="confirm_delete_one", type="primary"):
            try:
                user_delete_prediction(user, int(sel))
                st.toast(f"Deleted record #{sel}.")
                st.rerun()
            except PermissionError as exc:
                st.error(str(exc))

    if c2.button("Create PDF report", disabled=not has_inputs, icon=":material/picture_as_pdf:", width="stretch",
                 help="Builds a PDF with the inputs, score, SHAP chart and disclaimer. Needs stored input values."):
        st.session_state[f"history_pdf_{sel}"] = True
    if has_inputs and st.session_state.get(f"history_pdf_{sel}"):
        bundle, error = safe_bundle(rec["task"])
        if error:
            st.error(error)
        else:
            try:
                exp = shap_for(rec["task"], stored)
                proba_now, _ = predict(rec["task"], stored)
                threshold = rec["threshold"] if rec["threshold"] is not None else DEFAULT_THRESHOLD
                pdf_download(rec["task"], stored, rec["probability"], rec["predicted"], threshold, exp, bundle,
                             key=f"history_pdf_btn_{sel}", created_at=rec["created_at"], record_id=int(sel))
                if abs(proba_now - rec["probability"]) > 1e-6:
                    st.caption("The model has changed since this record was saved, so the SHAP chart in the report "
                               "is from the current model.")
            except Exception:  # noqa: BLE001
                st.error("The PDF report could not be created for this record.")

with st.expander("Clear all my history"):
    confirm_clear = st.checkbox("Confirm clearing all of my saved prediction records")
    if st.button("Clear my history", disabled=not confirm_clear, icon=":material/delete_sweep:"):
        n = user_clear_history(user)
        st.toast(f"Cleared {n} records.")
        st.rerun()
footer()
