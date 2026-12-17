import altair as alt
import pandas as pd
import streamlit as st

from core.auth import user_list_predictions
from core.schemas import TASKS
from core.ui import (
    PAGES,
    chips,
    disclaimer_banner,
    empty_state,
    fmt_metric,
    footer,
    hero,
    require_user,
    safe_bundle,
)

user = require_user()
hero(
    "Welcome back,",
    "Pick a prediction module below. Each one uses its own dataset and its own separately trained model, and every "
    "result is explained with SHAP, LIME and a counterfactual.",
    eyebrow="Explainable AI · Clinical decision support",
    accent=user["username"],
)
disclaimer_banner()

mine = user_list_predictions(user)

# ---- Activity summary ---------------------------------------------------------
a1, a2, a3, a4 = st.columns(4)
a1.metric("Your predictions", len(mine))
a2.metric("Positive dataset labels", sum(1 for p in mine if p["predicted"]))
a3.metric("Modules used", len({p["task"] for p in mine}), help="Out of 3 prediction modules.")
a4.metric("Last prediction (UTC)", mine[0]["created_at"][:16].replace("T", " ") if mine else "—")

# ---- Model cards ----------------------------------------------------------------
st.subheader("Prediction modules")
cols = st.columns(3)
for col, (key, task) in zip(cols, TASKS.items()):
    with col, st.container(border=True):
        st.markdown(f"#### {task.icon} {task.title}")
        st.caption(task.summary)
        bundle, error = safe_bundle(key)
        if error:
            chips(("Model unavailable", "red"))
            st.caption(error)
        else:
            meta = bundle["meta"]
            if meta.get("is_placeholder"):
                chips(("Placeholder model", "amber"))
            else:
                chips((meta.get("model_name", "unknown"), "teal"), (f"{len(task.features)} inputs", "slate"))
            m = meta.get("metrics") or {}
            st.caption("Held-out test set")
            c1, c2 = st.columns(2)
            c1.metric("ROC-AUC", fmt_metric(m.get("roc_auc")))
            c2.metric("Accuracy", fmt_metric(m.get("accuracy")))
            c3, c4 = st.columns(2)
            c3.metric("Recall", fmt_metric(m.get("recall")))
            c4.metric("F1-score", fmt_metric(m.get("f1")))
        n = sum(1 for p in mine if p["task"] == key)
        st.caption(f"Your predictions with this module: **{n}**")
        st.page_link(PAGES[key], label=f"Open {task.title.split(' (')[0].lower()} predictor",
                     icon=":material/arrow_forward:")

st.page_link("views/performance.py", label="Compare Logistic Regression vs Random Forest for each module",
             icon=":material/monitoring:")

# ---- Quick actions ----------------------------------------------------------------
st.subheader("Quick actions")
q = st.columns(4)
q[0].page_link("views/batch.py", label="Score a CSV file", icon=":material/upload_file:")
q[1].page_link("views/datasets.py", label="Explore the datasets", icon=":material/bar_chart:")
q[2].page_link("views/explanation.py", label="Reopen an explanation", icon=":material/insights:")
q[3].page_link("views/thresholds.py", label="Threshold & calibration", icon=":material/tune:")

# ---- Recent activity ------------------------------------------------------------
st.subheader("Your activity")
if not mine:
    empty_state("No predictions yet", "Open one of the modules above and run your first prediction.", "🧪")
else:
    act = pd.DataFrame([
        {"day": p["created_at"][:10], "Module": TASKS[p["task"]].title, "score": float(p["probability"])}
        for p in mine
    ])
    act["day"] = pd.to_datetime(act["day"])
    left, right = st.columns([1.5, 1])
    with left, st.container(border=True):
        st.markdown("**Predictions per day**")
        st.altair_chart(
            alt.Chart(act).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("yearmonthdate(day):T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)),
                y=alt.Y("count():Q", title="Predictions", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Module:N", legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("yearmonthdate(day):T", title="Day"), "Module", alt.Tooltip("count():Q",
                                                                                              title="Predictions")],
            ).properties(height=220),
            width="stretch",
        )
    with right, st.container(border=True):
        st.markdown("**Your model scores by module**")
        st.altair_chart(
            alt.Chart(act).mark_tick(thickness=3, size=26).encode(
                x=alt.X("score:Q", title="Model score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("Module:N", title=None),
                color=alt.Color("Module:N", legend=None),
                tooltip=["Module", alt.Tooltip("score:Q", format=".1%", title="Score")],
            ).properties(height=220),
            width="stretch",
        )

    st.markdown("**Recent predictions**")
    st.dataframe(
        pd.DataFrame([
            {
                "When (UTC)": p["created_at"].replace("T", " ")[:19],
                "Module": f"{TASKS[p['task']].icon} {TASKS[p['task']].title}",
                "Model score": p["probability"],
                "Dataset label": "Positive" if p["predicted"] else "Negative",
            }
            for p in mine[:5]
        ]),
        hide_index=True,
        width="stretch",
        column_config={"Model score": st.column_config.ProgressColumn(format="percent", min_value=0.0,
                                                                      max_value=1.0)},
    )
    st.page_link("views/history.py", label="See full history", icon=":material/history:")
footer()
