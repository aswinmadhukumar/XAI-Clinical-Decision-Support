import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core.evaluation import EvaluationUnavailable, cleaned_dataset
from core.schemas import NOT_MEASURED, TASKS
from core.ui import chips, disclaimer_banner, empty_state, footer, page_header, require_user

NEG_COLOR, POS_COLOR = "#0ea5e9", "#e11d48"

require_user()
page_header("Dataset explorer", "Look at the data each model learned from: class balance, how every input is "
            "distributed for each recorded label, and where your last entry sits.", "📈")
disclaimer_banner()


@st.cache_data(show_spinner=False)
def load(task_key: str) -> pd.DataFrame:
    X, y = cleaned_dataset(task_key)
    df = X.copy()
    df["_label"] = y.to_numpy()
    return df.reset_index(drop=True)


def short(label: str) -> str:
    return label.split(" (")[0]


def option_text(feat, value) -> str:
    """Display text for a stored category value (handles 1 vs 1.0 vs "1")."""
    for k, text in feat.options.items():
        if str(k) == str(value):
            return text
        if not isinstance(k, str):
            try:
                if float(value) == float(k):
                    return text
            except (TypeError, ValueError):
                pass
    return str(value)


def association(task_key: str, df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of each input with the label (categories coded by their stored value)."""
    rows = []
    for f in TASKS[task_key].features:
        col = df[f.name]
        if f.kind == "select" and not pd.api.types.is_numeric_dtype(col):
            col = col.astype(str).map({str(k): i for i, k in enumerate(f.options)})
        col = pd.to_numeric(col, errors="coerce")
        if NOT_MEASURED in f.help:
            col = col.where(col > 0)
        ok = col.notna()
        r = col[ok].rank().corr(df.loc[ok, "_label"].rank()) if ok.sum() > 2 else np.nan
        rows.append({"Input": short(f.label), "rho": float(r) if pd.notna(r) else 0.0})
    return pd.DataFrame(rows)


task_key = st.segmented_control("Dataset", list(TASKS), format_func=lambda k: f"{TASKS[k].icon} {TASKS[k].title}",
                                default="diabetes", key="explorer_task") or "diabetes"
task = TASKS[task_key]
try:
    with st.spinner("Loading dataset..."):
        df = load(task_key)
except EvaluationUnavailable as exc:
    empty_state("Dataset unavailable", str(exc), "🗃️")
    footer()
    st.stop()

neg_name, pos_name = "Negative label", "Positive label"
df["Label"] = np.where(df["_label"] == 1, pos_name, neg_name)
n_pos = int(df["_label"].sum())

st.caption(task.dataset)
chips((f"target: {task.target}", "slate"), (f"positive = {task.positive_label}", "red"),
      (f"negative = {task.negative_label}", "blue"))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Records", len(df), help="After the same cleaning as training (exact duplicates dropped).")
m2.metric("Inputs", len(task.features))
m3.metric("Positive share", f"{n_pos / len(df):.0%}", help=f"{n_pos} positive, {len(df) - n_pos} negative.")
missing = int(df[task.feature_names].isna().sum().sum())
zeros = sum(int((df[f.name] == 0).sum()) for f in task.features if NOT_MEASURED in f.help)
m4.metric("Missing values", missing + zeros,
          help="Blank or '?' cells plus zeros that mean 'not measured'. The model pipeline imputes them.")

left, right = st.columns([1, 1.6])
with left, st.container(border=True):
    st.markdown("**Class balance**")
    bal = df["Label"].value_counts().rename_axis("Label").reset_index(name="Records")
    st.altair_chart(
        alt.Chart(bal).mark_arc(innerRadius=58, cornerRadius=4).encode(
            theta="Records:Q",
            color=alt.Color("Label:N", scale=alt.Scale(domain=[neg_name, pos_name], range=[NEG_COLOR, POS_COLOR]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Label", "Records"],
        ).properties(height=250),
        width="stretch",
    )
with right, st.container(border=True):
    st.markdown("**How strongly each input moves with the label**")
    assoc = association(task_key, df)
    st.altair_chart(
        alt.Chart(assoc).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("rho:Q", title="Spearman correlation with the positive label", scale=alt.Scale(domain=[-1, 1])),
            y=alt.Y("Input:N", sort=alt.EncodingSortField("rho", op="max", order="descending"), title=None,
                    axis=alt.Axis(labelLimit=220, labelOverlap=False)),
            color=alt.condition(alt.datum.rho > 0, alt.value(POS_COLOR), alt.value(NEG_COLOR)),
            tooltip=["Input", alt.Tooltip("rho:Q", format="+.2f", title="Correlation")],
        ).properties(height=max(30 * len(assoc), 180)),
        width="stretch",
    )
    st.caption("A simple one-input-at-a-time view. It ignores interactions, and correlation is not causation.")

st.subheader("Distribution of one input")
names = task.feature_names
feat_name = st.selectbox("Input", names, format_func=lambda n: task.feature(n).label, key=f"explorer_feat_{task_key}")
feat = task.feature(feat_name)
last = st.session_state.get(f"{task_key}_last")
your_value = last[0].get(feat_name) if last else None

with st.container(border=True):
    if feat.kind == "number":
        data = df[[feat_name, "Label"]].copy()
        data[feat_name] = pd.to_numeric(data[feat_name], errors="coerce")
        if NOT_MEASURED in feat.help:
            data = data[data[feat_name] > 0]
        data = data.dropna()
        lo, hi = float(data[feat_name].min()), float(data[feat_name].max())
        step = max((hi - lo) / 30, float(feat.step or 0.01))
        plot = data.rename(columns={feat_name: "value"})
        chart = alt.Chart(plot).transform_joinaggregate(total="count()", groupby=["Label"]).transform_calculate(
            w="1 / datum.total").mark_bar(opacity=0.6, binSpacing=1).encode(
            x=alt.X("value:Q", bin=alt.Bin(step=step), title=feat.label),
            y=alt.Y("sum(w):Q", title="Share of records with this label", axis=alt.Axis(format="%"), stack=None),
            color=alt.Color("Label:N", scale=alt.Scale(domain=[neg_name, pos_name], range=[NEG_COLOR, POS_COLOR]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Label:N", alt.Tooltip("value:Q", bin=alt.Bin(step=step), title=feat.label.split(" (")[0]),
                     alt.Tooltip("sum(w):Q", format=".1%", title="Share"), alt.Tooltip("count():Q", title="Records")],
        )
        layers = [chart]
        if your_value is not None:
            layers.append(alt.Chart(pd.DataFrame({"v": [float(your_value)]})).mark_rule(
                color="#0f172a", strokeWidth=2, strokeDash=[5, 3]).encode(x="v:Q", tooltip=[alt.Tooltip(
                    "v:Q", title="Your last entry")]))
        st.altair_chart(alt.layer(*layers).properties(height=280), width="stretch")
        stats = data.groupby("Label")[feat_name].describe()[["count", "mean", "25%", "50%", "75%"]]
        stats.columns = ["Records", "Mean", "25th pct", "Median", "75th pct"]
        st.dataframe(stats.round(2), width="stretch")
        notes = []
        if NOT_MEASURED in feat.help:
            notes.append("Zeros ('not measured') are left out of this chart.")
        if your_value is not None:
            notes.append(f"Dashed line: the value in your last {task.title.lower()} prediction ({your_value:g}).")
        if notes:
            st.caption(" ".join(notes))
    else:
        data = df[[feat_name, "Label"]].dropna().copy()
        data["Value"] = data[feat_name].map(lambda v: option_text(feat, v))
        counts = data.groupby(["Label", "Value"]).size().reset_index(name="n")
        counts["share"] = counts["n"] / counts.groupby("Label")["n"].transform("sum")
        order = list(feat.options.values())
        st.altair_chart(
            alt.Chart(counts).mark_bar(cornerRadiusEnd=3).encode(
                y=alt.Y("Value:N", sort=order, title=None),
                yOffset=alt.YOffset("Label:N", sort=[neg_name, pos_name]),
                x=alt.X("share:Q", title="Share of records with this label", axis=alt.Axis(format="%")),
                color=alt.Color("Label:N", scale=alt.Scale(domain=[neg_name, pos_name],
                                                           range=[NEG_COLOR, POS_COLOR]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Label", "Value", alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("n:Q", title="Records")],
            ).properties(height=max(52 * len(order), 160)),
            width="stretch",
        )
        if your_value is not None:
            st.caption(f"Your last {task.title.lower()} prediction used: **{option_text(feat, your_value)}**.")

with st.expander("Raw records (first 200 rows after cleaning)"):
    st.dataframe(df.drop(columns=["_label"]).head(200), hide_index=True, width="stretch")
st.caption("Each module's dataset is shown on its own. The datasets are never merged.")
footer()
