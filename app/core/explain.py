"""SHAP explanations for a single prediction.

The explainer works on the raw input columns (before scaling or encoding), so the
contributions are reported against the same fields the user typed in. It treats
the whole pipeline as a black box, which works for both Logistic Regression and
Random Forest pipelines.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from core.models import ModelArtifactError, load_bundle, to_frame  # noqa: E402
from core.schemas import TASKS, validate_inputs  # noqa: E402


def explain(task_key: str, inputs: dict) -> shap.Explanation:
    validated = validate_inputs(task_key, inputs)
    bundle = load_bundle(task_key)
    if bundle is None:
        raise ModelArtifactError(f"Model artifact for '{task_key}' is unavailable.")
    pipe = bundle["pipeline"]
    cols = TASKS[task_key].feature_names
    background = bundle["background"][cols]
    dtypes = background.dtypes.to_dict()
    X = to_frame(task_key, validated, like=background)

    # SHAP's masker needs numbers, so text columns (e.g. GENDER "M"/"F") are
    # swapped for integer codes here and decoded again before calling the model.
    codes = {}
    for c in cols:
        if not pd.api.types.is_numeric_dtype(background[c]):
            values = list(dict.fromkeys([*background[c].dropna().astype(str), str(X.at[0, c])]))
            codes[c] = values

    def encode(df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        for c, values in codes.items():
            df[c] = df[c].astype(str).map({v: i for i, v in enumerate(values)})
        return df.to_numpy(dtype=float)

    def f(data):
        frame = pd.DataFrame(data, columns=cols)
        for c, values in codes.items():
            frame[c] = [values[int(i)] for i in frame[c]]
        return pipe.predict_proba(frame.astype(dtypes))[:, 1]

    masker = shap.maskers.Independent(encode(background), max_samples=len(background))
    explainer = shap.Explainer(f, masker, feature_names=cols, algorithm="permutation")
    n = len(cols)
    exp = explainer(encode(X), max_evals=max(2 * n + 1, 500))[0]
    exp.data = np.array([X.at[0, c] for c in cols], dtype=object)  # raw values for display
    return exp


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _display_value(task_key: str, name: str, value) -> str:
    feat = next(f for f in TASKS[task_key].features if f.name == name)
    if feat.kind == "select":
        for k, text in feat.options.items():
            if str(k) == str(value) or (not isinstance(k, str) and _num(value) == k):
                return text
        return str(value)
    return f"{value:g}" if isinstance(value, (int, float, np.floating)) else str(value)


def contribution_table(task_key: str, exp: shap.Explanation) -> pd.DataFrame:
    labels = {f.name: f.label for f in TASKS[task_key].features}
    rows = [
        {
            "Feature": labels.get(name, name),
            "Your value": _display_value(task_key, name, val),
            "SHAP value": float(s),
            "Effect": "raises" if s > 0 else ("lowers" if s < 0 else "none"),
        }
        for name, val, s in zip(exp.feature_names, exp.data, exp.values)
    ]
    df = pd.DataFrame(rows)
    return df.reindex(df["SHAP value"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def waterfall_figure(task_key: str, exp: shap.Explanation, max_display: int = 10):
    plt.close("all")
    # Put "name = readable value" in the labels, since raw codes like 2 or "M" read poorly.
    names = [f"{n} = {_display_value(task_key, n, v)}" for n, v in zip(exp.feature_names, exp.data)]
    shown = shap.Explanation(values=np.asarray(exp.values, dtype=float),
                             base_values=float(exp.base_values), feature_names=names)
    shap.plots.waterfall(shown, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 0.45 * min(len(exp.values), max_display) + 1.5)
    fig.tight_layout()
    return fig


# ---- Readable, plain-language views of a local explanation -------------------

# Contributions smaller than this (in probability points) are treated as negligible.
NEGLIGIBLE = 0.005


def _feature_phrase(task_key: str, name: str, value) -> str:
    feat = TASKS[task_key].feature(name)
    shown = _display_value(task_key, name, value)
    unit = f" {feat.unit}" if feat.unit and feat.kind == "number" and feat.unit != "count" else ""
    label = feat.label.split(" (")[0]
    return f"{label} = {shown}{unit}"


def contribution_frame(task_key: str, exp: shap.Explanation) -> pd.DataFrame:
    """One row per feature with a readable label, sorted by absolute contribution."""
    rows = []
    for name, val, s in zip(exp.feature_names, exp.data, exp.values):
        s = float(s)
        rows.append({
            "feature": name,
            "label": _feature_phrase(task_key, name, val),
            "shap": s,
            "direction": "Raises score" if s > 0 else ("Lowers score" if s < 0 else "No effect"),
        })
    df = pd.DataFrame(rows)
    return df.reindex(df["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def shap_bar_chart(task_key: str, exp: shap.Explanation, max_display: int = 10):
    """Diverging horizontal bar chart (Altair) of the largest SHAP contributions."""
    import altair as alt

    df = contribution_frame(task_key, exp).head(max_display).copy()
    df["points"] = df["shap"] * 100
    order = df["label"].tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
    )
    bars = base.mark_bar(cornerRadius=3).encode(
        x=alt.X("points:Q", title="Contribution to model score (percentage points)"),
        color=alt.Color(
            "direction:N",
            scale=alt.Scale(domain=["Raises score", "Lowers score", "No effect"],
                            range=["#dc2626", "#2563eb", "#94a3b8"]),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            alt.Tooltip("label:N", title="Input"),
            alt.Tooltip("points:Q", title="Points", format="+.1f"),
            alt.Tooltip("direction:N", title="Effect"),
        ],
    )
    text_pos = base.transform_filter("datum.points >= 0").mark_text(
        align="left", dx=4, fontSize=11, color="#334155"
    ).encode(x=alt.X("points:Q"), text=alt.Text("points:Q", format="+.1f"))
    text_neg = base.transform_filter("datum.points < 0").mark_text(
        align="right", dx=-4, fontSize=11, color="#334155"
    ).encode(x=alt.X("points:Q"), text=alt.Text("points:Q", format="+.1f"))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#64748b").encode(x="x:Q")
    return (bars + text_pos + text_neg + rule).properties(height=max(34 * len(df), 120))


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def plain_language_summary(task_key: str, exp: shap.Explanation, proba: float, threshold: float = 0.5) -> str:
    """A short paragraph describing the explanation without jargon."""
    df = contribution_frame(task_key, exp)
    base = float(exp.base_values)
    up = df[df["shap"] > NEGLIGIBLE].head(3)
    down = df[df["shap"] < -NEGLIGIBLE].head(3)

    side = "above" if proba >= threshold else "below"
    label = "positive" if proba >= threshold else "negative"
    parts = [
        f"The model gave a score of **{proba:.0%}**, which is {side} the {threshold:.0%} threshold, "
        f"so it predicted the **{label}** dataset label. On the reference data its average score is {base:.0%}."
    ]
    if not up.empty:
        items = [f"{r.label} ({r.shap * 100:+.0f} pts)" for r in up.itertuples()]
        parts.append(f"The inputs that pushed the score **up** most were {_join(items)}.")
    if not down.empty:
        items = [f"{r.label} ({r.shap * 100:+.0f} pts)" for r in down.itertuples()]
        parts.append(f"The inputs that pulled it **down** most were {_join(items)}.")
    if up.empty and down.empty:
        parts.append("No single input moved the score by much; it stays close to the average.")
    parts.append("These describe how this model behaves on its training data, not medical causes.")
    return " ".join(parts)
