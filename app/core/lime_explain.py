"""LIME explanations for a single prediction, and a comparison with SHAP.

LIME perturbs the record many times, scores the perturbed copies with the saved
pipeline, and fits a small weighted linear model around this one record. Its
weights say how much each input's value moved the score in that local fit.
Like the SHAP explainer it works on the raw input columns, so the two can be
compared field by field.

Select-type inputs (sex, chest pain type, survey Yes/No answers, ...) are
treated as categories; numbers are binned into quartiles of the reference data,
which is why LIME describes them as ranges such as "Glucose > 140".
"""
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from core.explain import NEGLIGIBLE, _feature_phrase, _join, contribution_frame
from core.models import ModelArtifactError, load_bundle, to_frame
from core.schemas import TASKS, validate_inputs

LIME_SAMPLES = 3000
LIME_SEED = 42


def explain_lime(task_key: str, inputs: dict, num_samples: int = LIME_SAMPLES) -> dict:
    """Return {'frame', 'intercept', 'local_pred', 'score'} for the positive label."""
    validated = validate_inputs(task_key, inputs)
    bundle = load_bundle(task_key)
    if bundle is None:
        raise ModelArtifactError(f"Model artifact for '{task_key}' is unavailable.")
    task = TASKS[task_key]
    pipe = bundle["pipeline"]
    cols = task.feature_names
    background = bundle["background"][cols].copy()
    dtypes = background.dtypes.to_dict()
    X = to_frame(task_key, validated, like=background)
    # LIME's sampler cannot handle gaps in the reference rows (heart 'ca'/'thal'),
    # so fill them with the column's most common value or median.
    for f in task.features:
        if background[f.name].isna().any():
            fill = background[f.name].mode().iloc[0] if f.kind == "select" else background[f.name].median()
            background[f.name] = background[f.name].fillna(fill)

    # LIME needs a numeric matrix: categories become integer codes 0..k-1.
    cat_idx, codes = [], {}
    for i, f in enumerate(task.features):
        if f.kind == "select":
            values = list(dict.fromkeys([*f.options.keys(), *background[f.name].dropna().tolist()]))
            codes[f.name] = values
            cat_idx.append(i)

    def norm(v):
        # 0, 0.0 and "0" are the same category; "M"/"F" stay text.
        try:
            return float(v)
        except (TypeError, ValueError):
            return str(v)

    def encode(df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        for c, values in codes.items():
            lookup = {norm(v): j for j, v in enumerate(values)}
            df[c] = [lookup[norm(v)] for v in df[c]]
        return df.to_numpy(dtype=float)

    def predict_fn(data: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(data, columns=cols)
        for c, values in codes.items():
            frame[c] = [values[int(round(j))] for j in frame[c]]
        p = pipe.predict_proba(frame.astype(dtypes))[:, 1]
        return np.column_stack([1 - p, p])

    explainer = LimeTabularExplainer(
        encode(background),
        mode="classification",
        feature_names=cols,
        categorical_features=cat_idx,
        categorical_names={i: [str(task.features[i].options.get(v, v)) for v in codes[task.features[i].name]]
                           for i in cat_idx},
        class_names=["negative", "positive"],
        discretize_continuous=True,
        random_state=LIME_SEED,
    )
    row = encode(X)[0]
    exp = explainer.explain_instance(row, predict_fn, labels=(1,), num_features=len(cols), num_samples=num_samples)

    # as_list() is built from as_map() in the same order, so they can be zipped.
    ordered = exp.as_map()[1]
    cond_list = exp.as_list(label=1)
    rows = []
    for (idx, w), (cond, _) in zip(ordered, cond_list):
        name = cols[idx]
        rows.append({
            "feature": name,
            "label": _feature_phrase(task_key, name, X.at[0, name]),
            "condition": _readable_condition(task_key, name, cond),
            "lime": float(w),
            "direction": "Raises score" if w > 0 else ("Lowers score" if w < 0 else "No effect"),
        })
    df = pd.DataFrame(rows)
    df = df.reindex(df["lime"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {
        "frame": df,
        "intercept": float(exp.intercept[1]),
        "local_pred": float(np.ravel(exp.local_pred)[0]),
        "score": float(exp.score),
    }


def _readable_condition(task_key: str, name: str, cond: str) -> str:
    """'thal=Normal' -> 'Thalassemia = Normal'; '96.75 < Glucose <= 114.50' keeps its range."""
    label = TASKS[task_key].feature(name).label.split(" (")[0]
    if cond.startswith(f"{name}="):
        return f"{label} = {cond[len(name) + 1:]}"
    return cond.replace(name, label, 1)


def lime_bar_chart(lime_result: dict, max_display: int = 10):
    """Diverging bar chart of LIME weights, styled like the SHAP chart."""
    import altair as alt

    df = lime_result["frame"].head(max_display).copy()
    df["points"] = df["lime"] * 100
    order = df["condition"].tolist()
    base = alt.Chart(df).encode(y=alt.Y("condition:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)))
    bars = base.mark_bar(cornerRadius=3).encode(
        x=alt.X("points:Q", title="LIME weight (percentage points of model score)"),
        color=alt.Color(
            "direction:N",
            scale=alt.Scale(domain=["Raises score", "Lowers score", "No effect"],
                            range=["#dc2626", "#2563eb", "#94a3b8"]),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[alt.Tooltip("label:N", title="Your input"), alt.Tooltip("condition:N", title="LIME rule"),
                 alt.Tooltip("points:Q", title="Points", format="+.1f")],
    )
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#64748b").encode(x="x:Q")
    return (bars + rule).properties(height=max(34 * len(df), 120))


# ---- SHAP vs LIME -----------------------------------------------------------

def comparison_frame(task_key: str, shap_exp, lime_result: dict) -> pd.DataFrame:
    """One row per feature: both raw weights, each method's share of total |weight|, ranks, agreement."""
    s = contribution_frame(task_key, shap_exp)[["feature", "label", "shap"]]
    lf = lime_result["frame"][["feature", "condition", "lime"]]
    df = s.merge(lf, on="feature", how="left").fillna({"lime": 0.0, "condition": ""})
    for col in ("shap", "lime"):
        total = df[col].abs().sum()
        df[f"{col}_share"] = df[col] / total if total else 0.0
        df[f"{col}_rank"] = df[col].abs().rank(ascending=False, method="min").astype(int)

    def agree(r) -> str:
        small_s, small_l = abs(r.shap) < NEGLIGIBLE, abs(r.lime) < NEGLIGIBLE
        if small_s and small_l:
            return "Both negligible"
        if small_s or small_l:
            return "Only one method"
        return "Same direction" if np.sign(r.shap) == np.sign(r.lime) else "Opposite direction"

    df["agreement"] = df.apply(agree, axis=1)
    return df.sort_values("shap_rank").reset_index(drop=True)


def comparison_chart(cmp: pd.DataFrame, max_display: int = 10):
    """Grouped bars of each method's signed share of total influence."""
    import altair as alt

    top = cmp.head(max_display)
    long = pd.concat([
        pd.DataFrame({"label": top["label"], "Method": "SHAP", "share": top["shap_share"] * 100}),
        pd.DataFrame({"label": top["label"], "Method": "LIME", "share": top["lime_share"] * 100}),
    ])
    order = top["label"].tolist()
    return alt.Chart(long).mark_bar(cornerRadius=2).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=300)),
        yOffset=alt.YOffset("Method:N", sort=["SHAP", "LIME"]),
        x=alt.X("share:Q", title="Signed share of total influence (%)"),
        color=alt.Color("Method:N", scale=alt.Scale(domain=["SHAP", "LIME"], range=["#0f766e", "#f59e0b"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["label", "Method", alt.Tooltip("share:Q", format="+.1f", title="Share (%)")],
    ).properties(height=max(44 * len(top), 140))


def rank_correlation(cmp: pd.DataFrame) -> float:
    """Spearman correlation between the two methods' importance ranks (1 = identical order)."""
    if len(cmp) < 3:
        return float("nan")
    return float(cmp["shap_rank"].corr(cmp["lime_rank"], method="spearman"))


def agreement_summary(task_key: str, cmp: pd.DataFrame, lime_result: dict, top_k: int = 3) -> str:
    """Plain-language note on where SHAP and LIME agree or differ."""
    def short(label: str) -> str:
        return label.split(" = ")[0]

    shap_top = cmp.nsmallest(top_k, "shap_rank")
    lime_top = cmp.nsmallest(top_k, "lime_rank")
    common = [short(r.label) for r in shap_top.itertuples() if r.feature in set(lime_top["feature"])]
    parts = []
    if len(common) == top_k:
        parts.append(f"SHAP and LIME **agree** on the {top_k} most influential inputs: {_join(common)}.")
    elif common:
        parts.append(f"Both methods rank {_join(common)} among the top {top_k} inputs.")
    else:
        parts.append(f"The two methods pick **different** top {top_k} inputs, so treat the explanation with caution.")

    only_shap = [short(r.label) for r in shap_top.itertuples() if r.feature not in set(lime_top["feature"])]
    only_lime = [short(r.label) for r in lime_top.itertuples() if r.feature not in set(shap_top["feature"])]
    if only_shap or only_lime:
        bits = []
        if only_shap:
            bits.append(f"SHAP gives more weight to {_join(only_shap)}")
        if only_lime:
            bits.append(f"LIME gives more weight to {_join(only_lime)}")
        text = "; ".join(bits)
        parts.append(text[0].upper() + text[1:] + ".")

    opposite = [short(r.label) for r in cmp.itertuples() if r.agreement == "Opposite direction"]
    if opposite:
        parts.append(f"They **disagree on direction** for {_join(opposite)}: one says it raises the score, "
                     "the other says it lowers it.")
    else:
        parts.append("Wherever both methods see a real effect, they agree on whether it raises or lowers the score.")

    rho = rank_correlation(cmp)
    if not np.isnan(rho):
        level = "closely" if rho >= 0.7 else ("partly" if rho >= 0.4 else "weakly")
        parts.append(f"Their overall ranking of inputs matches {level} (rank correlation {rho:.2f}).")
    r2 = lime_result.get("score", float("nan"))
    if r2 < 0.5:
        parts.append(f"LIME's simple local model fits this record only loosely (R² {r2:.2f}, which is common for "
                     "LIME), so read its weights as rough and give SHAP more weight where they differ.")
    parts.append("SHAP splits the score exactly across inputs; LIME fits an approximate local rule, "
                 "so small differences are expected.")
    return " ".join(parts)
