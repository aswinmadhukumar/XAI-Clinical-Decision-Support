"""Counterfactual explanations: the smallest input changes that would flip the model's label.

SHAP and LIME say *why* the model gave a score. A counterfactual answers a
different question: *what would have to be different* for the model to give
the other dataset label at the current decision threshold.

Two searches run on the saved pipeline (nothing is refitted):

* **Single-input changes.** Each input is varied on its own across realistic
  values and the closest value that flips the label is kept. "Realistic" means
  inside the 2nd-98th percentile of the model's training reference rows, so the
  search does not suggest values the model has rarely seen. Zero-coded "not
  measured" values are never suggested.
* **Combined changes.** A greedy search applies, one at a time, the single
  change that moves the score furthest towards the threshold, until the label
  flips or a step limit is reached. It shows a short path when no single input
  is enough on its own.

Inputs that cannot change for a person (age, sex, pregnancies, family history
score) are left out by default. Results describe model behaviour only; they are
not advice on how to change anyone's health.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.models import ModelArtifactError, get_threshold, load_bundle
from core.schemas import NOT_MEASURED, TASKS, validate_inputs

# Inputs a person cannot change. They are excluded unless the caller asks for them.
FIXED_INPUTS = {
    "diabetes": {"Age", "Pregnancies", "DiabetesPedigreeFunction"},
    "heart": {"age", "sex"},
    "lung": {"AGE", "GENDER"},
}
GRID_POINTS = 60


@dataclass
class Change:
    feature: str
    label: str
    original: object
    new: object
    proba: float
    cost: float  # normalised distance (0-1) for numbers, 1 per changed category


def _feature_grid(task_key: str, feat, background: pd.DataFrame) -> list:
    """Candidate values for one input, in plausible ranges, cast to the schema's type."""
    if feat.kind == "select":
        return list(feat.options.keys())
    col = pd.to_numeric(background[feat.name], errors="coerce").dropna()
    if NOT_MEASURED in feat.help:
        col = col[col > 0]  # zero means "not measured" for these fields: never suggest it
    lo, hi = (float(np.percentile(col, 2)), float(np.percentile(col, 98))) if len(col) else (feat.min, feat.max)
    lo, hi = max(lo, float(feat.min)), min(hi, float(feat.max))
    if NOT_MEASURED in feat.help:
        lo = max(lo, float(feat.step or 1))
    if hi <= lo:
        return []
    step = float(feat.step or (hi - lo) / GRID_POINTS)
    n = int(round((hi - lo) / step)) + 1
    if n > GRID_POINTS:
        values = np.linspace(lo, hi, GRID_POINTS)
    else:
        values = lo + step * np.arange(n)
    values = np.round(np.round(values / step) * step, 6)
    is_int = isinstance(feat.step, int)
    out = sorted({int(round(v)) if is_int else float(v) for v in values})
    return [v for v in out if feat.min <= v <= feat.max]


def _cost(feat, original, new) -> float:
    if feat.kind == "select":
        return 0.0 if str(original) == str(new) else 1.0
    span = float(feat.max) - float(feat.min)
    return abs(float(new) - float(original)) / span if span else 0.0


def _score_many(task_key: str, rows: list[dict]) -> np.ndarray:
    bundle = load_bundle(task_key)
    if bundle is None:
        raise ModelArtifactError(f"Model artifact for '{task_key}' is unavailable.")
    cols = TASKS[task_key].feature_names
    frame = pd.DataFrame(rows, columns=cols).astype(bundle["background"][cols].dtypes.to_dict())
    return bundle["pipeline"].predict_proba(frame)[:, 1]


def _candidates(task_key: str, base: dict, features: list, background: pd.DataFrame) -> list[tuple]:
    """(feature, new value) pairs that differ from the base record."""
    out = []
    for feat in features:
        for v in _feature_grid(task_key, feat, background):
            if _cost(feat, base[feat.name], v) > 0:
                out.append((feat, v))
    return out


def counterfactuals(task_key: str, inputs: dict, threshold: float | None = None, include_fixed: bool = False,
                    max_steps: int = 6) -> dict:
    """Search for label-flipping changes. Returns a dict with the base score, target label,
    `single` (DataFrame of one-input flips, closest first) and `path` (greedy multi-step changes)."""
    base = validate_inputs(task_key, inputs)
    task = TASKS[task_key]
    bundle = load_bundle(task_key)
    if bundle is None:
        raise ModelArtifactError(f"Model artifact for '{task_key}' is unavailable.")
    threshold = get_threshold(task_key) if threshold is None else float(threshold)
    background = bundle["background"]
    fixed = set() if include_fixed else FIXED_INPUTS.get(task_key, set())
    features = [f for f in task.features if f.name not in fixed]

    base_proba = float(_score_many(task_key, [base])[0])
    base_label = int(base_proba >= threshold)
    target = 1 - base_label

    def flips(p: float) -> bool:
        return (p >= threshold) if target == 1 else (p < threshold)

    # ---- single-input changes -------------------------------------------------
    cands = _candidates(task_key, base, features, background)
    rows = [{**base, feat.name: v} for feat, v in cands]
    probas = _score_many(task_key, rows) if rows else np.array([])
    best: dict[str, Change] = {}
    for (feat, v), p in zip(cands, probas):
        if not flips(float(p)):
            continue
        ch = Change(feat.name, feat.label, base[feat.name], v, float(p), _cost(feat, base[feat.name], v))
        if feat.name not in best or ch.cost < best[feat.name].cost:
            best[feat.name] = ch
    single = sorted(best.values(), key=lambda c: (c.cost, abs(c.proba - threshold)))

    # ---- greedy combined path ---------------------------------------------------
    path: list[Change] = []
    current, current_p, used = dict(base), base_proba, set()
    if not single:
        for _ in range(max_steps):
            options = [(f, v) for f, v in _candidates(task_key, current, features, background) if f.name not in used]
            if not options:
                break
            ps = _score_many(task_key, [{**current, f.name: v} for f, v in options])
            # Move towards the target label; prefer the biggest score shift per unit of change.
            gains = (ps - current_p) if target == 1 else (current_p - ps)
            costs = np.array([max(_cost(f, base[f.name], v), 0.02) for f, v in options])
            score = np.where(gains > 0, gains / np.sqrt(costs), -np.inf)
            i = int(np.argmax(score))
            if not np.isfinite(score[i]):
                break
            f, v = options[i]
            path.append(Change(f.name, f.label, base[f.name], v, float(ps[i]), _cost(f, base[f.name], v)))
            current[f.name], current_p = v, float(ps[i])
            used.add(f.name)
            if flips(current_p):
                break
    path_flips = bool(path) and flips(path[-1].proba)

    return {
        "base_proba": base_proba,
        "base_label": base_label,
        "target_label": target,
        "threshold": threshold,
        "single": single,
        "path": path,
        "path_flips": path_flips,
        "excluded": sorted(task.feature(n).label for n in fixed),
        "searched": len(features),
    }


def display(task_key: str, name: str, value) -> str:
    from core.explain import _display_value

    feat = TASKS[task_key].feature(name)
    text = _display_value(task_key, name, value)
    return f"{text} {feat.unit}".strip() if feat.kind == "number" and feat.unit and feat.unit != "count" else text


def single_frame(task_key: str, result: dict, top: int = 8) -> pd.DataFrame:
    rows = []
    for c in result["single"][:top]:
        feat = TASKS[task_key].feature(c.feature)
        if feat.kind == "number":
            delta = float(c.new) - float(c.original)
            change = f"{'+' if delta > 0 else '−'}{abs(delta):g}"
        else:
            change = "switch"
        rows.append({
            "Input": c.label.split(" (")[0],
            "Current": display(task_key, c.feature, c.original),
            "Would need": display(task_key, c.feature, c.new),
            "Change": change,
            "New score": c.proba,
        })
    return pd.DataFrame(rows, columns=["Input", "Current", "Would need", "Change", "New score"])


def summary_text(task_key: str, result: dict) -> str:
    now = "Positive" if result["base_label"] else "Negative"
    other = "Positive" if result["target_label"] else "Negative"
    t = result["threshold"]
    head = (f"The model currently gives **{result['base_proba']:.0%}**, a **{now}** label at the {t:.0%} threshold. ")
    if result["single"]:
        c = result["single"][0]
        return head + (
            f"The smallest single change that would make it **{other}** is **{c.label.split(' (')[0]}** from "
            f"{display(task_key, c.feature, c.original)} to **{display(task_key, c.feature, c.new)}** "
            f"(score {c.proba:.0%}). {len(result['single'])} of the {result['searched']} inputs searched can flip the "
            "label on their own."
        )
    if result["path_flips"]:
        return head + (f"No single input flips the label on its own, but changing **{len(result['path'])}** inputs "
                       f"together would make it **{other}**, as shown below.")
    if result["path"]:
        return head + (f"No realistic change to the {result['searched']} inputs searched flips the label. Changing "
                       f"{len(result['path'])} inputs together only reaches {result['path'][-1].proba:.0%}, so the "
                       "model is confident on this record.")
    return head + "No realistic change to the searched inputs moves the score towards the other label."
