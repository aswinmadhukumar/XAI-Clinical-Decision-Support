import json

import streamlit as st

from core.auth import user_get_prediction, user_list_predictions
from core.models import DEFAULT_THRESHOLD, get_threshold, label_for, predict
from core.schemas import TASKS
from core.ui import (
    disclaimer_banner,
    empty_state,
    footer,
    page_header,
    pdf_download,
    require_user,
    safe_bundle,
    show_explanation,
    show_result,
)

user = require_user()
page_header("Explanation viewer", "Reopen the SHAP and LIME explanations for a saved prediction that includes your "
            "consented input values.", "🔍")
disclaimer_banner()

rows = [r for r in user_list_predictions(user) if r["inputs_json"]]
if not rows:
    empty_state(
        "Nothing to explain yet",
        "Only predictions saved with your consent to store inputs can be reopened here. Tick the consent box "
        "on a prediction page before you run it.",
        "🔍",
    )
    footer()
    st.stop()

ids = [r["id"] for r in rows]
default = st.session_state.get("explain_prediction_id")
index = ids.index(default) if default in ids else 0
sel = st.selectbox(
    "Saved prediction",
    ids,
    index=index,
    format_func=lambda i: next(
        f"#{r['id']} · {TASKS[r['task']].icon} {TASKS[r['task']].title} · {r['created_at'].replace('T', ' ')[:16]} UTC"
        for r in rows if r["id"] == i
    ),
)

try:
    rec = user_get_prediction(user, int(sel))
except PermissionError as exc:
    st.error(str(exc))
    st.stop()

task_key = rec["task"]
inputs = json.loads(rec["inputs_json"])

bundle, error = safe_bundle(task_key)
if error:
    empty_state("Model unavailable", error, "🧩")
    st.stop()

saved_threshold = rec["threshold"] if rec["threshold"] is not None else DEFAULT_THRESHOLD
threshold = get_threshold(task_key)
st.subheader("Saved result")
show_result(task_key, rec["probability"], rec["predicted"], saved_threshold)
if abs(saved_threshold - threshold) > 1e-9:
    st.info(f"This record was labelled with a {saved_threshold:.0%} threshold. Predictions now use "
            f"{threshold:.0%}, which would label it {'Positive' if label_for(rec['probability'], threshold) else 'Negative'}.",
            icon="🎚️")
try:
    proba_now, _ = predict(task_key, inputs)
except ValueError as exc:
    st.error(f"The stored inputs no longer pass validation: {exc}")
    st.stop()
if abs(proba_now - rec["probability"]) > 1e-6:
    st.warning(
        f"The model has changed since this prediction was saved. The current model gives "
        f"{proba_now:.1%}, and the explanation below is for the current model."
    )
exp = show_explanation(task_key, inputs, proba_now, threshold, key=f"viewer_{sel}")
if exp is not None:
    pdf_download(task_key, inputs, proba_now, label_for(proba_now, threshold), threshold, exp, bundle,
                 key=f"explain_pdf_{sel}", created_at=rec["created_at"], record_id=int(sel))
footer()
