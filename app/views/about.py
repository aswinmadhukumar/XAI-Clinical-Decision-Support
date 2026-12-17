import streamlit as st

from core.schemas import TASKS
from core.ui import DISCLAIMER, footer, page_header

page_header("About this project", "What the prototype does, how it was built, and what it cannot do.", "ℹ️")
st.error(DISCLAIMER, icon="⚠️")

st.subheader("What it does")
st.markdown(
    "This web application brings three **independent** prediction modules into one place. Each module has its "
    "own dataset, preprocessing pipeline and trained model; the datasets are never merged. After a prediction, "
    "SHAP (SHapley Additive exPlanations) shows which inputs moved the model's score up or down, LIME (Local "
    "Interpretable Model-agnostic Explanations) gives a second, independent view, and a comparison notes where "
    "the two agree or differ. A what-if panel shows how the score would move if inputs changed, and each result "
    "can be downloaded as a PDF report."
)

st.subheader("Modules and datasets")
for t in TASKS.values():
    with st.container(border=True):
        st.markdown(f"**{t.icon} {t.title}** · {t.dataset}")
        st.caption(f"Target `{t.target}`: positive = {t.positive_label}. {t.caveat}")

st.subheader("How the models were built")
st.markdown(
    "1. Each dataset was inspected and cleaned separately (duplicates dropped, '?' and zero-coded "
    "measurements treated as missing where appropriate).\n"
    "2. It was split into a stratified 80% training set and a 20% held-out test set.\n"
    "3. **Logistic Regression** (with scaling) and **Random Forest** (no scaling) pipelines were tuned and "
    "compared with stratified 5-fold nested cross-validation on the training data only, so preprocessing never "
    "saw the test data.\n"
    "4. The model with the better cross-validated ROC-AUC (F1 as tie-break) was chosen and evaluated **once** "
    "on the held-out test set: accuracy, precision, recall, specificity, F1, ROC-AUC and a confusion matrix.\n"
    "5. SHAP explains each individual prediction (local) and the model overall (global); LIME adds a second "
    "local explanation.\n"
    "6. Predictions use a 50% decision threshold by default. The Threshold & calibration page shows how other "
    "thresholds would change precision, recall and F1 on the held-out test set, and an administrator can change "
    "the threshold each module uses."
)
st.page_link("views/performance.py", label="See the results on the Model performance page",
             icon=":material/monitoring:")

st.subheader("Limitations")
st.markdown(
    "- The datasets are small, old or survey-based and do not represent all populations.\n"
    "- The lung module predicts a **self-reported survey label**, not a clinical diagnosis or cancer risk.\n"
    "- A model score is not a personal probability of disease.\n"
    "- SHAP and LIME describe how the model behaves; they do not show medical causes. LIME is an approximation "
    "and can disagree with SHAP, especially when its local fit is weak.\n"
    "- Curves and threshold metrics come from small held-out test sets (56 to 154 records), so they are noisy.\n"
    "- The models have not been clinically validated and must not be used for real decisions."
)

st.subheader("Privacy and security")
st.markdown(
    "- Passwords are stored as salted bcrypt hashes in a local SQLite database; repeated failed sign-ins are "
    "throttled.\n"
    "- By default only the result of a prediction is saved. Input values are stored only if you tick the consent "
    "box, and administrators never see them.\n"
    "- Every input is validated on the server against the module's schema before it reaches a model."
)

st.subheader("Reference")
st.caption(
    "Based on the IEEE I-SMAC 2026 paper *Explainable AI-Driven Clinical Decision Support for Multi-Disease "
    "Detection* (DOI 10.1109/I-SMAC70384.2026.11747649). Performance figures from that paper are not results of "
    "this implementation."
)
footer()
