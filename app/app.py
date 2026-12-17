"""Entry point: `streamlit run app.py`."""
import logging
from pathlib import Path

import streamlit as st

from core import db
from core.auth import current_user, is_admin, logout
from core.ui import inject_css, sidebar_brand

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(
    page_title="XAI Clinical Decision Support",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)
db.init_db()
inject_css()
ASSETS = Path(__file__).resolve().parent / "assets"
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "mark.svg"))

login_page = st.Page("views/login.py", title="Sign in", icon=":material/login:")
dashboard = st.Page("views/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True)
diabetes = st.Page("views/diabetes.py", title="Diabetes", icon=":material/water_drop:")
heart = st.Page("views/heart.py", title="Heart disease", icon=":material/favorite:")
lung = st.Page("views/lung.py", title="Lung cancer (survey)", icon=":material/air:")
explain_page = st.Page("views/explanation.py", title="Explanation viewer", icon=":material/insights:")
batch = st.Page("views/batch.py", title="Batch prediction (CSV)", icon=":material/upload_file:")
history = st.Page("views/history.py", title="Prediction history", icon=":material/history:")
performance = st.Page("views/performance.py", title="Model performance", icon=":material/monitoring:")
datasets = st.Page("views/datasets.py", title="Dataset explorer", icon=":material/bar_chart:")
thresholds = st.Page("views/thresholds.py", title="Threshold & calibration", icon=":material/tune:")
about = st.Page("views/about.py", title="About & limitations", icon=":material/info:")
account = st.Page("views/account.py", title="My account", icon=":material/person:")
admin = st.Page("views/admin.py", title="Admin", icon=":material/admin_panel_settings:")

user = current_user()
if user is None:
    # Register every page (hidden) so a refreshed deep link shows the sign-in form, not "Page not found".
    login_page = st.Page("views/login.py", title="Sign in", icon=":material/login:", default=True)
    dashboard = st.Page("views/dashboard.py", title="Dashboard", icon=":material/dashboard:")
    protected = [dashboard, diabetes, heart, lung, batch, explain_page, history, performance, datasets, thresholds,
                 about, account, admin]
    pg = st.navigation([login_page, *protected], position="hidden")
    if pg.title != "Sign in":
        from core.login_ui import render_login

        render_login()
        st.stop()
else:
    sections = {
        "Home": [dashboard],
        "Predict": [diabetes, heart, lung, batch],
        "Review": [explain_page, history],
        "Models": [performance, datasets, thresholds, about],
        "Account": [account],
    }
    if is_admin():
        sections["Admin"] = [admin]
    pg = st.navigation(sections, expanded=True)
    with st.sidebar:
        sidebar_brand(user)
        if st.button("Sign out", icon=":material/logout:", width="stretch"):
            logout()
            st.rerun()
        st.markdown(
            '<div class="xai-side-note">⚠️ Educational prototype. Not a diagnostic tool. Outputs estimate dataset '
            "labels only and must not guide diagnosis or treatment.</div>",
            unsafe_allow_html=True,
        )

pg.run()
