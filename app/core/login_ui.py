"""Sign-in, registration and admin bootstrap screen."""
import streamlit as st

from core.auth import (
    admin_bootstrap_available,
    bootstrap_admin,
    login,
    register,
    validate_new_account,
)
from core.ui import DISCLAIMER, chips, hero


def render_login() -> None:
    left, mid, right = st.columns([1, 2.2, 1])
    with mid:
        hero(
            "Explainable AI for",
            "Diabetes, heart disease and lung cancer survey-label prediction, with SHAP, LIME and counterfactual "
            "explanations for every result.",
            eyebrow="XAI Clinical · Decision support prototype",
            accent="clinical decisions",
        )
        chips(("3 separate models", "teal"), ("SHAP · LIME · counterfactuals", "teal"), ("Batch CSV scoring", "slate"),
              ("Academic prototype", "amber"))
        st.write("")
        st.warning(DISCLAIMER, icon="⚠️")

        tabs = ["Sign in", "Create account"]
        if admin_bootstrap_available():
            tabs.append("Admin bootstrap")
        tab_objs = st.tabs(tabs)

        with tab_objs[0]:
            with st.form("login"):
                username = st.text_input("Username", placeholder="your username")
                password = st.text_input("Password", type="password")
                if st.form_submit_button("Sign in", type="primary", width="stretch"):
                    if login(username.strip(), password):
                        st.rerun()
                    else:
                        st.error(
                            "Unable to sign in. Check your username and password, or wait a few minutes after "
                            "repeated failed attempts."
                        )

        with tab_objs[1]:
            with st.form("register"):
                new_user = st.text_input("Choose a username", help="3-32 characters: letters, digits, '.', '_' or '-'.")
                new_pw = st.text_input("Password (at least 8 characters)", type="password")
                confirm = st.text_input("Confirm password", type="password")
                agree = st.checkbox("I understand this app is for education only and is not a diagnostic tool.")
                if st.form_submit_button("Create account", width="stretch"):
                    error = validate_new_account(new_user.strip(), new_pw, confirm)
                    if not agree:
                        error = "Please confirm you understand the disclaimer."
                    if error:
                        st.error(error)
                    else:
                        register(new_user.strip(), new_pw)
                        st.success("Account created. Switch to the Sign in tab to continue.")
            st.caption("Passwords are stored only as salted bcrypt hashes in the local SQLite database.")

        if admin_bootstrap_available() and len(tab_objs) > 2:
            with tab_objs[2]:
                st.info("One-time administrator setup (requires the server-side `XAI_ADMIN_BOOTSTRAP_SECRET`).")
                with st.form("bootstrap_admin"):
                    admin_user = st.text_input("Admin username")
                    admin_pw = st.text_input("Admin password (at least 8 characters)", type="password")
                    admin_confirm = st.text_input("Confirm admin password", type="password")
                    secret = st.text_input("Bootstrap secret", type="password")
                    agree_admin = st.checkbox("I understand this app is an educational research prototype only.")
                    if st.form_submit_button("Create administrator"):
                        if not agree_admin:
                            st.error("Please confirm you understand the disclaimer.")
                        else:
                            try:
                                bootstrap_admin(admin_user.strip(), admin_pw, admin_confirm, secret)
                                st.success("Administrator account created. You can sign in now.")
                            except (PermissionError, ValueError) as exc:
                                st.error(str(exc))
