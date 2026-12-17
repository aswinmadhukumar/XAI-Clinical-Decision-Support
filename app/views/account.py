import streamlit as st

from core import db
from core.auth import change_password, user_list_predictions
from core.ui import footer, page_header, require_user

user = require_user()
page_header("My account", "Your account details and password.", "👤")

row = db.get_user_by_id(user["id"])
c1, c2, c3 = st.columns(3)
c1.metric("Username", user["username"])
c2.metric("Role", "Administrator" if user["role"] == "admin" else "User")
c3.metric("Saved predictions", len(user_list_predictions(user)))
st.caption(f"Account created (UTC): {row['created_at'].replace('T', ' ')}")

st.subheader("Change password")
with st.form("change_password", clear_on_submit=True):
    current = st.text_input("Current password", type="password")
    new = st.text_input("New password (at least 8 characters)", type="password")
    confirm = st.text_input("Confirm new password", type="password")
    if st.form_submit_button("Update password", type="primary"):
        try:
            change_password(user, current, new, confirm)
            st.success("Password updated.")
        except (PermissionError, ValueError) as exc:
            st.error(str(exc))
st.caption("Passwords are stored only as salted bcrypt hashes.")
footer()
