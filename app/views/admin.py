import json

import altair as alt
import pandas as pd
import streamlit as st

from core import db
from core.auth import (
    admin_delete_prediction,
    admin_delete_user,
    admin_list_prediction_records,
    admin_set_active,
    admin_set_role,
    current_user,
    is_admin,
)
from core.schemas import TASKS
from core.ui import disclaimer_banner, empty_state, footer, page_header

if not is_admin():
    st.error("Admins only.")
    st.stop()

me = current_user()
page_header("Admin", "User management, application records, usage and the security audit log.", "🛡️")
disclaimer_banner()

users = db.list_users()
counts = db.aggregate_prediction_counts()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Users", len(users))
k2.metric("Active users", sum(1 for u in users if u["is_active"]))
k3.metric("Administrators", sum(1 for u in users if u["role"] == "admin"))
k4.metric("Saved predictions", sum(counts.values()))

t_users, t_records, t_usage, t_audit = st.tabs(["Users", "Prediction records", "Usage", "Audit log"])

with t_users:
    st.dataframe(
        pd.DataFrame([dict(u) for u in users]).rename(columns={
            "id": "ID", "username": "Username", "role": "Role", "is_active": "Active",
            "created_at": "Created (UTC)", "predictions": "Predictions",
        }),
        hide_index=True,
        width="stretch",
        column_config={"Active": st.column_config.CheckboxColumn()},
    )
    others = [u for u in users if u["id"] != me["id"]]
    if others:
        with st.container(border=True):
            st.markdown("**Manage a user**")
            target = st.selectbox("User", others, format_func=lambda u: f"{u['username']} ({u['role']})")
            confirm_action = st.checkbox("Confirm privileged account change")
            c1, c2, c3 = st.columns(3)
            new_role = "user" if target["role"] == "admin" else "admin"
            if c1.button(f"Make {new_role}", disabled=not confirm_action, width="stretch"):
                try:
                    admin_set_role(me, target["id"], new_role)
                    st.rerun()
                except (PermissionError, ValueError) as exc:
                    st.error(str(exc))
            if c2.button("Deactivate" if target["is_active"] else "Reactivate", disabled=not confirm_action,
                         width="stretch"):
                try:
                    admin_set_active(me, target["id"], not target["is_active"])
                    st.rerun()
                except (PermissionError, ValueError) as exc:
                    st.error(str(exc))
            if c3.button("Delete user and their history", disabled=not confirm_action, width="stretch"):
                try:
                    admin_delete_user(me, target["id"])
                    st.rerun()
                except (PermissionError, ValueError) as exc:
                    st.error(str(exc))
    else:
        empty_state("You are the only user", "Other accounts will appear here once people register.", "👥")

with t_records:
    st.caption("Result metadata across all users. Stored input values are never shown to administrators.")
    records = admin_list_prediction_records(me)
    if not records:
        empty_state("No prediction records yet", "", "🗂️")
    else:
        rec_df = pd.DataFrame([
            {
                "ID": r["id"],
                "When (UTC)": r["created_at"].replace("T", " ")[:19],
                "User": r["username"],
                "Module": TASKS[r["task"]].title if r["task"] in TASKS else r["task"],
                "Model score": float(r["probability"]),
                "Dataset label": "Positive" if r["predicted"] else "Negative",
                "Model": r["model_name"],
                "Inputs stored": bool(r["inputs_consented"]),
            }
            for r in records
        ])
        f1, f2 = st.columns(2)
        who = f1.selectbox("User", ["All"] + sorted(rec_df["User"].unique()))
        mod = f2.selectbox("Module", ["All"] + sorted(rec_df["Module"].unique()))
        view = rec_df
        if who != "All":
            view = view[view["User"] == who]
        if mod != "All":
            view = view[view["Module"] == mod]
        st.dataframe(
            view, hide_index=True, width="stretch",
            column_config={
                "Model score": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
                "Inputs stored": st.column_config.CheckboxColumn(),
            },
        )
        st.download_button("Export records CSV", view.to_csv(index=False), "all_prediction_records.csv",
                           "text/csv", icon=":material/download:")
        with st.container(border=True):
            st.markdown("**Delete a record**")
            rid = st.selectbox("Record", view["ID"].tolist(), format_func=lambda i: f"#{i}")
            ok = st.checkbox("Confirm deleting this record", key="confirm_admin_delete_record")
            if st.button("Delete record", disabled=not ok or rid is None, icon=":material/delete:"):
                try:
                    admin_delete_prediction(me, int(rid))
                    st.rerun()
                except (PermissionError, ValueError) as exc:
                    st.error(str(exc))

with t_usage:
    usage = pd.DataFrame([{"Module": TASKS[k].title, "Saved predictions": counts.get(k, 0)} for k in TASKS])
    c1, c2 = st.columns([1.3, 1])
    c1.altair_chart(
        alt.Chart(usage).mark_bar(cornerRadiusEnd=4, color="#0f766e").encode(
            x=alt.X("Saved predictions:Q", title="Saved predictions"),
            y=alt.Y("Module:N", title=None, sort="-x"),
            tooltip=["Module", "Saved predictions"],
        ).properties(height=180),
        width="stretch",
    )
    c2.dataframe(usage, hide_index=True, width="stretch")

with t_audit:
    logs = db.list_audit_logs(limit=100)
    if logs:
        audit = pd.DataFrame([dict(row) for row in logs])
        audit["metadata_json"] = audit["metadata_json"].map(lambda m: json.dumps(json.loads(m)) if m else "")
        st.dataframe(audit.rename(columns={
            "id": "ID", "created_at": "When (UTC)", "actor_username": "Actor", "action": "Action",
            "target_type": "Target type", "target_id": "Target", "metadata_json": "Details",
        }), hide_index=True, width="stretch")
    else:
        empty_state("No privileged actions recorded yet", "", "📜")
footer()
