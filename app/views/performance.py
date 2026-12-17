import pandas as pd
import streamlit as st

from core.schemas import TASKS
from core.ui import (
    METRIC_LABELS,
    MODEL_NAMES,
    chips,
    confusion_matrix_chart,
    cv_comparison_chart,
    cv_comparison_frame,
    cv_comparison_table,
    disclaimer_banner,
    empty_state,
    fold_scores_chart,
    footer,
    global_importance_chart,
    metric_cards,
    page_header,
    require_user,
    safe_bundle,
    show_image,
)

require_user()
page_header(
    "Model performance",
    "How each module's Logistic Regression and Random Forest compared in cross-validation, and how the chosen "
    "model did on the held-out test set.",
    "📊",
)
disclaimer_banner()
st.caption(
    "Method: each dataset was split into training (80%) and held-out test (20%) sets with stratification. "
    "Both models were tuned and compared with stratified 5-fold nested cross-validation on the training data only, "
    "the better one was chosen by ROC-AUC (ties broken by F1), and it was evaluated once on the test set."
)

tabs = st.tabs([f"{t.icon} {t.title}" for t in TASKS.values()])
for tab, (key, task) in zip(tabs, TASKS.items()):
    with tab:
        bundle, error = safe_bundle(key)
        if error:
            empty_state("Model unavailable", error, "🧩")
            continue
        meta = bundle["meta"]
        if meta.get("is_placeholder"):
            st.warning("This is a placeholder model trained on random data, so its metrics are meaningless.")

        chosen = meta.get("chosen_model_key", "")
        chips(
            (f"Chosen: {MODEL_NAMES.get(chosen, meta.get('model_name'))}", "teal"),
            (f"{meta.get('rows_used') or '?'} records used", "slate"),
            (f"train {meta.get('train_rows') or '?'} / test {meta.get('test_rows') or '?'}", "slate"),
        )
        if meta.get("selection_reason"):
            st.caption(f"Why this model: {meta['selection_reason']}.")

        # Dataset summary
        with st.expander("Dataset and target", expanded=False):
            counts = meta.get("class_counts") or {}
            st.markdown(
                f"- **Dataset:** {task.dataset}\n"
                f"- **Target:** `{task.target}`. {meta.get('target_meaning') or task.positive_label}\n"
                f"- **Class balance:** {counts.get('0', '?')} negative / {counts.get('1', '?')} positive\n"
                f"- **Duplicates dropped:** {meta.get('duplicates_dropped', 0)}\n"
                f"- **Trained (UTC):** {meta.get('trained_at', 'unknown')}\n"
                f"- **Caveat:** {task.caveat}"
            )
            for note in meta.get("notes") or []:
                st.caption(f"• {note}")

        # 1. LR vs RF
        st.subheader("Logistic Regression vs Random Forest")
        df = cv_comparison_frame(meta)
        if df.empty:
            empty_state("No cross-validation results", "The training report has no cv_summary section.", "📉")
        else:
            st.altair_chart(cv_comparison_chart(df), width="stretch")
            st.dataframe(cv_comparison_table(df, chosen), hide_index=True, width="stretch")
            st.caption("Error bars and ± show the standard deviation across the 5 outer folds.")
            cv_scores = meta.get("cv_scores")
            if cv_scores is not None and not cv_scores.empty:
                metric = st.selectbox(
                    "Per-fold scores for",
                    [m for m in METRIC_LABELS if m in set(cv_scores["metric"])],
                    format_func=lambda m: METRIC_LABELS[m],
                    key=f"{key}_fold_metric",
                )
                st.altair_chart(fold_scores_chart(cv_scores, metric), width="stretch")

        # 2. Held-out test
        st.subheader("Held-out test set (chosen model)")
        metrics = meta.get("metrics") or {}
        if not metrics:
            empty_state("No test metrics", "The training report has no test_metrics section.", "📉")
        else:
            metric_cards(metrics)
            cm = meta.get("confusion_matrix")
            c1, c2 = st.columns([1.2, 1])
            with c1:
                st.markdown("**Confusion matrix**")
                if cm:
                    st.altair_chart(confusion_matrix_chart(cm), width="stretch")
                else:
                    st.caption("No confusion matrix saved.")
            with c2:
                if cm:
                    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
                    st.markdown(
                        f"Out of **{tn + fp + fn + tp}** test records the model got **{tn + tp}** right.\n\n"
                        f"- **{tp}** positive records correctly flagged (true positives)\n"
                        f"- **{fn}** positive records missed (false negatives)\n"
                        f"- **{fp}** negative records wrongly flagged (false positives)\n"
                        f"- **{tn}** negative records correctly cleared (true negatives)"
                    )
                if meta.get("best_params"):
                    st.markdown("**Chosen hyperparameters**")
                    st.json(meta["best_params"], expanded=True)
            if meta.get("cm_plot_path"):
                with st.expander("Confusion matrix image from the training script"):
                    show_image(meta["cm_plot_path"], "Saved by the training script")

        # 3. Global SHAP
        st.subheader("Which inputs matter most overall (global SHAP)")
        gi = (meta.get("global_importance") or {}).get("feature_importance")
        if gi:
            st.altair_chart(global_importance_chart(key, gi), width="stretch")
            st.caption(
                "Average absolute SHAP contribution on the held-out test records. It shows what this model relies "
                "on, not what causes the disease."
            )
            with st.expander("SHAP summary plots from the training script"):
                c1, c2 = st.columns(2)
                with c1:
                    show_image(meta.get("global_bar_path"), "Mean |SHAP| feature importance")
                with c2:
                    show_image(meta.get("global_beeswarm_path"), "SHAP beeswarm summary")
        else:
            empty_state("No global SHAP summary", "Re-run training to generate shap_global_importance.json.", "🔍")

footer()
