"""Model Performance page: displays saved CV, held-out, handwritten, public, and user test results."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from models.evaluate_model import _load_user_test_set, run_evaluation
from models.model_comparison import run_comparison
from utils.ui_helpers import (
    configure_page,
    load_saved_evaluation_artifacts,
    render_disclaimer,
)

configure_page("Model Performance", "📊")

st.title("Model Performance & Evaluation")
st.caption("Metrics loaded strictly from saved evaluation artifacts in reports/ and models/.")
render_disclaimer()

artifacts = load_saved_evaluation_artifacts()
cv_results = artifacts.get("cv_results")
eval_results = artifacts.get("evaluation_results")
split_manifest = artifacts.get("split_manifest")
metadata = artifacts.get("metadata") or {}
distilbert_summary = artifacts.get("distilbert_summary")
comp_df = artifacts.get("comparison_df")

if not cv_results or not eval_results:
    st.error(
        "Evaluation artifacts not found in `reports/`. Run `python models/train_model.py`, "
        "`python models/evaluate_model.py`, and `python models/model_comparison.py` first."
    )
    st.stop()

# --- Dataset Split & Limitations Banner ---
if split_manifest:
    st.warning(
        f"**Dataset Composition & Synthetic-Data Limitations:** The main corpus has "
        f"**{split_manifest['total_rows']}** rows (**{split_manifest['train_rows']}** train / "
        f"**{split_manifest['heldout_test_rows']}** held-out test, with `pattern_group` overlap = "
        f"`{split_manifest['pattern_group_overlap']}`), combining **140** verbatim public requirements "
        "(PROMISE NFR + PURE) and **660** domain-authored synthetic requirements. Because synthetic "
        "requirements form the majority of training data, generalization to unseen real-world SRS phrasing "
        "must be interpreted alongside the **public subset (`n=22`)** and **separate handwritten test set (`n=80`)**."
    )

# --- 1. 5-Fold Cross-Validation & 1-SD Statistical Note ---
st.subheader("1. 5-Fold Stratified Group Cross-Validation (Traditional Models, Training Split)")
selection_note = metadata.get("selection_note")
if selection_note:
    if metadata.get("clear_winner") is False:
        st.info(f"**Statistical Note (1-SD Rule):** {selection_note}")
    else:
        st.success(selection_note)

cv_rows = []
within_1_sd = set(metadata.get("within_1_sd_models", []))
for model_name, metrics in cv_results.items():
    cv_rows.append(
        {
            "Model": model_name,
            "Evaluation Protocol": "5-fold StratifiedGroupKFold CV",
            "Accuracy (mean ± std)": metrics["accuracy"]["formatted"],
            "Macro Precision (mean ± std)": metrics["precision_macro"]["formatted"],
            "Macro Recall (mean ± std)": metrics["recall_macro"]["formatted"],
            "Macro-F1 (mean ± std)": metrics["f1_macro"]["formatted"],
            "Within 1 SD of Top CV?": "Yes" if model_name in within_1_sd else "No",
        }
    )

if "DistilBERT" in eval_results:
    val_f1_str = (
        f"Internal Val Macro-F1: {distilbert_summary['best_val_f1_macro']:.4f}"
        if distilbert_summary and "best_val_f1_macro" in distilbert_summary
        else "N/A"
    )
    cv_rows.append(
        {
            "Model": "DistilBERT",
            "Evaluation Protocol": "single split, no cross-validation",
            "Accuracy (mean ± std)": "N/A (single split, no cross-validation)",
            "Macro Precision (mean ± std)": "N/A (single split, no cross-validation)",
            "Macro Recall (mean ± std)": "N/A (single split, no cross-validation)",
            "Macro-F1 (mean ± std)": f"{val_f1_str} (single split, no cross-validation)",
            "Within 1 SD of Top CV?": "N/A (single split)",
        }
    )

st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

# --- 2. Held-Out Test Split vs Handwritten Test Set vs Public Subset ---
st.subheader("2. Held-Out Split, Handwritten Test Set, Keyword-Light Check & Public Subset")
st.caption(
    "Note on Public Subset (`n=22`): Only 22 public requirements fall in the held-out split "
    "(~5–6 per class); because the sample size is small, a single prediction flip shifts Macro-F1 noticeably."
)

test_rows = []
for model_name, m_dict in eval_results.items():
    ho = m_dict.get("heldout_test", {})
    ho_syn = m_dict.get("heldout_synthetic", {})
    ho_pub = m_dict.get("heldout_public", {})
    hw = m_dict.get("handwritten_test", {})
    hw_kl = m_dict.get("handwritten_keyword_light", {})

    test_rows.append(
        {
            "Model": model_name,
            "Protocol": "single split, no cross-validation" if model_name == "DistilBERT" else "5-fold CV + full train fit",
            "Held-Out Acc (n=160)": round(ho.get("accuracy", 0.0), 4),
            "Held-Out Macro-F1 (n=160)": round(ho.get("f1_macro", 0.0), 4),
            "Synthetic Subset F1 (n=138)": round(ho_syn.get("f1_macro", 0.0), 4),
            "Public Subset F1 (n=22, small sample)": round(ho_pub.get("f1_macro", 0.0), 4),
            "Handwritten Acc (n=80)": round(hw.get("accuracy", 0.0), 4),
            "Handwritten Macro-F1 (n=80)": round(hw.get("f1_macro", 0.0), 4),
            "Keyword-Light Acc (n=32)": round(hw_kl.get("accuracy", 0.0), 4),
            "Keyword-Light Macro-F1 (n=32)": round(hw_kl.get("f1_macro", 0.0), 4),
        }
    )

st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)

# --- 3. User-Supplied Test Set Section ---
st.subheader("3. User Real-World Test Set (`data/user_test_set.csv`)")
user_df_live = _load_user_test_set()
has_user_eval = any("user_test_set" in m_dict for m_dict in eval_results.values())

if user_df_live is None and not has_user_eval:
    st.info(
        "`data/user_test_set.csv` currently has no labeled rows beyond its header (`text,label,source`). "
        "Add rows with labels in `Clear`, `Vague`, `Subjective`, `Incomplete` and re-run evaluation to inspect scores here."
    )
else:
    if user_df_live is not None:
        if st.button("Refresh User Test Set Evaluation"):
            with st.spinner("Evaluating all models on data/user_test_set.csv..."):
                run_evaluation()
                run_comparison()
            load_saved_evaluation_artifacts.clear()
            st.rerun()

    if has_user_eval:
        usr_rows = []
        for model_name, m_dict in eval_results.items():
            if "user_test_set" in m_dict:
                u = m_dict["user_test_set"]
                usr_rows.append(
                    {
                        "Model": model_name,
                        "Accuracy": round(u["accuracy"], 4),
                        "Macro Precision": round(u["precision_macro"], 4),
                        "Macro Recall": round(u["recall_macro"], 4),
                        "Macro-F1": round(u["f1_macro"], 4),
                    }
                )
        st.dataframe(pd.DataFrame(usr_rows), use_container_width=True, hide_index=True)
    elif user_df_live is not None:
        st.warning(
            f"Detected {len(user_df_live)} row(s) in `data/user_test_set.csv` not yet evaluated in `reports/evaluation_results.json`. "
            "Click **Refresh User Test Set Evaluation** above."
        )

# --- 4. Comparison Charts ---
st.subheader("4. Comparison Charts")
chart_paths = [
    ("Overall Model Comparison", config.REPORTS_DIR / "model_comparison_chart.png"),
    ("Per-Class F1: Held-Out Test Split", config.REPORTS_DIR / "per_class_f1_heldout.png"),
    ("Per-Class F1: Handwritten Test Set", config.REPORTS_DIR / "per_class_f1_handwritten.png"),
]
for title, cpath in chart_paths:
    if cpath.exists():
        st.markdown(f"**{title}**")
        st.image(str(cpath), use_container_width=True)

# --- 5. Confusion Matrices & Classification Reports ---
st.subheader("5. Confusion Matrices & Detailed Classification Reports")
model_choices = list(eval_results.keys())
split_choices = ["heldout_test", "handwritten_test"]
if has_user_eval:
    split_choices.append("user_test_set")

cm_c1, cm_c2 = st.columns(2)
with cm_c1:
    chosen_model = st.selectbox("Model", options=model_choices, key="cm_model")
with cm_c2:
    chosen_split = st.selectbox("Evaluation Split", options=split_choices, key="cm_split")

slug = chosen_model.lower().replace(" ", "_")
cm_img = config.REPORTS_DIR / f"confusion_matrix_{chosen_split}_{slug}.png"
rep_txt = config.REPORTS_DIR / f"classification_report_{chosen_split}_{slug}.txt"

det_c1, det_c2 = st.columns(2)
with det_c1:
    if cm_img.exists():
        st.image(str(cm_img), use_container_width=True)
    else:
        st.info(f"Confusion matrix image not found: `{cm_img.name}`")
with det_c2:
    if rep_txt.exists():
        st.code(rep_txt.read_text(encoding="utf-8"), language="text")
    else:
        split_metrics = eval_results.get(chosen_model, {}).get(chosen_split, {})
        if "classification_report_text" in split_metrics:
            st.code(split_metrics["classification_report_text"], language="text")
