"""Requirement Analyzer page: single-requirement inspection and cross-model comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from database.db import insert_record
from utils.ui_helpers import (
    configure_page,
    format_confidence_display,
    format_confidence_type,
    get_available_models_info,
    predict_with_cached_model,
    render_class_badge,
    render_disclaimer,
    render_highlighted_text,
)

configure_page("Requirement Analyzer", "🔎")

st.title("Requirement Analyzer")
st.caption("Analyze an individual software requirement using cached ML models and spaCy context rules.")
render_disclaimer()

available_models, distilbert_ready, distilbert_notice = get_available_models_info()
if distilbert_notice:
    st.info(distilbert_notice)

if "req_input_text" not in st.session_state:
    st.session_state["req_input_text"] = (
        "The portal should respond quickly and offer a user-friendly dashboard if necessary."
    )

st.markdown("**Quick Sample Requirements:**")
sample_cols = st.columns(4)
samples = [
    ("Clear", "The API shall return HTTP 200 within 250 ms for 95% of requests under 500 concurrent users."),
    ("Vague", "The system should respond quickly with minimal delay under heavy load."),
    ("Subjective", "The interface should be attractive, simple, and user-friendly."),
    ("Incomplete", "Audit records shall be archived under suitable conditions or purged when required."),
]
for col, (lbl, txt) in zip(sample_cols, samples):
    with col:
        if st.button(f"Load {lbl}", key=f"sample_{lbl}", use_container_width=True):
            st.session_state["req_input_text"] = txt

requirement_text = st.text_area(
    "Enter Software Requirement Statement",
    key="req_input_text",
    height=110,
    placeholder="e.g., The payment gateway shall respond within 2 seconds for 99% of transactions.",
)

ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([2, 1.5, 1.5])
with ctrl_c1:
    default_idx = available_models.index("Linear SVM") if "Linear SVM" in available_models else 0
    selected_model = st.selectbox(
        "Select Classifier",
        options=available_models,
        index=default_idx,
    )
with ctrl_c2:
    compare_all = st.toggle("Compare all models", value=False)
with ctrl_c3:
    save_to_db = st.checkbox("Save to Analysis History", value=True)

analyze_clicked = st.button("Analyze", type="primary")

if analyze_clicked:
    if not requirement_text.strip():
        st.warning("Please enter a non-empty requirement statement before analyzing.")
    else:
        try:
            primary_res = predict_with_cached_model(requirement_text, selected_model)
            st.session_state["last_single_result"] = primary_res

            if compare_all:
                st.session_state["last_compare_results"] = [
                    predict_with_cached_model(requirement_text, m_name)
                    for m_name in available_models
                ]
            else:
                st.session_state["last_compare_results"] = None

            if save_to_db:
                row_id = insert_record(
                    requirement_text=primary_res["text"],
                    predicted_class=primary_res["predicted_label"],
                    confidence=primary_res["confidence"],
                    confidence_type=primary_res["confidence_type"],
                    model_used=primary_res["model_used"],
                    rule_findings=primary_res["rule_findings"],
                    suggestions=primary_res["suggestions"],
                    source_file="manual_input",
                    page_number=None,
                )
                st.session_state["last_saved_row_id"] = row_id
            else:
                st.session_state["last_saved_row_id"] = None
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

if "last_single_result" in st.session_state:
    res = st.session_state["last_single_result"]
    if st.session_state.get("last_saved_row_id"):
        st.success(f"Saved to Analysis History (Record #{st.session_state['last_saved_row_id']}).")

    st.divider()

    # --- SECTION 1: MODEL PREDICTION (visually separated from rule engine) ---
    st.subheader("Model prediction")
    mp_col1, mp_col2 = st.columns([1.3, 1.7])
    with mp_col1:
        st.markdown(render_class_badge(res["predicted_label"]), unsafe_allow_html=True)
        st.markdown(
            f"**Model used:** `{res['model_used']}`  \n"
            f"**Confidence:** `{format_confidence_display(res['confidence'], res['confidence_type'], res['confidence_is_probability'])}`"
        )
        if not res["confidence_is_probability"]:
            st.warning(
                "Note: This value is a decision-score-based estimate, not a calibrated probability."
            )
    with mp_col2:
        st.markdown("**Class Score Distribution**")
        for cls in config.CLASSES:
            score = float(res["class_probabilities"].get(cls, 0.0))
            st.progress(min(max(score, 0.0), 1.0), text=f"{cls}: {score * 100:.1f}%")

    # --- Optional Side-by-Side Comparison Across All Models ---
    comp_list = st.session_state.get("last_compare_results")
    if comp_list:
        st.markdown("#### Side-by-Side Model Comparison")
        unique_preds = {item["predicted_label"] for item in comp_list}
        if len(unique_preds) > 1:
            st.warning(
                "Models disagree on this requirement! Review both the confidence types "
                "and the rule-based findings below before making a decision."
            )
        else:
            st.success(f"All {len(comp_list)} models agree on class **{next(iter(unique_preds))}**.")

        comp_rows = [
            {
                "Model": item["model_used"],
                "Predicted Class": item["predicted_label"],
                "Confidence": (
                    f"{item['confidence'] * 100:.1f}%"
                    if item["confidence_is_probability"]
                    else f"{item['confidence']:.3f}"
                ),
                "Confidence Type": format_confidence_type(
                    item["confidence_type"], item["confidence_is_probability"]
                ),
            }
            for item in comp_list
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.divider()

    # --- SECTION 2: RULE-BASED FINDINGS (kept strictly separate from ML predictions) ---
    st.subheader("Rule-based findings")
    st.markdown("**Highlighted Requirement Text (Exact Rule Offsets):**")
    st.markdown(
        render_highlighted_text(res["text"], res["rule_findings"]),
        unsafe_allow_html=True,
    )

    if res["rule_findings"]:
        rf_rows = [
            {
                "Phrase": f["matched_text"],
                "Category": f["category"],
                "Severity": f["severity"].upper(),
                "Offsets": f"{f['start_char']}:{f['end_char']}",
                "Context Note": f["context_note"] or "No mitigating numeric unit in sentence",
                "Reason": f["reason"],
            }
            for f in res["rule_findings"]
        ]
        st.dataframe(pd.DataFrame(rf_rows), use_container_width=True, hide_index=True)
    else:
        st.success("No rule-based ambiguity trigger phrases detected.")

    if res["quantified_evidence"]:
        ev_text = ", ".join(
            f"`{q['matched_text']}`" for q in res["quantified_evidence"]
        )
        st.markdown(f"**Quantified / Standard Evidence Detected:** {ev_text}")

    # --- SECTION 3: TEMPLATE SUGGESTIONS ---
    st.subheader("Suggested Improvements")
    if res["suggestions"]:
        for idx, sug in enumerate(res["suggestions"], start=1):
            with st.expander(
                f"Suggestion {idx}: {sug['issue_category']} ('{sug['trigger_text']}') — example, needs human validation",
                expanded=True,
            ):
                st.caption(f"**{sug['label']}**")
                st.code(sug["template"], language="text")
                st.markdown("**Assumptions Made:**")
                for assumption in sug["assumptions"]:
                    st.markdown(f"- {assumption}")
                st.caption(sug["validation_note"])
    else:
        st.success("No rewrite template triggered; requirement appears testable as written (human review still recommended).")
