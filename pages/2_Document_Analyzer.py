"""Document Analyzer page: PDF/TXT ingestion, candidate checkbox review, batch analysis & export."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import insert_batch
from document_processing import (
    DocumentProcessingError,
    extract_text_from_pdf,
    extract_text_from_txt,
)
from nlp.requirement_extractor import extract_requirements, filter_selected_candidates
from utils.ui_helpers import (
    build_document_csv_bytes,
    build_document_html_bytes,
    configure_page,
    format_confidence_display,
    get_available_models_info,
    predict_with_cached_model,
    render_disclaimer,
)

configure_page("Document Analyzer", "📄")

st.title("Document Analyzer")
st.caption("Upload a PDF or TXT specification, review extracted candidate requirements, and export results.")
render_disclaimer()

available_models, _, distilbert_notice = get_available_models_info()
if distilbert_notice:
    st.info(distilbert_notice)

uploaded_file = st.file_uploader(
    "Upload Specification Document (.pdf or .txt)",
    type=["pdf", "txt"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_sig = f"{uploaded_file.name}:{len(file_bytes)}"

    if st.session_state.get("doc_file_sig") != file_sig:
        st.session_state["doc_file_sig"] = file_sig
        st.session_state.pop("doc_analysis_results", None)
        try:
            if uploaded_file.name.lower().endswith(".pdf"):
                pages = extract_text_from_pdf(file_bytes, source_name=uploaded_file.name)
            else:
                pages = extract_text_from_txt(file_bytes, source_name=uploaded_file.name)

            candidates = extract_requirements(pages, source_file=uploaded_file.name)
            st.session_state["doc_pages"] = pages
            st.session_state["doc_candidates"] = candidates
            st.session_state["doc_error"] = None
        except DocumentProcessingError as exc:
            st.session_state["doc_pages"] = []
            st.session_state["doc_candidates"] = []
            st.session_state["doc_error"] = str(exc)

    if st.session_state.get("doc_error"):
        st.error(st.session_state["doc_error"])
    else:
        pages = st.session_state.get("doc_pages", [])
        candidates = st.session_state.get("doc_candidates", [])
        st.success(
            f"Extracted **{len(pages)}** non-empty page(s) and **{len(candidates)}** "
            f"candidate requirement(s) from `{uploaded_file.name}`."
        )

        if not candidates:
            st.warning(
                "No candidate requirement sentences matched extraction heuristics "
                "(shall/must/should/will, requirement IDs, bullets, or user stories)."
            )
        else:
            st.subheader("1. Review & Select Candidate Requirements")
            btn_c1, btn_c2, _ = st.columns([1, 1, 4])
            with btn_c1:
                if st.button("Select All"):
                    for c in candidates:
                        c["selected"] = True
            with btn_c2:
                if st.button("Deselect All"):
                    for c in candidates:
                        c["selected"] = False

            cand_df = pd.DataFrame(
                [
                    {
                        "Select": bool(c["selected"]),
                        "Candidate ID": c["candidate_id"],
                        "Page": c["page_number"],
                        "Signals": ", ".join(c["signals"]),
                        "Requirement Text": c["text"],
                    }
                    for c in candidates
                ]
            )
            edited_df = st.data_editor(
                cand_df,
                column_config={
                    "Select": st.column_config.CheckboxColumn("Select", default=True),
                    "Candidate ID": st.column_config.TextColumn("ID", disabled=True),
                    "Page": st.column_config.NumberColumn("Page", disabled=True),
                    "Signals": st.column_config.TextColumn("Extraction Signals", disabled=True),
                    "Requirement Text": st.column_config.TextColumn("Candidate Requirement", width="large"),
                },
                use_container_width=True,
                hide_index=True,
                key="candidate_editor",
            )

            # Sync user edits/checkboxes back
            selected_ids = set(
                edited_df.loc[edited_df["Select"] == True, "Candidate ID"].tolist()
            )
            edited_texts = dict(
                zip(edited_df["Candidate ID"], edited_df["Requirement Text"])
            )
            for c in candidates:
                c["selected"] = c["candidate_id"] in selected_ids
                if c["candidate_id"] in edited_texts:
                    c["text"] = str(edited_texts[c["candidate_id"]])

            selected_candidates = filter_selected_candidates(candidates)

            st.subheader("2. Run Ambiguity Analysis")
            run_c1, run_c2, run_c3 = st.columns([2, 1.5, 1.5])
            with run_c1:
                default_idx = available_models.index("Linear SVM") if "Linear SVM" in available_models else 0
                doc_model = st.selectbox("Select Model", options=available_models, index=default_idx)
            with run_c2:
                save_batch = st.checkbox("Save batch to Analysis History", value=True)
            with run_c3:
                st.metric("Selected Candidates", len(selected_candidates))

            if st.button("Analyze Selected Requirements", type="primary"):
                if not selected_candidates:
                    st.warning("Please select at least one candidate requirement.")
                else:
                    results = []
                    prog = st.progress(0.0, text="Analyzing selected requirements...")
                    for i, cand in enumerate(selected_candidates):
                        pred = predict_with_cached_model(cand["text"], doc_model)
                        pred["candidate_id"] = cand["candidate_id"]
                        pred["source_file"] = cand["source_file"]
                        pred["page_number"] = cand["page_number"]
                        results.append(pred)
                        prog.progress((i + 1) / len(selected_candidates))
                    prog.empty()

                    st.session_state["doc_analysis_results"] = results
                    if save_batch and results:
                        insert_batch(results)
                        st.success(f"Saved {len(results)} analyzed requirement(s) to Analysis History.")

if st.session_state.get("doc_analysis_results"):
    results = st.session_state["doc_analysis_results"]
    st.divider()
    st.subheader("3. Analysis Results & Report Export")

    counts = pd.Series([r["predicted_label"] for r in results]).value_counts().to_dict()
    m_cols = st.columns(4)
    for col, cls in zip(m_cols, ["Clear", "Vague", "Subjective", "Incomplete"]):
        col.metric(cls, counts.get(cls, 0))

    res_table = []
    for r in results:
        rule_txt = ", ".join(
            f"{f['matched_text']} [{f['category']}|{f['severity']}]"
            for f in r["rule_findings"]
        ) or "None"
        sug_txt = (
            f"Example (needs human validation): {r['suggestions'][0]['template']}"
            if r["suggestions"]
            else "None"
        )
        res_table.append(
            {
                "Page": r["page_number"],
                "Requirement": r["text"],
                "Model prediction": r["predicted_label"],
                "Confidence": format_confidence_display(
                    r["confidence"], r["confidence_type"], r["confidence_is_probability"]
                ),
                "Rule-based findings": rule_txt,
                "Suggested Improvement": sug_txt,
            }
        )
    st.dataframe(pd.DataFrame(res_table), use_container_width=True, hide_index=True)

    src_name = results[0].get("source_file", "document")
    dl_c1, dl_c2, _ = st.columns([1.2, 1.2, 3])
    with dl_c1:
        st.download_button(
            "Download CSV Report",
            data=build_document_csv_bytes(results),
            file_name=f"{Path(src_name).stem}_ambiguity_report.csv",
            mime="text/csv",
        )
    with dl_c2:
        st.download_button(
            "Download HTML Report",
            data=build_document_html_bytes(results, src_name),
            file_name=f"{Path(src_name).stem}_ambiguity_report.html",
            mime="text/html",
        )
