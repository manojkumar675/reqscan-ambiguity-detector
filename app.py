"""Home page and multipage router for the Requirement Ambiguity Detection System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.ui_helpers import CLASS_STYLES, configure_page, render_class_badge, render_disclaimer


def render_home_page() -> None:
    """Render the Home dashboard overview and navigation links."""
    st.title("AI-Based Software Requirement Ambiguity Detection System")
    st.caption(
        "M.Tech CSE Mini Project | Open-Source NLP + Machine Learning Decision Support"
    )
    render_disclaimer()

    st.markdown(
        """
        ### Introduction
        Ambiguous, vague, subjective, or incomplete software requirements are a primary source
        of rework, misaligned acceptance tests, and downstream defects in software engineering.
        This tool combines **calibrated supervised text classifiers** (`Logistic Regression`,
        `Linear SVM`, `Random Forest`, and optional `DistilBERT`) with a **context-aware
        spaCy rule engine** and **template-based rewrite guidance** to assist requirements
        reviewers before implementation begins.
        """
    )

    col_obj, col_arch = st.columns(2)
    with col_obj:
        st.markdown(
            """
            ### Project Objectives
            1. Classify single requirement statements into **`Clear`**, **`Vague`**, **`Subjective`**, or **`Incomplete`**.
            2. Keep **Model Predictions** cleanly separated from deterministic **Rule-Based Findings** (with exact character spans).
            3. Support batch document review from **PDF** (`PyMuPDF`) and **TXT** specs with page tracking and exportable reports.
            4. Prevent data leakage using group-stratified splits (`pattern_group`) and evaluate fairly on both held-out and handwritten test sets.
            5. Persist reviewed requirements in **SQLite** for filtering, search, and audit history.
            """
        )

    with col_arch:
        st.markdown(
            """
            ### How the System Works
            1. **NLP Preprocessing (`spaCy`):** Normalizes text while preserving modals (`shall`, `must`, `should`), negations (`not`, `never`), conditionals (`if`, `when`, `unless`), and numeric units.
            2. **ML Prediction:** Extracts word (1–2 gram) and character (`char_wb` 3–5 gram) TF-IDF features—or contextual embeddings in optional DistilBERT—to estimate the dominant requirement class and confidence type.
            3. **Rule Engine & Templates:** Uses spaCy POS/dependency context to highlight trigger phrases with exact offsets and generates placeholder rewrite templates requiring human validation.
            """
        )

    st.markdown("### Four-Class Taxonomy")
    tax_cols = st.columns(4)
    for col, cls_name in zip(tax_cols, ["Clear", "Vague", "Subjective", "Incomplete"]):
        with col:
            st.markdown(render_class_badge(cls_name), unsafe_allow_html=True)
            st.caption(CLASS_STYLES[cls_name]["desc"])

    st.divider()
    st.markdown("### Workspace Navigation")
    nav1, nav2, nav3, nav4, nav5 = st.columns(5)
    with nav1:
        st.page_link("pages/1_Requirement_Analyzer.py", label="Requirement Analyzer", use_container_width=True)
        st.caption("Single requirement check & cross-model compare.")
    with nav2:
        st.page_link("pages/2_Document_Analyzer.py", label="Document Analyzer", use_container_width=True)
        st.caption("Upload PDF/TXT, select candidates & export.")
    with nav3:
        st.page_link("pages/3_Model_Performance.py", label="Model Performance", use_container_width=True)
        st.caption("CV metrics, confusion matrices & test sets.")
    with nav4:
        st.page_link("pages/4_Analysis_History.py", label="Analysis History", use_container_width=True)
        st.caption("Search, filter & manage SQLite logs.")
    with nav5:
        st.page_link("pages/5_About.py", label="About", use_container_width=True)
        st.caption("Stack, datasets & limitations.")


configure_page("Requirement Ambiguity Detector", "🔍")

pages = [
    st.Page(render_home_page, title="Home", icon="🏠", default=True),
    st.Page("pages/1_Requirement_Analyzer.py", title="Requirement Analyzer", icon="🔎"),
    st.Page("pages/2_Document_Analyzer.py", title="Document Analyzer", icon="📄"),
    st.Page("pages/3_Model_Performance.py", title="Model Performance", icon="📊"),
    st.Page("pages/4_Analysis_History.py", title="Analysis History", icon="🗄️"),
    st.Page("pages/5_About.py", title="About", icon="ℹ️"),
]
navigation = st.navigation(pages)
navigation.run()
