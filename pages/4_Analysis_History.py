"""Analysis History page: search, filter by class/date, inspect, and delete SQLite records."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from database.db import clear_records, delete_record, init_db, search_records
from utils.ui_helpers import (
    configure_page,
    format_confidence_display,
    render_class_badge,
    render_disclaimer,
)

configure_page("Analysis History", "🗄️")
init_db()

st.title("Analysis History")
st.caption("Browse, search, filter, and delete requirement evaluations stored in SQLite.")
render_disclaimer()

flt_c1, flt_c2, flt_c3, flt_c4 = st.columns([2.2, 1.3, 1.2, 1.2])
with flt_c1:
    search_query = st.text_input(
        "Search requirement text",
        placeholder="e.g., quickly, 500 concurrent users, AES-256",
    )
with flt_c2:
    class_filter = st.selectbox(
        "Filter by class",
        options=["All"] + config.CLASSES,
    )
with flt_c3:
    use_date_filter = st.checkbox("Filter by date", value=False)
with flt_c4:
    limit_rows = st.selectbox("Max rows", options=[25, 50, 100, 250], index=1)

date_from_val: str | None = None
date_to_val: str | None = None
if use_date_filter:
    dc1, dc2 = st.columns(2)
    today = dt.date.today()
    with dc1:
        d_from = st.date_input("From date (UTC)", value=today - dt.timedelta(days=30))
        date_from_val = d_from.isoformat()
    with dc2:
        d_to = st.date_input("To date (UTC)", value=today)
        date_to_val = d_to.isoformat()

records = search_records(
    query=search_query or None,
    predicted_class=None if class_filter == "All" else class_filter,
    date_from=date_from_val,
    date_to=date_to_val,
    limit=int(limit_rows),
)

st.markdown(f"**Matching Records:** `{len(records)}`")

if not records:
    st.info(
        "No matching records found in the SQLite database. Analyze requirements in "
        "**Requirement Analyzer** or **Document Analyzer** with saving enabled."
    )
else:
    summary_df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Timestamp (UTC)": r["created_at"][:19].replace("T", " "),
                "Class": r["predicted_class"],
                "Confidence": format_confidence_display(
                    r["confidence"],
                    r["confidence_type"],
                    "not a probability" not in r["confidence_type"]
                    and r["confidence_type"] != "decision_score_estimate",
                ),
                "Model": r["model_used"],
                "Source": r["source_file"] or "N/A",
                "Page": r["page_number"] if r["page_number"] is not None else "-",
                "Requirement": r["requirement_text"],
            }
            for r in records
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Inspect or Delete Individual Records")
    for rec in records:
        header = (
            f"#{rec['id']} | {rec['predicted_class']} | "
            f"{rec['model_used']} | {rec['requirement_text'][:90]}"
        )
        with st.expander(header):
            st.markdown(render_class_badge(rec["predicted_class"]), unsafe_allow_html=True)
            st.markdown(
                f"**Requirement:** {rec['requirement_text']}  \n"
                f"**Confidence:** `{rec['confidence']:.4f}` (`{rec['confidence_type']}`)  \n"
                f"**Source:** `{rec['source_file'] or 'N/A'}` | **Page:** `{rec['page_number'] or '-'}` | "
                f"**Created (UTC):** `{rec['created_at']}`"
            )
            if rec["rule_findings"]:
                st.markdown("**Rule-based findings:**")
                for rf in rec["rule_findings"]:
                    st.markdown(
                        f"- `{rf['matched_text']}` ({rf['category']}, severity={rf.get('severity', 'high')}): {rf['reason']}"
                    )
            if rec["suggestions"]:
                st.markdown("**Suggested Improvements (example, needs human validation):**")
                for sug in rec["suggestions"]:
                    st.code(sug["template"], language="text")

            if st.button(f"Delete Record #{rec['id']}", key=f"del_{rec['id']}"):
                delete_record(rec["id"])
                st.rerun()

    st.divider()
    with st.expander("Danger Zone: Clear All History"):
        confirm_clear = st.checkbox("Confirm permanent deletion of all SQLite history records")
        if st.button("Clear All Records", disabled=not confirm_clear):
            removed = clear_records()
            st.success(f"Deleted {removed} record(s).")
            st.rerun()
