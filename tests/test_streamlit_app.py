"""Automated Streamlit UI tests using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from database.db import insert_record
from utils.ui_helpers import (
    build_document_csv_bytes,
    build_document_html_bytes,
    get_available_models_info,
)


def test_home_and_static_pages_render_without_exceptions() -> None:
    for rel_path in (
        "app.py",
        "pages/2_Document_Analyzer.py",
        "pages/3_Model_Performance.py",
        "pages/5_About.py",
    ):
        at = AppTest.from_file(str(ROOT_DIR / rel_path), default_timeout=30)
        at.run()
        assert not at.exception, f"Exception on {rel_path}: {at.exception}"


def test_requirement_analyzer_analyze_compare_and_hide_missing_distilbert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Isolate SQLite writes to tmp_path
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "ui_analyzer.db")

    # Verify helper hides DistilBERT cleanly when directory is missing
    monkeypatch.setattr(config, "DISTILBERT_DIR", tmp_path / "missing_distilbert")
    models_when_missing, ready, notice = get_available_models_info()
    assert "DistilBERT" not in models_when_missing
    assert ready is False
    assert notice is not None and "models/distilbert/" in notice

    # Restore real DistilBERT path and test full UI page interaction
    monkeypatch.setattr(config, "DISTILBERT_DIR", config.MODELS_DIR / "distilbert")
    at = AppTest.from_file(
        str(ROOT_DIR / "pages/1_Requirement_Analyzer.py"), default_timeout=45
    )
    at.run()
    assert not at.exception

    # Set requirement with model disagreement ("The system should be secure.") + Compare toggle
    at.text_area[0].set_value("The system should be secure.").run()
    at.toggle[0].set_value(True).run()
    at.button[4].click().run()  # Analyze primary button (after 4 Load sample buttons)

    assert not at.exception
    # Check warning banner for model disagreement + decision support info banner
    info_msgs = [i.value for i in at.info]
    assert any("decision support and need human review" in m.lower() for m in info_msgs)
    warn_msgs = [w.value for w in at.warning]
    assert any("disagree" in m.lower() for m in warn_msgs)
    assert len(at.dataframe) >= 2  # model comparison table + rule findings table


def test_model_performance_page_content() -> None:
    at = AppTest.from_file(
        str(ROOT_DIR / "pages/3_Model_Performance.py"), default_timeout=30
    )
    at.run()
    assert not at.exception
    info_text = " ".join(i.value for i in at.info).lower()
    cap_text = " ".join(c.value for c in at.caption).lower()
    assert "within 1 standard deviation" in info_text
    assert "n=22" in cap_text
    assert len(at.dataframe) >= 2


def test_analysis_history_page_search_and_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_db = tmp_path / "ui_history.db"
    monkeypatch.setattr(config, "DATABASE_PATH", test_db)

    rec_id = insert_record(
        requirement_text="The gateway shall fail over quickly.",
        predicted_class="Vague",
        confidence=0.88,
        confidence_type="calibrated_probability",
        model_used="Linear SVM",
        rule_findings=[
            {
                "category": "Vague",
                "matched_text": "quickly",
                "start_char": 28,
                "end_char": 35,
                "severity": "high",
                "reason": "Unquantified speed term",
            }
        ],
        suggestions=[{"template": "Fail over within [X seconds]."}],
        source_file="spec.pdf",
        page_number=2,
        db_path=test_db,
    )

    at = AppTest.from_file(
        str(ROOT_DIR / "pages/4_Analysis_History.py"), default_timeout=30
    )
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1

    # Delete the record via UI button
    at.button(key=f"del_{rec_id}").click().run()
    assert not at.exception
    assert len(at.dataframe) == 0


def test_document_report_builders() -> None:
    sample_results = [
        {
            "candidate_id": "CAND-0001",
            "source_file": "srs.pdf",
            "page_number": 2,
            "text": "The system shall respond quickly.",
            "predicted_label": "Vague",
            "confidence": 0.89,
            "confidence_type": "calibrated_probability",
            "confidence_is_probability": True,
            "model_used": "Linear SVM",
            "rule_findings": [
                {
                    "matched_text": "quickly",
                    "category": "Vague",
                    "severity": "high",
                }
            ],
            "suggestions": [
                {
                    "label": "Example Rewrite Template (Needs Human Validation)",
                    "template": "Respond within [X ms].",
                }
            ],
        }
    ]
    csv_bytes = build_document_csv_bytes(sample_results)
    html_bytes = build_document_html_bytes(sample_results, "srs.pdf")
    assert b"page_number" in csv_bytes and b"calibrated probability" in csv_bytes
    assert b"Software Requirement Ambiguity Report" in html_bytes
    assert b"decision support and need human review" in html_bytes


def test_end_to_end_document_analyzer_flow_and_sqlite(tmp_path: Path) -> None:
    import pymupdf
    from database.db import insert_batch, search_records
    from document_processing import extract_text_from_pdf
    from models.predict import predict_requirement
    from nlp.requirement_extractor import extract_requirements, filter_selected_candidates

    pdf_path = tmp_path / "demo_srs.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "1. Overview\nREQ-1: The system shall respond quickly.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "REQ-2: The API must return HTTP 200 within 200 ms.")
    doc.save(pdf_path)
    doc.close()

    pages = extract_text_from_pdf(pdf_path.read_bytes(), source_name="demo_srs.pdf")
    candidates = extract_requirements(pages, source_file="demo_srs.pdf")
    assert len(candidates) == 2

    selected = filter_selected_candidates(candidates, selected_ids={candidates[0]["candidate_id"]})
    assert len(selected) == 1

    pred = predict_requirement(selected[0]["text"], model_name="Linear SVM")
    pred["candidate_id"] = selected[0]["candidate_id"]
    pred["source_file"] = selected[0]["source_file"]
    pred["page_number"] = selected[0]["page_number"]

    db_file = tmp_path / "doc_flow.db"
    insert_batch([pred], db_path=db_file)
    stored = search_records(source_file="demo_srs.pdf", db_path=db_file)
    assert len(stored) == 1
    assert stored[0]["page_number"] == 1
    assert len(build_document_csv_bytes([pred])) > 0
    assert len(build_document_html_bytes([pred], "demo_srs.pdf")) > 0
