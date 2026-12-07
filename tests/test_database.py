"""Unit tests for database/db.py SQLite storage."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import (
    clear_records,
    delete_record,
    get_record,
    init_db,
    insert_batch,
    insert_record,
    search_records,
)


def test_db_insert_search_filter_and_delete(tmp_path: Path) -> None:
    db_file = tmp_path / "test_requirements.db"
    init_db(db_file)
    assert db_file.exists()

    rec_id_1 = insert_record(
        requirement_text="The system should respond quickly.",
        predicted_class="Vague",
        confidence=0.88,
        confidence_type="calibrated_probability",
        model_used="Linear SVM",
        rule_findings=[{"category": "Vague", "matched_text": "quickly", "start_char": 26, "end_char": 33}],
        suggestions=[{"issue_category": "Vague", "template": "Respond within [X ms]."}],
        source_file="srs_v1.pdf",
        page_number=3,
        db_path=db_file,
    )
    rec_id_2 = insert_record(
        requirement_text="The interface must be attractive and user-friendly.",
        predicted_class="Subjective",
        confidence=0.92,
        confidence_type="probability",
        model_used="Logistic Regression",
        rule_findings=[],
        suggestions=[],
        source_file="notes.txt",
        page_number=1,
        db_path=db_file,
    )

    fetched = get_record(rec_id_1, db_path=db_file)
    assert fetched is not None
    assert fetched["predicted_class"] == "Vague"
    assert fetched["page_number"] == 3
    assert fetched["rule_findings"][0]["matched_text"] == "quickly"

    # Search by substring and filter by class / source_file / date range
    assert len(search_records(query="quickly", db_path=db_file)) == 1
    assert len(search_records(predicted_class="Subjective", db_path=db_file)) == 1
    assert len(search_records(source_file="srs_v1.pdf", db_path=db_file)) == 1
    assert len(search_records(date_from="2020-01-01", date_to="2099-12-31", db_path=db_file)) == 2
    assert len(search_records(date_from="2099-01-01", db_path=db_file)) == 0

    # Parameterized query safety with SQL injection payload
    assert search_records(query="'; DROP TABLE analysis_records; --", db_path=db_file) == []
    assert len(search_records(db_path=db_file)) == 2

    # Delete single record
    assert delete_record(rec_id_1, db_path=db_file) is True
    assert delete_record(rec_id_1, db_path=db_file) is False
    assert get_record(rec_id_1, db_path=db_file) is None
    assert len(search_records(db_path=db_file)) == 1

    # Batch insert & clear
    insert_batch(
        [
            {
                "text": "The API shall return HTTP 200 within 200 ms.",
                "predicted_label": "Clear",
                "confidence": 0.95,
                "confidence_type": "probability",
                "model_used": "Logistic Regression",
                "rule_findings": [],
                "suggestions": [],
                "source_file": "api.txt",
                "page_number": 1,
            }
        ],
        db_path=db_file,
    )
    assert len(search_records(db_path=db_file)) == 2
    assert clear_records(db_path=db_file) == 2
    assert search_records(db_path=db_file) == []
