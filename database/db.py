"""SQLite storage backend for analyzed software requirements.

Stores requirement text, predicted class, confidence, confidence type, model
used, serialized rule findings, serialized suggestions, source file, page
number, and UTC ISO-8601 timestamp using strictly parameterized queries.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS analysis_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    requirement_text TEXT NOT NULL,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    confidence_type TEXT NOT NULL,
    model_used TEXT NOT NULL,
    rule_findings_json TEXT NOT NULL,
    suggestions_json TEXT NOT NULL,
    source_file TEXT,
    page_number INTEGER,
    created_at TEXT NOT NULL
);
"""

_CREATE_INDEXES_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_predicted_class ON analysis_records(predicted_class);",
    "CREATE INDEX IF NOT EXISTS idx_source_file ON analysis_records(source_file);",
)


def _get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else config.DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> Path:
    """Create the SQLite database file and schema on first run if absent."""
    target = Path(db_path) if db_path is not None else config.DATABASE_PATH
    with _get_connection(target) as conn:
        conn.execute(_CREATE_TABLE_SQL)
        for idx_sql in _CREATE_INDEXES_SQL:
            conn.execute(idx_sql)
        conn.commit()
    return target


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "requirement_text": row["requirement_text"],
        "predicted_class": row["predicted_class"],
        "confidence": float(row["confidence"]),
        "confidence_type": row["confidence_type"],
        "model_used": row["model_used"],
        "rule_findings": json.loads(row["rule_findings_json"]),
        "suggestions": json.loads(row["suggestions_json"]),
        "source_file": row["source_file"],
        "page_number": row["page_number"],
        "created_at": row["created_at"],
    }


def insert_record(
    requirement_text: str,
    predicted_class: str,
    confidence: float,
    rule_findings: list[dict[str, Any]],
    suggestions: list[dict[str, Any]],
    model_used: str,
    confidence_type: str = "probability",
    source_file: str | None = None,
    page_number: int | None = None,
    created_at: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a single analyzed requirement record and return its row ID."""
    init_db(db_path)
    ts = created_at or datetime.now(timezone.utc).isoformat()

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analysis_records (
                requirement_text,
                predicted_class,
                confidence,
                confidence_type,
                model_used,
                rule_findings_json,
                suggestions_json,
                source_file,
                page_number,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                requirement_text,
                predicted_class,
                float(confidence),
                confidence_type,
                model_used,
                json.dumps(rule_findings, ensure_ascii=False),
                json.dumps(suggestions, ensure_ascii=False),
                source_file,
                int(page_number) if page_number is not None else None,
                ts,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def insert_batch(
    records: Sequence[dict[str, Any]],
    db_path: str | Path | None = None,
) -> list[int]:
    """Insert multiple prediction records in a single transaction."""
    init_db(db_path)
    now_ts = datetime.now(timezone.utc).isoformat()
    inserted_ids: list[int] = []

    with _get_connection(db_path) as conn:
        for rec in records:
            cursor = conn.execute(
                """
                INSERT INTO analysis_records (
                    requirement_text,
                    predicted_class,
                    confidence,
                    confidence_type,
                    model_used,
                    rule_findings_json,
                    suggestions_json,
                    source_file,
                    page_number,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.get("text") or rec["requirement_text"],
                    rec.get("predicted_label") or rec["predicted_class"],
                    float(rec["confidence"]),
                    rec.get("confidence_type", "probability"),
                    rec["model_used"],
                    json.dumps(rec.get("rule_findings", []), ensure_ascii=False),
                    json.dumps(rec.get("suggestions", []), ensure_ascii=False),
                    rec.get("source_file"),
                    int(rec["page_number"]) if rec.get("page_number") is not None else None,
                    rec.get("created_at", now_ts),
                ),
            )
            inserted_ids.append(int(cursor.lastrowid))
        conn.commit()
    return inserted_ids


def get_record(
    record_id: int,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Fetch a single analysis record by ID, or None if not found."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analysis_records WHERE id = ?",
            (int(record_id),),
        ).fetchone()
    return _row_to_dict(row) if row is not None else None


def search_records(
    query: str | None = None,
    predicted_class: str | None = None,
    source_file: str | None = None,
    model_used: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 100,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Search and filter analysis records using parameterized SQL queries."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if query and query.strip():
        clauses.append("requirement_text LIKE ? ESCAPE '\\'")
        escaped = query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        params.append(f"%{escaped}%")
    if predicted_class:
        clauses.append("predicted_class = ?")
        params.append(predicted_class)
    if source_file:
        clauses.append("source_file = ?")
        params.append(source_file)
    if model_used:
        clauses.append("model_used = ?")
        params.append(model_used)
    if date_from:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(str(date_from)[:10])
    if date_to:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(str(date_to)[:10])

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = (
        f"SELECT * FROM analysis_records {where_sql} "
        "ORDER BY id DESC LIMIT ? OFFSET ?"
    )
    params.extend([int(limit), int(offset)])

    with _get_connection(db_path) as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    return [_row_to_dict(r) for r in rows]


def delete_record(
    record_id: int,
    db_path: str | Path | None = None,
) -> bool:
    """Delete a record by ID. Returns True if a row was deleted."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM analysis_records WHERE id = ?",
            (int(record_id),),
        )
        conn.commit()
        return cursor.rowcount > 0


def clear_records(db_path: str | Path | None = None) -> int:
    """Remove all rows from analysis_records and return deleted count."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM analysis_records")
        conn.commit()
        return int(cursor.rowcount)
