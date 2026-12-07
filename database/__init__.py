"""SQLite persistence package for requirement ambiguity analysis results."""

from database.db import (
    clear_records,
    delete_record,
    get_record,
    init_db,
    insert_batch,
    insert_record,
    search_records,
)

__all__ = [
    "init_db",
    "insert_record",
    "insert_batch",
    "get_record",
    "search_records",
    "delete_record",
    "clear_records",
]
