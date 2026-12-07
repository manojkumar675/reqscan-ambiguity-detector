"""Plain-text (.txt) ingestion with encoding fallbacks and error handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DocumentProcessingError(Exception):
    """Raised when a document cannot be read, decoded, or yields no usable text."""


_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "utf-16", "cp1252")


def _looks_binary(raw: bytes) -> bool:
    """Detect raw binary payloads (excluding valid UTF-16 BOM text files)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return False
    if b"\x00" in raw:
        return True
    sample = raw[:4096]
    if not sample:
        return False
    control_bytes = sum(1 for b in sample if b < 9 or (13 < b < 32))
    return (control_bytes / len(sample)) > 0.10


def _decode_bytes(raw: bytes, filename: str) -> str:
    if not raw:
        raise DocumentProcessingError(f"Text file '{filename}' is empty (0 bytes).")
    if _looks_binary(raw):
        raise DocumentProcessingError(
            f"File '{filename}' appears to be binary or uses an unsupported encoding; "
            "expected a plain-text UTF-8 or CP1252 document."
        )

    for enc in _ENCODINGS:
        try:
            return raw.decode(enc, errors="strict")
        except UnicodeDecodeError:
            continue

    raise DocumentProcessingError(
        f"Could not decode '{filename}' using UTF-8, UTF-16, or CP1252. "
        "Please re-save the file as UTF-8 plain text."
    )


def extract_text_from_txt(
    source: str | Path | bytes,
    source_name: str | None = None,
) -> list[dict[str, Any]]:
    """Extract page-preserving text blocks from a .txt path or byte stream.

    Splits on form-feed (``\\f``) characters if present; otherwise treats the
    entire document as page 1.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = source_name or path.name
        if not path.exists():
            raise DocumentProcessingError(f"Text file not found: {path}")
        if not path.is_file():
            raise DocumentProcessingError(f"Path is not a file: {path}")
        raw = path.read_bytes()
    elif isinstance(source, bytes):
        filename = source_name or "uploaded.txt"
        raw = source
    else:
        raise TypeError(f"Expected str, Path, or bytes; got {type(source).__name__}")

    decoded = _decode_bytes(raw, filename)
    raw_pages = decoded.split("\f") if "\f" in decoded else [decoded]

    pages: list[dict[str, Any]] = []
    for idx, page_text in enumerate(raw_pages, start=1):
        cleaned = page_text.strip()
        if cleaned:
            pages.append(
                {
                    "source_file": filename,
                    "page_number": idx,
                    "text": cleaned,
                }
            )

    if not pages:
        raise DocumentProcessingError(
            f"Text file '{filename}' contains only whitespace and no extractable text."
        )

    return pages
