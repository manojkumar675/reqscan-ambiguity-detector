"""PDF text extraction using PyMuPDF, preserving 1-indexed page numbers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from document_processing.text_processor import DocumentProcessingError


def extract_text_from_pdf(
    source: str | Path | bytes,
    source_name: str | None = None,
) -> list[dict[str, Any]]:
    """Extract selectable text per page from a PDF file path or byte payload.

    Raises ``DocumentProcessingError`` on missing files, encrypted/corrupted PDFs,
    empty PDFs, or scanned/image-only PDFs with no selectable text.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = source_name or path.name
        if not path.exists():
            raise DocumentProcessingError(f"PDF file not found: {path}")
        if not path.is_file():
            raise DocumentProcessingError(f"Path is not a PDF file: {path}")
        open_kwargs: dict[str, Any] = {"filename": str(path)}
    elif isinstance(source, bytes):
        filename = source_name or "uploaded.pdf"
        if not source:
            raise DocumentProcessingError(f"PDF file '{filename}' is empty (0 bytes).")
        open_kwargs = {"stream": source, "filetype": "pdf"}
    else:
        raise TypeError(f"Expected str, Path, or bytes; got {type(source).__name__}")

    try:
        doc = pymupdf.open(**open_kwargs)
    except Exception as exc:
        raise DocumentProcessingError(
            f"Unable to open PDF '{filename}': the file may be corrupted or not a valid PDF ({exc})."
        ) from exc

    try:
        if doc.is_encrypted:
            raise DocumentProcessingError(
                f"PDF '{filename}' is password-protected/encrypted and cannot be read without unlocking."
            )

        page_count = len(doc)
        if page_count == 0:
            raise DocumentProcessingError(f"PDF '{filename}' contains 0 pages.")

        pages: list[dict[str, Any]] = []
        total_chars = 0
        has_images = False

        for page_idx in range(page_count):
            page = doc.load_page(page_idx)
            page_text = (page.get_text("text") or "").strip()
            if page.get_images(full=False):
                has_images = True
            if page_text:
                total_chars += len(page_text)
                pages.append(
                    {
                        "source_file": filename,
                        "page_number": page_idx + 1,
                        "text": page_text,
                    }
                )

        if not pages or total_chars < 10:
            if has_images:
                raise DocumentProcessingError(
                    f"No selectable text could be extracted from '{filename}' "
                    "(appears to be a scanned or image-only PDF). Please run OCR first "
                    "or upload a text-based PDF/TXT file."
                )
            raise DocumentProcessingError(
                f"PDF '{filename}' contains no extractable text across its {page_count} page(s)."
            )

        return pages
    finally:
        doc.close()
