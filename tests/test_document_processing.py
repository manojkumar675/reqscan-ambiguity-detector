"""Unit tests for PDF/TXT ingestion and heuristic requirement extraction."""

import sys
from pathlib import Path

import pymupdf
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from document_processing import (
    DocumentProcessingError,
    extract_text_from_pdf,
    extract_text_from_txt,
)
from nlp.requirement_extractor import extract_requirements, filter_selected_candidates


def test_txt_extraction_preserves_pages_and_handles_errors(tmp_path: Path) -> None:
    txt_file = tmp_path / "spec.txt"
    txt_file.write_text(
        "1. Overview\nThis document describes the system.\f"
        "REQ-01: The API shall return HTTP 200 within 200 ms.",
        encoding="utf-8",
    )
    pages = extract_text_from_txt(txt_file)
    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert pages[1]["page_number"] == 2
    assert pages[1]["source_file"] == "spec.txt"

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(DocumentProcessingError):
        extract_text_from_txt(empty_file)

    binary_file = tmp_path / "binary.txt"
    binary_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    with pytest.raises(DocumentProcessingError):
        extract_text_from_txt(binary_file)


def test_pdf_extraction_preserves_pages_and_rejects_scanned_or_corrupt(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "srs.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "System Specification Overview\nREQ-101: The portal shall load in 2 seconds.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "REQ-102: Users must authenticate using FIDO2 tokens.")
    doc.save(pdf_path)
    doc.close()

    pages = extract_text_from_pdf(pdf_path)
    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert pages[1]["page_number"] == 2
    assert "REQ-102" in pages[1]["text"]

    # Blank / image-only PDF without selectable text
    blank_pdf = tmp_path / "scanned.pdf"
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_doc.save(blank_pdf)
    blank_doc.close()
    with pytest.raises(DocumentProcessingError):
        extract_text_from_pdf(blank_pdf)

    # Corrupted bytes
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not actually a pdf file")
    with pytest.raises(DocumentProcessingError):
        extract_text_from_pdf(corrupt_pdf)


def test_requirement_extractor_filters_noise_and_supports_checkboxes() -> None:
    pages = [
        {
            "source_file": "srs.pdf",
            "page_number": 1,
            "text": (
                "1. Introduction\n"
                "Table of Contents\n"
                "Overview ...................... 3\n"
                "This project modernizes legacy hospital billing workflows.\n"
                "REQ-01: The system shall encrypt all PHI at rest using AES-256-GCM.\n"
                "- Support exporting CSV reports within 5 seconds.\n"
                "As a clinician, I want patient charts to load within 2 seconds.\n"
            ),
        },
        {
            "source_file": "srs.pdf",
            "page_number": 2,
            "text": "2. Security\nAll API tokens must expire after 15 minutes of inactivity.",
        },
    ]
    candidates = extract_requirements(pages)
    texts = [c["text"] for c in candidates]

    assert len(candidates) == 4
    assert not any("Introduction" in t or "Table of Contents" in t or "modernizes" in t for t in texts)
    assert candidates[0]["page_number"] == 1
    assert candidates[-1]["page_number"] == 2
    assert all(c["selected"] is True for c in candidates)

    # Simulate user unchecking two items in UI
    kept = filter_selected_candidates(
        candidates, selected_ids={candidates[0]["candidate_id"], candidates[3]["candidate_id"]}
    )
    assert len(kept) == 2
    assert kept[0]["text"].startswith("REQ-01")
