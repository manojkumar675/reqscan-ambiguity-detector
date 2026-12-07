"""Document processing package for TXT and PDF ingestion."""

from document_processing.pdf_processor import extract_text_from_pdf
from document_processing.text_processor import (
    DocumentProcessingError,
    extract_text_from_txt,
)

__all__ = [
    "DocumentProcessingError",
    "extract_text_from_txt",
    "extract_text_from_pdf",
]
