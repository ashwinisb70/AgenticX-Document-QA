"""PDF validation and page-by-page text extraction."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Base exception for PDF processing failures."""


class InvalidPDFError(PDFProcessingError):
    """Raised when a file is not a valid PDF input."""


class CorruptedPDFError(PDFProcessingError):
    """Raised when PyPDF cannot read a PDF."""


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF contains no extractable text."""


def _normalise_document_metadata(metadata: Any) -> dict[str, str]:
    if metadata is None:
        return {}

    normalised: dict[str, str] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        normalised[str(key).removeprefix("/").lower()] = str(value)
    return normalised


def extract_pdf_text(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract text page by page while preserving source and PDF metadata.

    Returns one dictionary per non-empty page. Page numbers are 1-based.
    """

    path = Path(pdf_path)

    if not path.exists() or not path.is_file():
        raise InvalidPDFError(f"PDF file does not exist: {path}")
    if path.suffix.lower() != ".pdf":
        raise InvalidPDFError("Only PDF files with a .pdf extension are supported.")

    try:
        with path.open("rb") as pdf_file:
            if pdf_file.read(5) != b"%PDF-":
                raise InvalidPDFError("File does not have a valid PDF header.")
            pdf_file.seek(0)

            try:
                reader = PdfReader(pdf_file)
                document_metadata = _normalise_document_metadata(reader.metadata)
                pages = []
                for page_index, page in enumerate(reader.pages, start=1):
                    try:
                        text = page.extract_text() or ""
                    except Exception as exc:
                        raise CorruptedPDFError(
                            f"Could not extract text from page {page_index}."
                        ) from exc

                    cleaned_text = "\n".join(
                        line.strip() for line in text.splitlines() if line.strip()
                    )
                    if cleaned_text:
                        pages.append(
                            {
                                "text": cleaned_text,
                                "page_number": page_index,
                                "source": path.name,
                                "source_path": str(path),
                                "document_metadata": document_metadata,
                            }
                        )

                if not reader.pages:
                    raise EmptyPDFError("PDF contains no pages.")
                if not pages:
                    raise EmptyPDFError(
                        "PDF contains no extractable text. It may be empty or scanned."
                    )
                return pages
            except (PdfReadError, EOFError, OSError) as exc:
                raise CorruptedPDFError("PDF is corrupted or could not be read.") from exc
    except InvalidPDFError:
        raise
    except OSError as exc:
        raise InvalidPDFError(f"Could not open PDF file: {path}") from exc
