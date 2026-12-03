"""PDF validation and page-by-page text extraction with PyMuPDF."""
from __future__ import annotations

import hashlib
import re

from mediquery.models import PageText


class IngestionError(ValueError):
    """Raised when a file cannot be turned into searchable text."""


def file_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_text(text: str) -> str:
    """Normalise extraction artefacts while keeping paragraph breaks."""
    text = text.replace("\x00", "").replace("\u00ad", "").replace("\u00a0", " ")
    text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", text)  # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(
    data: bytes, filename: str, max_file_mb: int = 20, max_pages: int = 500
) -> list[PageText]:
    """Return the non-empty pages of a PDF, preserving physical page numbers."""
    if not data:
        raise IngestionError(f"{filename}: the file is empty.")
    if len(data) > max_file_mb * 1024 * 1024:
        raise IngestionError(f"{filename}: larger than the {max_file_mb} MB limit.")
    if b"%PDF-" not in data[:1024]:
        raise IngestionError(f"{filename}: this is not a PDF file.")

    import pymupdf  # imported lazily so that pure-logic modules stay lightweight

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise IngestionError(f"{filename}: could not open the PDF ({exc}).") from exc

    try:
        if document.needs_pass:
            raise IngestionError(f"{filename}: password-protected PDFs are not supported.")
        total = document.page_count
        if total > max_pages:
            raise IngestionError(f"{filename}: has {total} pages; the limit is {max_pages}.")
        pages = []
        for index in range(total):
            text = clean_text(document[index].get_text("text", sort=True))
            if text:
                pages.append(PageText(filename, index + 1, total, text))
    finally:
        document.close()

    if not pages:
        raise IngestionError(
            f"{filename}: no extractable text. It may be a scanned image; run OCR first."
        )
    return pages
