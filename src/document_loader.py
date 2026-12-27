"""PDF text extraction preserving original 1-indexed page numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - handled gracefully when missing
    fitz = None


@dataclass
class DocumentPage:
    """Represents one extracted page from an academic PDF."""

    document_name: str
    page_number: int  # 1-indexed original PDF page number
    text: str


def clean_text(raw_text: str) -> str:
    """Normalize excessive whitespace without removing meaningful line breaks.

    - Converts non-breaking spaces and tabs to single spaces.
    - Collapses repeated spaces on the same line.
    - Collapses 3+ consecutive newlines down to 2 newlines.
    """
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\t", " ")
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def load_pdf_pages(pdf_path: str | Path) -> List[DocumentPage]:
    """Extract cleaned text from every page of a PDF file using PyMuPDF.

    Args:
        pdf_path: Path to the local PDF file.

    Returns:
        A list of DocumentPage objects ordered by 1-indexed page number.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ImportError: If PyMuPDF (fitz) is not installed.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if fitz is None:
        raise ImportError(
            "PyMuPDF is required for PDF extraction. Install it with: pip install PyMuPDF"
        )

    pages: List[DocumentPage] = []
    with fitz.open(path) as doc:
        for index, page in enumerate(doc):
            raw = page.get_text("text") or ""
            cleaned = clean_text(raw)
            pages.append(
                DocumentPage(
                    document_name=path.name,
                    page_number=index + 1,  # Preserve real 1-indexed PDF page number
                    text=cleaned,
                )
            )
    return pages
