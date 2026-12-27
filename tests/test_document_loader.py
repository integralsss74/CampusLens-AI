"""Unit tests for text cleaning and page-aware chunking."""

from src.chunking import chunk_pages
from src.document_loader import DocumentPage, clean_text


def test_clean_text_collapses_whitespace():
    raw = "Hello   world\t\tfrom\r\n\r\n\r\nCampusLens\u00a0AI"
    cleaned = clean_text(raw)
    assert cleaned == "Hello world from\n\nCampusLens AI"


def test_chunk_pages_preserves_page_numbers():
    pages = [
        DocumentPage(document_name="sample.pdf", page_number=1, text="word " * 150),
        DocumentPage(document_name="sample.pdf", page_number=2, text="alpha beta gamma " * 80),
    ]
    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 2
    assert all(c.page_number in {1, 2} for c in chunks)
    assert all(c.chunk_id.startswith(f"p{c.page_number}_c") for c in chunks)
