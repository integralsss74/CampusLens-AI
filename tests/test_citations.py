"""Unit tests for page citation parsing."""

from src.rag_pipeline import extract_cited_pages


def test_extract_cited_pages_deduplicates_and_orders():
    text = "Credits are 163 [Page 4]. See also (Page 12) and Page 4 for details."
    assert extract_cited_pages(text) == [4, 12]


def test_extract_cited_pages_empty_when_none():
    assert extract_cited_pages("Information not found in the document.") == []
