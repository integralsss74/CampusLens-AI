"""Page-aware overlapping text chunker for RAG indexing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from src.document_loader import DocumentPage


@dataclass
class TextChunk:
    """A single chunk of text linked back to its exact PDF page."""

    chunk_id: str
    document_name: str
    page_number: int
    text: str
    start_char: int
    end_char: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def chunk_pages(
    pages: List[DocumentPage],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[TextChunk]:
    """Split document pages into overlapping character-based chunks.

    Each chunk stays inside a single PDF page so citations always point to
    one exact, verifiable page number.

    Args:
        pages: List of DocumentPage objects from load_pdf_pages().
        chunk_size: Target maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between adjacent chunks.

    Returns:
        Ordered list of TextChunk objects with stable IDs and metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")

    chunks: List[TextChunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        start = 0
        page_chunk_idx = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)

            # Prefer breaking on a whitespace boundary when not at the end of the page.
            if end < text_len:
                ws_pos = text.rfind(" ", start + int(chunk_size * 0.6), end)
                if ws_pos != -1:
                    end = ws_pos

            snippet = text[start:end].strip()
            if snippet:
                chunk_id = f"p{page.page_number}_c{page_chunk_idx}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        document_name=page.document_name,
                        page_number=page.page_number,
                        text=snippet,
                        start_char=start,
                        end_char=end,
                    )
                )
                page_chunk_idx += 1

            if end >= text_len:
                break
            start = max(start + step, end - chunk_overlap)

    return chunks
