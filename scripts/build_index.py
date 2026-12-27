"""Build and persist the local vector index for CampusLens AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PDF_PATH,
    INDEX_DIR,
)
from src.chunking import chunk_pages
from src.document_loader import load_pdf_pages
from src.embeddings import LocalEmbedder
from src.retriever import LocalVectorIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local vector index from PDF.")
    parser.add_argument("--pdf", type=str, default=str(DEFAULT_PDF_PATH), help="Path to PDF file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in characters")
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Chunk overlap in characters")
    parser.add_argument("--index-dir", type=str, default=str(INDEX_DIR), help="Directory to save index")
    args = parser.parse_args()

    print(f"[1/3] Loading PDF: {args.pdf}")
    pages = load_pdf_pages(args.pdf)
    print(f"      Extracted {len(pages)} pages.")

    print(f"[2/3] Chunking pages (size={args.chunk_size}, overlap={args.overlap})...")
    chunks = chunk_pages(pages, chunk_size=args.chunk_size, chunk_overlap=args.overlap)
    print(f"      Created {len(chunks)} page-aware chunks.")

    print(f"[3/3] Embedding & persisting index to: {args.index_dir}")
    embedder = LocalEmbedder()
    index = LocalVectorIndex(args.index_dir)
    index.build(chunks, embedder)
    print("[OK] Vector index built and saved locally.")


if __name__ == "__main__":
    main()
