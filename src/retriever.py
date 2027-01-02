"""Local vector index and cosine-similarity retriever (FAISS CPU + NumPy fallback)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.chunking import TextChunk
from src.embeddings import LocalEmbedder

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


@dataclass
class RetrievalResult:
    """One retrieved passage along with its cosine similarity score."""

    chunk: TextChunk
    score: float


class LocalVectorIndex:
    """Persists chunk metadata and dense vectors locally for fast reuse."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.metadata_path = self.index_dir / "chunks_metadata.json"
        self.vectors_path = self.index_dir / "embeddings.npy"
        self.faiss_path = self.index_dir / "index.faiss"

        self.chunks: List[TextChunk] = []
        self.vectors: Optional[np.ndarray] = None
        self.faiss_index = None

    def exists(self) -> bool:
        """Return True if a persisted index is already present on disk."""
        return self.metadata_path.exists() and self.vectors_path.exists()

    def build(self, chunks: List[TextChunk], embedder: LocalEmbedder) -> None:
        """Embed all chunks and save the index locally."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        texts = [c.text for c in chunks]
        vectors = embedder.embed_texts(texts)

        self.chunks = chunks
        self.vectors = vectors

        # Persist metadata and raw normalized vectors
        with self.metadata_path.open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in chunks], f, indent=2, ensure_ascii=False)
        np.save(self.vectors_path, vectors)

        # Build and persist FAISS inner-product index when available
        if faiss is not None and len(vectors) > 0:
            dim = vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)
            faiss.write_index(index, str(self.faiss_path))
            self.faiss_index = index

    def load(self) -> None:
        """Load an existing persisted index from disk."""
        if not self.exists():
            raise FileNotFoundError(
                f"No persisted index found in {self.index_dir}. Run scripts/build_index.py first."
            )
        with self.metadata_path.open("r", encoding="utf-8") as f:
            raw_chunks = json.load(f)
        self.chunks = [TextChunk(**item) for item in raw_chunks]
        self.vectors = np.load(self.vectors_path).astype(np.float32)

        if faiss is not None and self.faiss_path.exists():
            self.faiss_index = faiss.read_index(str(self.faiss_path))
        elif faiss is not None and len(self.vectors) > 0:
            dim = self.vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(self.vectors)
            self.faiss_index = index

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 3,
    ) -> List[RetrievalResult]:
        """Return the top-k most similar chunks by cosine similarity."""
        if not self.chunks or self.vectors is None or len(self.vectors) == 0:
            return []

        k = min(max(top_k, 1), len(self.chunks))
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)

        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q, k)
            pairs = zip(indices[0].tolist(), scores[0].tolist())
        else:
            # Exact cosine similarity fallback using NumPy dot product
            sims = (self.vectors @ q.T).ravel()
            top_indices = np.argsort(sims)[::-1][:k]
            pairs = ((int(idx), float(sims[idx])) for idx in top_indices)

        results: List[RetrievalResult] = []
        for idx, score in pairs:
            if 0 <= idx < len(self.chunks):
                results.append(RetrievalResult(chunk=self.chunks[idx], score=float(score)))
        return results


def _keyword_boost(query: str, text: str) -> float:
    """Lightweight BM25-style lexical overlap boost (pure Python, zero deps)."""
    import re
    stop = {"the", "and", "for", "with", "that", "this", "from", "are", "was", "what", "how", "why", "does", "which"}
    q_terms = {w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(w) > 2 and w not in stop}
    if not q_terms:
        return 0.0
    t_lower = text.lower()
    hits = sum(1 for w in q_terms if w in t_lower)
    return hits / len(q_terms)


def retrieve_passages(
    query: str,
    index: LocalVectorIndex,
    embedder: LocalEmbedder,
    top_k: int = 3,
) -> List[RetrievalResult]:
    """Hybrid dense + keyword retrieval returning top-k relevant document chunks."""
    query_vec = embedder.embed_query(query)
    # Fetch a wider candidate pool, then re-rank with a light keyword boost
    candidates = index.search(query_vec, top_k=max(top_k * 3, 12))
    reranked: List[RetrievalResult] = []
    for item in candidates:
        kw = _keyword_boost(query, item.chunk.text)
        blended = (0.75 * item.score) + (0.25 * kw)
        reranked.append(RetrievalResult(chunk=item.chunk, score=float(blended)))
    reranked.sort(key=lambda r: r.score, reverse=True)
    return reranked[:top_k]
