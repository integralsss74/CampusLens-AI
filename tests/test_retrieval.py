"""Unit tests for local vector retrieval using a lightweight fake embedder."""

import numpy as np

from src.chunking import TextChunk
from src.retriever import LocalVectorIndex


class _DummyEmbedder:
    def embed_texts(self, texts):
        vecs = []
        for t in texts:
            if "machine learning" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            elif "database" in t.lower():
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def test_local_vector_index_roundtrip(tmp_path):
    chunks = [
        TextChunk("p1_c0", "doc.pdf", 1, "Introduction to machine learning models.", 0, 40),
        TextChunk("p2_c0", "doc.pdf", 2, "Relational database normalization rules.", 0, 40),
    ]
    idx = LocalVectorIndex(tmp_path / "idx")
    idx.build(chunks, _DummyEmbedder())

    loaded = LocalVectorIndex(tmp_path / "idx")
    loaded.load()

    results = loaded.search(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), top_k=1)
    assert len(results) == 1
    assert results[0].chunk.page_number == 1
    assert results[0].score > 0.99
