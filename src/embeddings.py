"""Local embedding generation using Sentence Transformers.

No API keys or cloud services are used. The model is downloaded once to the
local Hugging Face cache and runs completely offline on CPU thereafter.
"""

from __future__ import annotations

from typing import List

import numpy as np

from config import EMBEDDING_MODEL_NAME

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


class LocalEmbedder:
    """Thin wrapper around SentenceTransformer for L2-normalized CPU embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            if SentenceTransformer is None:
                raise ImportError(
                    "sentence-transformers is not installed. "
                    "Install it with: pip install sentence-transformers"
                )
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode a list of strings into float32 L2-normalized vectors.

        Because vectors are normalized to unit length, inner product equals
        cosine similarity.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D float32 unit vector."""
        return self.embed_texts([query])[0]
