import faiss
import numpy as np


class VectorStore:

    def __init__(self, dimension=384):
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("Dimension must be a positive integer.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)

    @property
    def count(self) -> int:
        return int(self.index.ntotal)

    def _prepare_vector(self, embedding) -> np.ndarray:
        vector = np.asarray(embedding, dtype="float32")

        if vector.ndim != 1 or vector.shape[0] != self.dimension:
            raise ValueError(
                f"Expected a 1D embedding of dimension {self.dimension}, got shape {vector.shape}."
            )

        if not np.isfinite(vector).all():
            raise ValueError("Embedding contains NaN or infinite values.")

        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("Embedding must not be a zero vector.")

        normalized = vector.reshape(1, -1).copy()
        faiss.normalize_L2(normalized)
        return normalized

    def add_vector(self, embedding):
        vector = self._prepare_vector(embedding)
        self.index.add(vector)

    def search(self, embedding, top_k=3):
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        if self.index.ntotal == 0:
            return (
                np.array([], dtype="float32"),
                np.array([], dtype="int64"),
            )

        vector = self._prepare_vector(embedding)

        scores, indices = self.index.search(
            vector,
            min(top_k, self.index.ntotal),
        )

        return scores[0], indices[0]

    def reset(self):
        self.index.reset()
