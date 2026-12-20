
import faiss
import numpy as np

class VectorStore:

    def __init__(self, dimension=384):

        self.dimension = dimension

        self.index = faiss.IndexFlatIP(dimension)

    def add_vector(self, embedding):

        vector = np.array(
            [embedding],
            dtype="float32"
        )

        faiss.normalize_L2(vector)

        self.index.add(vector)

    def search(self, embedding, top_k=3):

        vector = np.array(
            [embedding],
            dtype="float32"
        )

        faiss.normalize_L2(vector)

        if self.index.ntotal == 0:
            return [], []

        scores, indices = self.index.search(
            vector,
            min(top_k, self.index.ntotal)
        )

        return scores[0], indices[0]