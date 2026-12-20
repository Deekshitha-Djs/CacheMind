
from app.services.embedding_service import EmbeddingService
from app.cache.vector_store import VectorStore

class SemanticCache:

    def __init__(self, similarity_threshold=0.75):

        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

        self.similarity_threshold = similarity_threshold

        self.cache = []

        # Cache statistics
        self.hits = 0
        self.misses = 0
        self.total_queries = 0

    def store(self, question, response):

        embedding = self.embedding_service.generate_embedding(question)

        self.vector_store.add_vector(embedding)

        self.cache.append({
            "question": question,
            "response": response
        })

    def search(self, question):

        self.total_queries += 1

        embedding = self.embedding_service.generate_embedding(question)

        scores, indices = self.vector_store.search(embedding)

        if len(indices) == 0:
            self.misses += 1
            return None

        best_score = float(scores[0])
        best_index = int(indices[0])

        if (
            best_score >= self.similarity_threshold
            and 0 <= best_index < len(self.cache)
        ):

            self.hits += 1

            return {
                "response": self.cache[best_index]["response"],
                "matched_question": self.cache[best_index]["question"],
                "similarity": best_score,
                "cache_hit": True
            }

        self.misses += 1
        return None

    def get_statistics(self):

        hit_rate = (
            (self.hits / self.total_queries) * 100
            if self.total_queries > 0
            else 0
        )

        return {
            "total_queries": self.total_queries,
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "hit_rate": round(hit_rate, 2)
        }

    def clear_cache(self):

        self.cache = []
        self.vector_store = VectorStore()

        self.hits = 0
        self.misses = 0
        self.total_queries = 0