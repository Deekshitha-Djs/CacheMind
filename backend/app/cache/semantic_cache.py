import math
import re
import threading

from app.cache.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService


class SemanticCache:

    def __init__(self, similarity_threshold=0.75):
        self.similarity_threshold = self._validate_threshold(similarity_threshold)

        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

        self.cache = []
        self._question_to_index = {}
        self._lock = threading.Lock()

        # Cache statistics
        self.hits = 0
        self.misses = 0
        self.total_queries = 0

    @staticmethod
    def _validate_threshold(threshold) -> float:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("similarity_threshold must be a number between 0.0 and 1.0.")

        value = float(threshold)
        if not math.isfinite(value) or not (0.0 <= value <= 1.0):
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

        return value

    @staticmethod
    def _validate_text(value, field_name: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{field_name} must be a non-empty string.")

        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} must not be empty or whitespace-only.")

        return cleaned

    @staticmethod
    def _normalize_question(question: str) -> str:
        return re.sub(r"\s+", " ", question.strip()).casefold()

    @staticmethod
    def _clamp_similarity(score: float) -> float:
        return max(-1.0, min(1.0, float(score)))

    def _check_consistency(self):
        if self.vector_store.count != len(self.cache):
            raise RuntimeError(
                f"FAISS index ({self.vector_store.count}) and cache list ({len(self.cache)}) are out of sync."
            )

    def store(self, question, response):
        cleaned_question = self._validate_text(question, "question")
        cleaned_response = self._validate_text(response, "response")
        normalized_key = self._normalize_question(cleaned_question)

        # Fast path: update existing exact duplicate without re-embedding
        with self._lock:
            existing_index = self._question_to_index.get(normalized_key)
            if existing_index is not None:
                self.cache[existing_index]["response"] = cleaned_response
                return {
                    "updated": True,
                    "cached_entries": len(self.cache),
                }

        # Generate embedding outside the lock so concurrent reads/stats stay responsive
        embedding = self.embedding_service.generate_embedding(cleaned_question)

        with self._lock:
            # Re-check in case a concurrent store inserted the same question while embedding
            existing_index = self._question_to_index.get(normalized_key)
            if existing_index is not None:
                self.cache[existing_index]["response"] = cleaned_response
                return {
                    "updated": True,
                    "cached_entries": len(self.cache),
                }

            self._check_consistency()

            entry = {
                "question": cleaned_question,
                "response": cleaned_response,
            }

            self.vector_store.add_vector(embedding)
            self.cache.append(entry)
            self._question_to_index[normalized_key] = len(self.cache) - 1

            return {
                "updated": False,
                "cached_entries": len(self.cache),
            }

    def search(self, question, top_k=3):
        cleaned_question = self._validate_text(question, "question")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        normalized_key = self._normalize_question(cleaned_question)

        # Fast paths under lock: exact normalized match or empty cache
        with self._lock:
            exact_index = self._question_to_index.get(normalized_key)
            if exact_index is not None and 0 <= exact_index < len(self.cache):
                self.total_queries += 1
                self.hits += 1
                entry = self.cache[exact_index]
                return {
                    "response": entry["response"],
                    "matched_question": entry["question"],
                    "similarity": 1.0,
                    "cache_hit": True,
                }

            if len(self.cache) == 0 or self.vector_store.count == 0:
                self.total_queries += 1
                self.misses += 1
                return None

        # Compute embedding outside the lock
        embedding = self.embedding_service.generate_embedding(cleaned_question)

        with self._lock:
            # Re-check exact match / empty cache in case state changed while embedding
            exact_index = self._question_to_index.get(normalized_key)
            if exact_index is not None and 0 <= exact_index < len(self.cache):
                self.total_queries += 1
                self.hits += 1
                entry = self.cache[exact_index]
                return {
                    "response": entry["response"],
                    "matched_question": entry["question"],
                    "similarity": 1.0,
                    "cache_hit": True,
                }

            if len(self.cache) == 0 or self.vector_store.count == 0:
                self.total_queries += 1
                self.misses += 1
                return None

            scores, indices = self.vector_store.search(embedding, top_k=top_k)

            best_score = None
            best_index = None

            for raw_score, raw_index in zip(scores, indices):
                index = int(raw_index)
                score = float(raw_score)

                if index < 0 or index >= len(self.cache) or not math.isfinite(score):
                    continue

                clamped_score = self._clamp_similarity(score)
                if best_score is None or clamped_score > best_score:
                    best_score = clamped_score
                    best_index = index

            self.total_queries += 1

            if best_index is not None and best_score >= self.similarity_threshold:
                self.hits += 1
                entry = self.cache[best_index]
                return {
                    "response": entry["response"],
                    "matched_question": entry["question"],
                    "similarity": best_score,
                    "cache_hit": True,
                }

            self.misses += 1
            return None

    def get_statistics(self):
        with self._lock:
            hit_rate = (
                round((self.hits / self.total_queries) * 100, 2)
                if self.total_queries > 0
                else 0.0
            )

            return {
                "total_queries": self.total_queries,
                "cache_hits": self.hits,
                "cache_misses": self.misses,
                "hit_rate": hit_rate,
                "cached_entries": len(self.cache),
            }

    def clear_cache(self):
        with self._lock:
            self.cache.clear()
            self._question_to_index.clear()
            self.vector_store.reset()

            self.hits = 0
            self.misses = 0
            self.total_queries = 0
