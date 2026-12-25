import logging
import math
import re
import threading

from app.cache.vector_store import VectorStore
from app.database.cache_repository import DuplicateCacheEntryError
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class SemanticCache:

    def __init__(self, similarity_threshold=0.75, repository=None):
        self.similarity_threshold = self._validate_threshold(similarity_threshold)

        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.repository = repository

        self.cache = []
        self._question_to_index = {}
        self._lock = threading.Lock()

        # Cache statistics (session-scoped)
        self.hits = 0
        self.misses = 0
        self.total_queries = 0

        if self.repository is not None:
            self._load_from_repository()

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

    def _load_from_repository(self):
        rows = self.repository.list_entries()
        if not rows:
            return

        validated_entries = []
        seen_keys = set()

        for row in rows:
            row_id = row.get("id", "unknown")

            try:
                question = self._validate_text(row.get("question"), "question")
                response = self._validate_text(row.get("response"), "response")
                normalized_key = self._validate_text(
                    row.get("normalized_question"),
                    "normalized_question",
                )
            except ValueError as exc:
                raise ValueError(
                    f"Invalid persisted cache entry (id={row_id}): {exc}"
                ) from None

            expected_key = self._normalize_question(question)
            if normalized_key != expected_key:
                raise ValueError(
                    f"Invalid persisted cache entry (id={row_id}): normalized_question does not match question."
                )

            if normalized_key in seen_keys:
                raise ValueError(
                    f"Invalid persisted cache entry (id={row_id}): duplicate normalized_question."
                )

            seen_keys.add(normalized_key)
            validated_entries.append((normalized_key, question, response))

        questions = [question for _, question, _ in validated_entries]
        embeddings = self.embedding_service.generate_embeddings(questions)

        if len(embeddings) != len(validated_entries):
            raise RuntimeError(
                "Embedding count did not match persisted cache entries during startup load."
            )

        prepared_vectors = [
            self.vector_store.prepare_vector(embedding)
            for embedding in embeddings
        ]

        with self._lock:
            try:
                self.cache.clear()
                self._question_to_index.clear()
                self.vector_store.reset()

                for (normalized_key, question, response), vector in zip(
                    validated_entries,
                    prepared_vectors,
                ):
                    self.vector_store.add_prepared_vector(vector)
                    self.cache.append({
                        "question": question,
                        "response": response,
                    })
                    self._question_to_index[normalized_key] = len(self.cache) - 1

                self._check_consistency()
            except Exception:
                self.cache.clear()
                self._question_to_index.clear()
                self.vector_store.reset()
                raise

    def _update_existing_entry_unlocked(
        self,
        existing_index: int,
        normalized_key: str,
        cleaned_response: str,
    ) -> dict:
        previous_response = self.cache[existing_index]["response"]
        original_question = self.cache[existing_index]["question"]
        db_result = None

        if self.repository is not None:
            db_result = self.repository.upsert_entry(
                normalized_key,
                original_question,
                cleaned_response,
            )

        try:
            self.cache[existing_index]["response"] = cleaned_response
        except Exception:
            self.cache[existing_index]["response"] = previous_response
            if self.repository is not None and db_result is not None:
                try:
                    if db_result["updated"]:
                        self.repository.upsert_entry(
                            normalized_key,
                            original_question,
                            db_result["previous_response"],
                        )
                    else:
                        self.repository.delete_entry(normalized_key)
                except Exception as rollback_exc:
                    logger.error(
                        "Failed to roll back SQLite update (error_type=%s)",
                        type(rollback_exc).__name__,
                    )
            raise

        return {
            "updated": True,
            "cached_entries": len(self.cache),
        }

    def store(self, question, response):
        cleaned_question = self._validate_text(question, "question")
        cleaned_response = self._validate_text(response, "response")
        normalized_key = self._normalize_question(cleaned_question)

        # Fast path: update existing exact duplicate without re-embedding
        with self._lock:
            existing_index = self._question_to_index.get(normalized_key)
            if existing_index is not None:
                return self._update_existing_entry_unlocked(
                    existing_index,
                    normalized_key,
                    cleaned_response,
                )

        # Generate embedding outside the lock so concurrent reads/stats stay responsive
        embedding = self.embedding_service.generate_embedding(cleaned_question)
        # Pre-validate and normalize vector before writing to SQLite
        prepared_vector = self.vector_store.prepare_vector(embedding)

        with self._lock:
            # Re-check in case a concurrent store inserted the same question while embedding
            existing_index = self._question_to_index.get(normalized_key)
            if existing_index is not None:
                return self._update_existing_entry_unlocked(
                    existing_index,
                    normalized_key,
                    cleaned_response,
                )

            self._check_consistency()

            entry = {
                "question": cleaned_question,
                "response": cleaned_response,
            }

            db_inserted = False
            if self.repository is not None:
                try:
                    self.repository.insert_entry(
                        normalized_key,
                        cleaned_question,
                        cleaned_response,
                    )
                    db_inserted = True
                except DuplicateCacheEntryError:
                    raise RuntimeError(
                        "Persisted cache entry already exists out of sync with in-memory state."
                    ) from None

            prev_count = len(self.cache)
            vector_added = False
            entry_appended = False

            try:
                self.vector_store.add_prepared_vector(prepared_vector)
                vector_added = True
                self.cache.append(entry)
                entry_appended = True
                self._question_to_index[normalized_key] = len(self.cache) - 1
            except Exception:
                if entry_appended:
                    del self.cache[prev_count:]
                self._question_to_index.pop(normalized_key, None)

                if vector_added:
                    try:
                        self.vector_store.truncate(prev_count)
                    except Exception as truncate_exc:
                        logger.error(
                            "Failed to roll back FAISS index (error_type=%s)",
                            type(truncate_exc).__name__,
                        )

                if self.repository is not None and db_inserted:
                    try:
                        self.repository.delete_entry(normalized_key)
                    except Exception as rollback_exc:
                        logger.error(
                            "Failed to roll back SQLite insert (error_type=%s)",
                            type(rollback_exc).__name__,
                        )

                raise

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
            if self.repository is not None:
                self.repository.clear_entries()

            self.cache.clear()
            self._question_to_index.clear()
            self.vector_store.reset()

            self.hits = 0
            self.misses = 0
            self.total_queries = 0
