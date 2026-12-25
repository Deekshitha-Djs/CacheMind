from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import numpy as np

from app.cache.semantic_cache import SemanticCache
from app.database.cache_repository import CacheRepository


def _assert_raises_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


def test_semantic_cache_engine():
    # 1. Invalid similarity_threshold validation
    for bad_threshold in (-0.1, 1.01, float("nan"), float("inf"), float("-inf"), "0.75", True):
        _assert_raises_value_error(
            lambda t=bad_threshold: SemanticCache(similarity_threshold=t),
            f"threshold={bad_threshold!r}",
        )

    cache = SemanticCache(similarity_threshold=0.75)

    # 2. Empty cache short-circuits before calling embedding service
    original_encode = cache.embedding_service.generate_embedding
    encode_calls = {"count": 0}

    def tracked_encode(text):
        encode_calls["count"] += 1
        return original_encode(text)

    cache.embedding_service.generate_embedding = tracked_encode

    assert cache.search("What is machine learning?") is None
    assert encode_calls["count"] == 0, "Empty cache search should not generate embeddings"

    # 3. Invalid inputs raise ValueError and do not pollute stats
    stats_before_invalid = cache.get_statistics()
    for bad in ("", "   \n\t  ", None, 42):
        _assert_raises_value_error(lambda q=bad: cache.search(q), f"search({bad!r})")
        _assert_raises_value_error(lambda q=bad: cache.store(q, "ok"), f"store question={bad!r}")
        _assert_raises_value_error(lambda r=bad: cache.store("valid", r), f"store response={bad!r}")

    for bad_k in (0, -2, False, "1"):
        _assert_raises_value_error(lambda k=bad_k: cache.search("valid", top_k=k), f"top_k={bad_k!r}")

    assert cache.get_statistics() == stats_before_invalid

    # 4. Store, semantic hit, and unrelated miss
    first_store = cache.store(
        "What is machine learning?",
        "Machine learning is a branch of AI that enables computers to learn from data.",
    )
    assert first_store == {"updated": False, "cached_entries": 1}
    assert cache.vector_store.count == len(cache.cache) == 1

    hit = cache.search("Explain machine learning")
    assert hit is not None
    assert hit["cache_hit"] is True
    assert hit["matched_question"] == "What is machine learning?"
    assert -1.0 <= hit["similarity"] <= 1.0
    assert hit["similarity"] >= 0.75

    miss = cache.search("What is the weather today?")
    assert miss is None

    # 5. Exact duplicate updates response in place without adding a FAISS vector
    encode_before_dup = encode_calls["count"]
    dup_store = cache.store(
        "   what   is\nmachine learning?  ",
        "Updated ML answer.",
    )
    assert dup_store == {"updated": True, "cached_entries": 1}
    assert cache.vector_store.count == len(cache.cache) == 1
    assert encode_calls["count"] == encode_before_dup, "Exact duplicate store should not re-embed"

    exact_hit = cache.search("WHAT IS MACHINE LEARNING?")
    assert exact_hit is not None
    assert exact_hit["cache_hit"] is True
    assert exact_hit["response"] == "Updated ML answer."
    assert exact_hit["similarity"] == 1.0
    assert encode_calls["count"] == encode_before_dup, "Exact match search should bypass embedding"

    # 6. Distinct semantically similar question remains a separate entry
    second_store = cache.store(
        "Explain machine learning",
        "A separate response for a distinct phrasing.",
    )
    assert second_store == {"updated": False, "cached_entries": 2}
    assert cache.vector_store.count == len(cache.cache) == 2

    # 7. Threshold boundary: exact match hits even at 1.0; non-exact below threshold misses
    cache.similarity_threshold = 1.0
    boundary_exact = cache.search("What is machine learning?")
    assert boundary_exact is not None and boundary_exact["similarity"] == 1.0
    assert cache.search("Tell me about machine learning") is None
    cache.similarity_threshold = 0.75

    # 8. Multiple FAISS candidates: invalid index -1 / out-of-range skipped safely
    original_vs_search = cache.vector_store.search
    cache.vector_store.search = lambda emb, top_k=3: (
        np.array([0.99, 0.95, 0.88], dtype="float32"),
        np.array([-1, 999, 0], dtype="int64"),
    )
    fallback_hit = cache.search("Describe ML concepts briefly")
    cache.vector_store.search = original_vs_search
    assert fallback_hit is not None
    assert fallback_hit["matched_question"] == "What is machine learning?"
    assert fallback_hit["response"] == "Updated ML answer."
    assert abs(fallback_hit["similarity"] - 0.88) < 1e-5

    # 9. clear_cache preserves VectorStore object identity and resets state
    original_store_obj = cache.vector_store
    cache.clear_cache()
    assert cache.vector_store is original_store_obj
    assert cache.vector_store.count == 0
    assert len(cache.cache) == 0
    assert cache.get_statistics() == {
        "total_queries": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "hit_rate": 0.0,
        "cached_entries": 0,
    }

    # 10. Concurrent store (including duplicates), search, stats, and invariants
    questions = [
        "What is Python?",
        "What is Docker?",
        "What is FastAPI?",
        "What is Kubernetes?",
        "  what is python?  ",  # duplicate of index 0
        "Explain Python programming",
    ]

    def worker(idx):
        q = questions[idx % len(questions)]
        cache.store(q, f"Answer version {idx} for {q.strip()}")
        cache.search(q)
        cache.get_statistics()

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(worker, range(18)))

    final_stats = cache.get_statistics()
    assert cache.vector_store.count == len(cache.cache) == final_stats["cached_entries"]
    assert final_stats["cached_entries"] == 5, (
        f"Expected 5 unique normalized questions, got {final_stats['cached_entries']}"
    )
    assert final_stats["total_queries"] == (
        final_stats["cache_hits"] + final_stats["cache_misses"]
    )
    assert final_stats["total_queries"] == 18

    print("[PASS] SemanticCache engine regression tests")


def test_semantic_cache_persistence_and_rollback():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "semantic_cache.db"
        repo = CacheRepository(db_path)
        repo.initialize()

        # 1. Persist entries and an exact duplicate update
        cache_a = SemanticCache(similarity_threshold=0.75, repository=repo)
        cache_a.store("What is machine learning?", "Old ML answer.")
        cache_a.store("  what is machine learning?  ", "Updated ML answer.")
        cache_a.store("What is Docker?", "A containerization platform.")
        assert repo.count_entries() == 2
        assert cache_a.vector_store.count == len(cache_a.cache) == 2

        # 2. Simulate restart: fresh SemanticCache reloads rows and rebuilds FAISS
        cache_b = SemanticCache(similarity_threshold=0.75, repository=repo)
        assert cache_b.vector_store.count == len(cache_b.cache) == 2
        # Session-scoped stats reset to zero while cached_entries reflects persisted rows
        assert cache_b.get_statistics() == {
            "total_queries": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "hit_rate": 0.0,
            "cached_entries": 2,
        }

        exact_hit = cache_b.search("WHAT IS MACHINE LEARNING?")
        assert exact_hit is not None
        assert exact_hit["response"] == "Updated ML answer."
        assert exact_hit["similarity"] == 1.0

        semantic_hit = cache_b.search("Explain machine learning")
        assert semantic_hit is not None
        assert semantic_hit["matched_question"] == "What is machine learning?"
        assert semantic_hit["response"] == "Updated ML answer."

        # 3. External out-of-band duplicate in SQLite must NOT be overwritten by insert_entry
        repo.insert_entry(
            "what is rust?",
            "What is Rust?",
            "External original response.",
        )
        _assert_raises_value_error(
            lambda: cache_b.store("  ", "ignored"),
            "invalid store before sync check",
        )
        try:
            cache_b.store("What is Rust?", "Should not overwrite external row.")
            raise AssertionError("Expected RuntimeError for out-of-sync duplicate insert")
        except RuntimeError:
            pass
        assert cache_b.vector_store.count == len(cache_b.cache) == 2
        rows_by_key = {r["normalized_question"]: r for r in repo.list_entries()}
        assert rows_by_key["what is rust?"]["response"] == "External original response."
        repo.delete_entry("what is rust?")
        assert repo.count_entries() == 2

        # 4. Simulated SQLite failure leaves memory, FAISS, and stats unchanged
        original_insert = repo.insert_entry

        def failing_insert(*_args, **_kwargs):
            raise RuntimeError("Simulated SQLite write failure")

        repo.insert_entry = failing_insert
        try:
            cache_b.store("What is Kubernetes?", "Container orchestration.")
            raise AssertionError("Expected RuntimeError from failing_insert")
        except RuntimeError:
            pass
        finally:
            repo.insert_entry = original_insert
        assert cache_b.vector_store.count == len(cache_b.cache) == 2
        assert repo.count_entries() == 2

        # 5. Post-commit failure during FAISS add rolls back SQLite and memory
        original_add_prepared = cache_b.vector_store.add_prepared_vector

        def failing_add_prepared(_vec):
            raise RuntimeError("Simulated FAISS add failure")

        cache_b.vector_store.add_prepared_vector = failing_add_prepared
        try:
            cache_b.store("What is Redis?", "In-memory key-value store.")
            raise AssertionError("Expected RuntimeError from failing_add_prepared")
        except RuntimeError:
            pass
        finally:
            cache_b.vector_store.add_prepared_vector = original_add_prepared
        assert cache_b.vector_store.count == len(cache_b.cache) == 2
        assert repo.count_entries() == 2

        # 6. Post-commit failure AFTER FAISS add rolls back FAISS (truncate), memory, and SQLite
        class FailingAppendList(list):
            def __init__(self, initial, fail_next=False):
                super().__init__(initial)
                self.fail_next = fail_next

            def append(self, item):
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("Simulated memory append failure")
                return super().append(item)

        original_cache_list = cache_b.cache
        cache_b.cache = FailingAppendList(original_cache_list, fail_next=True)
        try:
            cache_b.store("What is GraphQL?", "Query language for APIs.")
            raise AssertionError("Expected RuntimeError from FailingAppendList")
        except RuntimeError:
            pass
        cache_b.cache = list(cache_b.cache)
        assert cache_b.vector_store.count == len(cache_b.cache) == 2
        assert repo.count_entries() == 2
        assert "what is graphql?" not in cache_b._question_to_index

        # 7. clear_cache failure on SQLite preserves in-memory state and FAISS
        original_clear = repo.clear_entries

        def failing_clear():
            raise RuntimeError("Simulated SQLite clear failure")

        repo.clear_entries = failing_clear
        try:
            cache_b.clear_cache()
            raise AssertionError("Expected RuntimeError from failing_clear")
        except RuntimeError:
            pass
        finally:
            repo.clear_entries = original_clear
        assert cache_b.vector_store.count == len(cache_b.cache) == 2
        assert repo.count_entries() == 2

        # 8. clear_cache removes persisted rows so a fresh reload starts empty
        cache_b.clear_cache()
        assert repo.count_entries() == 0
        cache_c = SemanticCache(similarity_threshold=0.75, repository=repo)
        assert cache_c.vector_store.count == len(cache_c.cache) == 0

        # 9. Invalid persisted rows fail startup loudly with ValueError
        bad_cases = [
            ("empty question", "what is bad?", "   ", "Valid response"),
            ("empty response", "what is bad?", "What is bad?", "   "),
            ("mismatched key", "wrong key", "What is bad?", "Valid response"),
        ]
        for label, norm_key, question, response in bad_cases:
            bad_db = Path(tmp_dir) / f"bad_{label.replace(' ', '_')}.db"
            bad_repo = CacheRepository(bad_db)
            bad_repo.initialize()
            bad_repo.insert_entry(norm_key, question, response)
            _assert_raises_value_error(
                lambda r=bad_repo: SemanticCache(similarity_threshold=0.75, repository=r),
                f"invalid DB row ({label})",
            )

    print("[PASS] SemanticCache SQLite persistence, startup validation, and rollback tests")


if __name__ == "__main__":
    test_semantic_cache_engine()
    test_semantic_cache_persistence_and_rollback()
