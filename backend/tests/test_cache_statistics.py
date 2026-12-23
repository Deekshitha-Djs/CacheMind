from app.cache.semantic_cache import SemanticCache


def test_cache_statistics():
    cache = SemanticCache(similarity_threshold=0.75)

    # Initial empty stats (hit_rate must be float 0.0)
    initial_stats = cache.get_statistics()
    assert initial_stats == {
        "total_queries": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "hit_rate": 0.0,
        "cached_entries": 0,
    }
    assert isinstance(initial_stats["hit_rate"], float)

    # Store one question and response
    cache.store(
        "What is machine learning?",
        "Machine learning allows computers to learn from data.",
    )

    # Perform valid queries: 2 hits, 1 miss
    assert cache.search("Explain machine learning") is not None
    assert cache.search("What is the weather today?") is None
    assert cache.search("What is machine learning?") is not None  # exact match

    stats = cache.get_statistics()
    assert stats == {
        "total_queries": 3,
        "cache_hits": 2,
        "cache_misses": 1,
        "hit_rate": 66.67,
        "cached_entries": 1,
    }
    assert stats["total_queries"] == stats["cache_hits"] + stats["cache_misses"]

    # If embedding fails during search, counters must stay consistent
    original_encode = cache.embedding_service.generate_embedding

    def failing_encode(_text):
        raise RuntimeError("Simulated embedding failure")

    cache.embedding_service.generate_embedding = failing_encode
    try:
        cache.search("Some uncached question that triggers embedding")
        raise AssertionError("Expected RuntimeError from failing_encode")
    except RuntimeError:
        pass
    finally:
        cache.embedding_service.generate_embedding = original_encode

    stats_after_error = cache.get_statistics()
    assert stats_after_error == stats
    assert stats_after_error["total_queries"] == (
        stats_after_error["cache_hits"] + stats_after_error["cache_misses"]
    )

    # Clear cache resets entries and all counters
    cache.clear_cache()
    assert cache.get_statistics() == {
        "total_queries": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "hit_rate": 0.0,
        "cached_entries": 0,
    }
    assert cache.vector_store.count == 0
    assert len(cache.cache) == 0

    print("[PASS] Cache statistics accuracy and reset tests")


if __name__ == "__main__":
    test_cache_statistics()
