
from app.cache.semantic_cache import SemanticCache

cache = SemanticCache(similarity_threshold=0.75)

# Store one question and response
cache.store(
    "What is machine learning?",
    "Machine learning allows computers to learn from data."
)

# Perform queries
cache.search("Explain machine learning")
cache.search("What is the weather today?")
cache.search("Define machine learning")

# Display statistics
print("\n--- CACHE STATISTICS ---")

stats = cache.get_statistics()

print("Total Queries:", stats["total_queries"])
print("Cache Hits:", stats["cache_hits"])
print("Cache Misses:", stats["cache_misses"])
print("Hit Rate:", stats["hit_rate"], "%")

# Test clearing the cache
print("\n--- CLEAR CACHE TEST ---")

cache.clear_cache()

print("After clearing:", cache.get_statistics())
print("Cache entries:", len(cache.cache))
