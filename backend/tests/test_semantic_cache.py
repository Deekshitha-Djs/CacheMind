from app.cache.semantic_cache import SemanticCache

cache = SemanticCache(similarity_threshold=0.75)

# First question: Store its response
cache.store(
    "What is machine learning?",
    "Machine learning is a branch of AI that enables computers to learn from data."
)

print("\n--- TEST 1: Similar Question ---")

result = cache.search("Explain machine learning")

if result:
    print("CACHE HIT!")
    print("Matched question:", result["matched_question"])
    print("Response:", result["response"])
    print("Similarity:", result["similarity"])
else:
    print("CACHE MISS!")

print("\n--- TEST 2: Unrelated Question ---")

result = cache.search("What is the weather today?")

if result:
    print("CACHE HIT!")
    print(result)
else:
    print("CACHE MISS! Generate a new response.")