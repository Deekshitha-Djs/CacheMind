import numpy as np

from app.cache.vector_store import VectorStore
from app.services.embedding_service import EmbeddingService


def test_vector_store_validation_and_reset():
    # Invalid dimensions
    for bad_dim in (0, -3, True, 3.5, "384"):
        try:
            VectorStore(dimension=bad_dim)
            raise AssertionError(f"Expected ValueError for dimension={bad_dim!r}")
        except ValueError:
            pass

    store = VectorStore(dimension=4)
    assert store.count == 0
    assert store.dimension == 4

    # Invalid top_k
    for bad_k in (0, -1, False, "2"):
        try:
            store.search([1.0, 0.0, 0.0, 0.0], top_k=bad_k)
            raise AssertionError(f"Expected ValueError for top_k={bad_k!r}")
        except ValueError:
            pass

    # Empty search returns consistent numpy arrays
    scores, indices = store.search([1.0, 0.0, 0.0, 0.0])
    assert isinstance(scores, np.ndarray) and scores.shape == (0,)
    assert isinstance(indices, np.ndarray) and indices.shape == (0,)

    # Invalid embeddings rejected
    invalid_vectors = [
        [1.0, 0.0],                          # wrong dimension
        [[1.0, 0.0, 0.0, 0.0]],              # 2D shape
        [0.0, 0.0, 0.0, 0.0],                # zero norm
        [1.0, float("nan"), 0.0, 0.0],       # NaN
        [1.0, float("inf"), 0.0, 0.0],       # Inf
    ]
    for bad_vec in invalid_vectors:
        try:
            store.add_vector(bad_vec)
            raise AssertionError(f"Expected ValueError for add_vector({bad_vec!r})")
        except ValueError:
            pass
    assert store.count == 0

    # Caller's input vector must not be mutated in place
    original = np.array([3.0, 4.0, 0.0, 0.0], dtype="float32")
    original_copy = original.copy()
    store.add_vector(original)
    assert np.array_equal(original, original_copy)
    assert store.count == 1

    # Search rejects invalid embeddings on non-empty index
    for bad_vec in invalid_vectors:
        try:
            store.search(bad_vec)
            raise AssertionError(f"Expected ValueError for search({bad_vec!r})")
        except ValueError:
            pass

    # prepare_vector / add_prepared_vector / truncate
    store.reset()
    prepared_a = store.prepare_vector([1.0, 0.0, 0.0, 0.0])
    prepared_b = store.prepare_vector([0.0, 1.0, 0.0, 0.0])
    store.add_prepared_vector(prepared_a)
    store.add_prepared_vector(prepared_b)
    assert store.count == 2

    for bad_target in (-1, 3, True, 1.5):
        try:
            store.truncate(bad_target)
            raise AssertionError(f"Expected ValueError for truncate({bad_target!r})")
        except ValueError:
            pass

    store.truncate(1)
    assert store.count == 1
    trunc_scores, trunc_indices = store.search([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert int(trunc_indices[0]) == 0
    assert float(trunc_scores[0]) > 0.99

    store.truncate(0)
    assert store.count == 0

    # reset() clears vectors while preserving custom dimension
    store.add_prepared_vector(prepared_a)
    store.reset()
    assert store.count == 0
    assert store.dimension == 4

    print("[PASS] VectorStore validation, immutability, truncate, and reset")


def test_vector_search():
    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    questions = [
        "What is machine learning?",
        "Explain machine learning",
        "What is the weather today?",
    ]

    for question in questions:
        embedding = embedding_service.generate_embedding(question)
        vector_store.add_vector(embedding)

    assert vector_store.count == 3

    query_embedding = embedding_service.generate_embedding("Tell me about machine learning")
    scores, indices = vector_store.search(query_embedding, top_k=3)

    assert len(scores) == 3
    assert len(indices) == 3
    assert questions[int(indices[0])] in {
        "What is machine learning?",
        "Explain machine learning",
    }
    assert float(scores[0]) >= float(scores[1]) >= float(scores[2])
    assert questions[int(indices[-1])] == "What is the weather today?"

    print("[PASS] VectorStore semantic search ranking")


if __name__ == "__main__":
    test_vector_store_validation_and_reset()
    test_vector_search()
