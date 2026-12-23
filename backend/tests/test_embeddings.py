from app.services.embedding_service import EmbeddingService


def test_embedding_generation():
    service = EmbeddingService()

    embedding = service.generate_embedding("  What is machine learning?  ")
    assert len(embedding) == 384

    batch = service.generate_embeddings([
        "What is machine learning?",
        "Explain neural networks",
    ])
    assert len(batch) == 2
    assert len(batch[0]) == 384
    assert len(batch[1]) == 384

    invalid_single_inputs = ["", "   \t\n", None, 123]
    for bad in invalid_single_inputs:
        try:
            service.generate_embedding(bad)
            raise AssertionError(f"Expected ValueError for generate_embedding({bad!r})")
        except ValueError:
            pass

    invalid_batch_inputs = [[], [""], ["Valid", "   "], ["Valid", None], "not-a-list"]
    for bad in invalid_batch_inputs:
        try:
            service.generate_embeddings(bad)
            raise AssertionError(f"Expected ValueError for generate_embeddings({bad!r})")
        except ValueError:
            pass

    print("[PASS] EmbeddingService generation and validation")


if __name__ == "__main__":
    test_embedding_generation()
