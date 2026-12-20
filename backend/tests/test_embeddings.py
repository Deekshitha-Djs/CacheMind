
from app.services.embedding_service import EmbeddingService

def test_embedding_generation():
    service = EmbeddingService()

    text = "What is machine learning?"

    embedding = service.generate_embedding(text)

    assert len(embedding) == 384

    print("Embedding generated successfully!")
    print("Vector dimensions:", len(embedding))

if __name__ == "__main__":
    test_embedding_generation()