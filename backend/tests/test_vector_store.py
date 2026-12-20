
from app.services.embedding_service import EmbeddingService
from app.cache.vector_store import VectorStore

def test_vector_search():

    # Initialize services
    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    # Questions to store
    questions = [
        "What is machine learning?",
        "Explain machine learning",
        "What is the weather today?"
    ]

    # Generate and store embeddings
    for question in questions:
        embedding = embedding_service.generate_embedding(question)
        vector_store.add_vector(embedding)

    # Search using a new question
    query = "Tell me about machine learning"

    query_embedding = embedding_service.generate_embedding(query)

    scores, indices = vector_store.search(query_embedding)

    print("\nSearch Results:")

    for score, index in zip(scores, indices):
        print(f"Question: {questions[index]}")
        print(f"Similarity: {score:.4f}\n")

if __name__ == "__main__":
    test_vector_search()