from sentence_transformers import SentenceTransformer


class EmbeddingService:

    def __init__(self):
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    @staticmethod
    def _validate_text(text: str) -> str:
        if not isinstance(text, str):
            raise ValueError("Text must be a non-empty string.")

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty or whitespace-only.")

        return cleaned

    def generate_embedding(self, text: str):
        cleaned = self._validate_text(text)
        embedding = self.model.encode(cleaned)

        return embedding

    def generate_embeddings(self, texts: list[str]):
        if not isinstance(texts, (list, tuple)) or len(texts) == 0:
            raise ValueError("Texts must be a non-empty list of strings.")

        cleaned_texts = [self._validate_text(text) for text in texts]
        embeddings = self.model.encode(cleaned_texts)

        return embeddings
