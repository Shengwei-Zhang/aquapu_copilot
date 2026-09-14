"""Local semantic embeddings suitable for credential-free retrieval."""

from typing import Any


class LocalEmbeddingClient:
    """Use Chroma's ONNX MiniLM model without sending source text externally."""

    model_name = "all-MiniLM-L6-v2"
    embedding_dimensions = 384

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._function: Any = DefaultEmbeddingFunction()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._function(texts)
        return [[float(value) for value in vector] for vector in vectors]

    def fingerprint(self) -> str:
        return f"local-onnx:{self.model_name}"
