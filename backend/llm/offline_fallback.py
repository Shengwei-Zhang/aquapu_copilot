"""Offline fallback combining deterministic generation and semantic retrieval."""

from backend.llm.base import EmbeddingClient, T
from backend.llm.mock_client import MockLLMClient


class OfflineFallbackClient:
    """Keep retrieval available when an external generation key is absent."""

    def __init__(self, embedding_client: EmbeddingClient) -> None:
        self._generation = MockLLMClient()
        self._embedding = embedding_client

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        return self._generation.generate_text(system_prompt, user_prompt)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        return self._generation.generate_structured(
            system_prompt,
            user_prompt,
            response_model,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedding.embed(texts)
