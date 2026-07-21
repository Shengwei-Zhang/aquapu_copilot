"""Language-model provider abstractions."""

from backend.core.config import Settings
from backend.llm.azure_openai_client import AzureOpenAIClient
from backend.llm.base import EmbeddingClient, LLMClient
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.offline_fallback import OfflineFallbackClient
from backend.llm.openai_client import OpenAIClient


def create_llm_client(settings: Settings) -> LLMClient:
    """Create the provider selected by validated application settings."""

    if settings.llm_provider == "deepseek":
        embedding_client: EmbeddingClient
        if settings.embedding_provider == "local":
            embedding_client = LocalEmbeddingClient()
        else:
            embedding_client = MockLLMClient()
        if not settings.deepseek_api_key:
            return OfflineFallbackClient(embedding_client)
        return DeepSeekClient(settings, embedding_client)
    if settings.llm_provider == "openai":
        return OpenAIClient(settings)
    if settings.llm_provider == "azure_openai":
        return AzureOpenAIClient(settings)
    return MockLLMClient()


__all__ = ["LLMClient", "create_llm_client"]
