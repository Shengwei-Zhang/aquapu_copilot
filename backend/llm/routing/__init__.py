"""Public factory for scenario-routed DeepSeek execution."""

from backend.core.config import Settings
from backend.core.exceptions import ProviderConfigurationError
from backend.llm.base import EmbeddingClient
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor, RoutedTextProvider
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.router import DeepSeekRouter


def create_routed_executor(
    settings: Settings,
    *,
    provider: RoutedTextProvider | None = None,
) -> RoutedExecutor:
    if provider is None:
        if settings.llm_provider == "mock":
            provider = MockLLMClient()
        elif settings.llm_provider == "deepseek":
            if not settings.deepseek_api_key:
                raise ProviderConfigurationError(
                    "DEEPSEEK_API_KEY is required; routed extraction never uses mock fallback."
                )
            embedding: EmbeddingClient = MockLLMClient()
            provider = DeepSeekClient(settings, embedding)
        else:
            raise ProviderConfigurationError(
                "Literature routing supports only deepseek or explicit mock provider."
            )
    return RoutedExecutor(
        provider=provider,
        policy=load_routing_policy(settings),
        settings=settings,
    )


def create_deepseek_router(settings: Settings) -> DeepSeekRouter:
    return DeepSeekRouter(load_routing_policy(settings))


__all__ = [
    "DeepSeekRouter",
    "RoutedExecutor",
    "create_deepseek_router",
    "create_routed_executor",
]
