"""Azure OpenAI provider skeleton for a later integration milestone."""

from backend.core.config import Settings
from backend.core.exceptions import (
    ProviderConfigurationError,
    ProviderNotImplementedError,
)
from backend.llm.base import T


class AzureOpenAIClient:
    """Validate Azure configuration while deferring network integration."""

    def __init__(self, settings: Settings) -> None:
        required = (
            settings.azure_openai_api_key,
            settings.azure_openai_endpoint,
            settings.azure_openai_api_version,
            settings.azure_openai_deployment,
        )
        if not all(required):
            raise ProviderConfigurationError(
                "Azure OpenAI API key, endpoint, version, and deployment are required."
            )
        self._settings = settings

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        raise ProviderNotImplementedError("Azure calls are not implemented in Milestone 1.")

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        del system_prompt, user_prompt, response_model
        raise ProviderNotImplementedError("Azure calls are not implemented in Milestone 1.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise ProviderNotImplementedError("Azure calls are not implemented in Milestone 1.")
