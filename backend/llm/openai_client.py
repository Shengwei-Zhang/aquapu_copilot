"""OpenAI provider skeleton for a later integration milestone."""

from backend.core.config import Settings
from backend.core.exceptions import (
    ProviderConfigurationError,
    ProviderNotImplementedError,
)
from backend.llm.base import T


class OpenAIClient:
    """Validate OpenAI configuration while deferring network integration."""

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key or not settings.llm_model:
            raise ProviderConfigurationError(
                "OPENAI_API_KEY and LLM_MODEL are required for the OpenAI provider."
            )
        self._settings = settings

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        raise ProviderNotImplementedError("OpenAI calls are not implemented in Milestone 1.")

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        del system_prompt, user_prompt, response_model
        raise ProviderNotImplementedError("OpenAI calls are not implemented in Milestone 1.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        del texts
        raise ProviderNotImplementedError("OpenAI calls are not implemented in Milestone 1.")
