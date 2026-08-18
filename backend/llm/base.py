"""Provider-neutral LLM contracts."""

from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class NonBillableProviderPreflightError(RuntimeError):
    """A local gate failed before any request reached the provider."""


@dataclass(frozen=True)
class ProviderCallMetrics:
    """Non-sensitive diagnostics for the most recent provider operation."""

    model: str
    latency_seconds: float
    retry_count: int
    repair_count: int
    input_character_count: int
    output_character_count: int
    success: bool
    error_type: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    provider_request_id: str | None = None
    finish_reason: str | None = None
    content_length: int | None = None
    reasoning_content_length: int | None = None
    http_status: int | None = None
    empty_completion_class: str | None = None


class TextGenerationClient(Protocol):
    """Text generation operations used by RAG and extraction."""

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        """Generate text from system and user instructions."""

        ...

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Generate and validate a structured response."""

        ...


class EmbeddingClient(Protocol):
    """Embedding operation used by vector retrieval."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector for each input text."""

        ...


class LLMClient(TextGenerationClient, EmbeddingClient, Protocol):
    """Combined provider retained for dependency-injection compatibility."""
