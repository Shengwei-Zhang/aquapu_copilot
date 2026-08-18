"""Shared external-service dependencies."""

import hmac
from functools import lru_cache
from typing import Annotated

from fastapi import Header, HTTPException, status

from backend.core.config import get_settings
from backend.llm import create_llm_client
from backend.llm.base import EmbeddingClient, LLMClient
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.llm.mock_client import MockLLMClient
from backend.services.vector_store import ChromaVectorStore


@lru_cache
def get_llm_client() -> LLMClient:
    """Return the configured language-model and embedding provider."""

    return create_llm_client(get_settings())


@lru_cache
def get_embedding_client() -> EmbeddingClient:
    """Return the embedding provider independently of text generation."""

    settings = get_settings()
    if settings.embedding_provider == "local":
        return LocalEmbeddingClient()
    return MockLLMClient()


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    """Return the process-wide persistent vector store."""

    settings = get_settings()
    return ChromaVectorStore(settings.chroma_persist_dir, get_embedding_client())


def ensure_writes_allowed(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Reject public writes and require a bearer token when one is configured."""

    settings = get_settings()
    if settings.public_demo:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This public deployment is read-only. Run a private instance to persist data.",
        )
    expected = (settings.api_access_token or "").strip()
    if not expected:
        if settings.app_env == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Production writes are disabled until AQUAPU_API_TOKEN is configured."
                ),
            )
        return
    scheme, _, provided = (authorization or "").partition(" ")
    if scheme.casefold() != "bearer" or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid bearer token is required for this write operation.",
            headers={"WWW-Authenticate": "Bearer"},
        )
