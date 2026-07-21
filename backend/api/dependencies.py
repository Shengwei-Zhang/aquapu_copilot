"""Shared external-service dependencies."""

from functools import lru_cache

from fastapi import HTTPException, status

from backend.core.config import get_settings
from backend.llm import create_llm_client
from backend.llm.base import LLMClient
from backend.services.vector_store import ChromaVectorStore


@lru_cache
def get_llm_client() -> LLMClient:
    """Return the configured language-model and embedding provider."""

    return create_llm_client(get_settings())


@lru_cache
def get_vector_store() -> ChromaVectorStore:
    """Return the process-wide persistent vector store."""

    settings = get_settings()
    return ChromaVectorStore(settings.chroma_persist_dir, get_llm_client())


def ensure_writes_allowed() -> None:
    """Reject shared persistence mutations in public demonstration mode."""

    if get_settings().public_demo:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This public deployment is read-only. Run a private instance to persist data.",
        )
