"""Application liveness and persistence-readiness endpoints."""

import os
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel
from sqlalchemy.engine import make_url
from sqlmodel import Session, select

from backend.api.dependencies import get_vector_store
from backend.core.config import get_settings
from backend.core.database import get_engine
from backend.domain.models import LiteratureRelease
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.llm.mock_client import MockLLMClient

router = APIRouter(tags=["health"])


class LivenessResponse(BaseModel):
    """Minimal process liveness response without dependency initialization."""

    status: Literal["ok"]
    service: str


class HealthResponse(BaseModel):
    """Public service health information."""

    status: Literal["ok"]
    service: str
    environment: str
    llm_provider: str
    generation_ready: bool
    real_api_enabled: bool
    embedding_provider: str
    embedding_dimension: int | None
    public_demo: bool


class ReadinessResponse(BaseModel):
    """Non-secret status of persistence used by search and analysis."""

    status: Literal["ready", "degraded"]
    database_ready: bool
    vector_store_ready: bool
    storage_write_ready: bool
    released_document_count: int
    formal_vector_count: int
    real_fulltext_chunk_count: int
    write_access_protected: bool
    errors: list[str]


@router.get("/live", response_model=LivenessResponse)
def liveness() -> LivenessResponse:
    """Report that the API process can serve requests without loading models."""

    return LivenessResponse(status="ok", service="aquapu-copilot-backend")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report process availability and non-secret runtime configuration.

    This endpoint is called on every Streamlit render, so it must not initialize
    Chroma or run an embedding probe. Full persistence and model readiness belongs
    to ``/ready``.
    """

    settings = get_settings()
    embedding_dimension = (
        LocalEmbeddingClient.embedding_dimensions
        if settings.embedding_provider == "local"
        else MockLLMClient.embedding_dimensions
    )
    return HealthResponse(
        status="ok",
        service="aquapu-copilot-backend",
        environment=settings.app_env,
        llm_provider=settings.llm_provider,
        generation_ready=(
            settings.llm_provider == "mock"
            or (
                settings.llm_provider == "deepseek"
                and bool(settings.deepseek_api_key)
                and bool(settings.deepseek_flash_model)
                and bool(settings.deepseek_pro_model)
            )
            or settings.llm_provider in {"openai", "azure_openai"}
        ),
        real_api_enabled=settings.aquapu_allow_real_api,
        embedding_provider=settings.embedding_provider,
        embedding_dimension=embedding_dimension,
        public_demo=settings.public_demo,
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness(response: Response) -> ReadinessResponse:
    """Verify that the structured database and formal vector index are usable."""

    errors: list[str] = []
    released_document_count = 0
    formal_vector_count = 0
    real_fulltext_chunk_count = 0
    database_ready = False
    vector_store_ready = False
    storage_write_ready = True
    try:
        with Session(get_engine()) as session:
            released_document_count = len(
                session.exec(
                    select(LiteratureRelease).where(LiteratureRelease.status == "released")
                ).all()
            )
        database_ready = True
    except Exception as exc:  # pragma: no cover - exercised by deployment failures
        errors.append(f"database:{type(exc).__name__}")
    try:
        vector_store = get_vector_store()
        formal_vector_count = vector_store.count("literature_formal_entities")
        real_fulltext_chunk_count = vector_store.count("literature_chunks_real")
        for collection_name in (
            "literature_chunks",
            "literature_chunks_real",
            "literature_formal_entities",
        ):
            vector_store.validate_collection_compatibility(collection_name)
        vector_store_ready = True
    except Exception as exc:  # pragma: no cover - exercised by deployment failures
        errors.append(f"vector_store:{type(exc).__name__}")
    settings = get_settings()
    storage_paths = {
        "literature_uploads": settings.literature_upload_root,
        "literature_jobs": settings.literature_job_root,
        "parsed_artifacts": settings.literature_v2_parsed_root,
        "knowledge_uploads": settings.upload_dir,
        "vector_index": settings.chroma_persist_dir,
    }
    for name, path in storage_paths.items():
        if not _directory_or_parent_is_writable(path):
            storage_write_ready = False
            errors.append(f"storage:{name}_not_writable")
    database_url = make_url(settings.database_url)
    if (
        database_url.get_backend_name() == "sqlite"
        and database_url.database not in {None, "", ":memory:"}
        and not _sqlite_file_or_parent_is_writable(Path(database_url.database))
    ):
        storage_write_ready = False
        errors.append("storage:database_file_not_writable")
    write_access_protected = bool(settings.public_demo or settings.api_access_token)
    if settings.app_env == "production" and not write_access_protected:
        errors.append("access_control:production_writes_unprotected")
    ready = database_ready and vector_store_ready and storage_write_ready and (
        settings.app_env != "production" or write_access_protected
    )
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if ready else "degraded",
        database_ready=database_ready,
        vector_store_ready=vector_store_ready,
        storage_write_ready=storage_write_ready,
        released_document_count=released_document_count,
        formal_vector_count=formal_vector_count,
        real_fulltext_chunk_count=real_fulltext_chunk_count,
        write_access_protected=write_access_protected,
        errors=errors,
    )


def _directory_or_parent_is_writable(path: Path) -> bool:
    """Check write/search permission using the backend process identity.

    The nearest existing parent is checked when a configured directory has not
    been created yet. This catches host bind mounts owned by a different UID
    without writing probe files on every container health check.
    """

    candidate = path.expanduser()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate.is_dir() and os.access(candidate, os.W_OK | os.X_OK)


def _sqlite_file_or_parent_is_writable(path: Path) -> bool:
    """Require SQLite itself and its parent to support journal/WAL writes."""

    candidate = path.expanduser()
    if candidate.exists():
        return (
            candidate.is_file()
            and os.access(candidate, os.W_OK)
            and os.access(candidate.parent, os.W_OK | os.X_OK)
        )
    return _directory_or_parent_is_writable(candidate.parent)
