"""Verified-source vector-index rebuild tests."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlmodel import Session

from backend.core.config import Settings
from backend.domain.documents import DocumentMetadata
from backend.domain.models import KnowledgeDocument
from backend.llm.mock_client import MockLLMClient
from backend.repositories.document_repository import DocumentRepository
from backend.services.vector_index_maintenance import (
    VectorIndexRebuildError,
    rebuild_knowledge_document_collection,
)
from backend.services.vector_store import ChromaVectorStore


def _record(source: Path, *, digest: str) -> KnowledgeDocument:
    metadata = DocumentMetadata(title="Stored source")
    return KnowledgeDocument(
        document_id="DOC-STORED",
        title=metadata.title,
        filename=source.name,
        document_type=metadata.document_type,
        collection_name=metadata.collection_name,
        publication_year=None,
        source_path=str(source),
        content_sha256=digest,
        chunk_count=1,
        metadata_json=metadata.model_dump_json(),
        ingested_at=datetime.now(UTC),
    )


def test_rebuild_knowledge_collection_verifies_sources_before_swap(
    db_session: Session,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.md"
    content = b"# Source\nA deterministic source chunk."
    source.write_bytes(content)
    repository = DocumentRepository(db_session)
    repository.upsert(_record(source, digest=hashlib.sha256(content).hexdigest()))
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
    )
    store = ChromaVectorStore(settings.chroma_persist_dir, MockLLMClient())

    report = rebuild_knowledge_document_collection(
        collection_name="literature_chunks",
        repository=repository,
        vector_store=store,
        settings=settings,
    )

    assert report.source_document_count == 1
    assert report.source_chunk_count == 1
    assert report.rebuilt_chunk_count == 1
    assert store.count("literature_chunks") == 1


def test_rebuild_rejects_changed_source_without_touching_index(
    db_session: Session,
    tmp_path: Path,
) -> None:
    source = tmp_path / "changed.md"
    source.write_bytes(b"changed")
    repository = DocumentRepository(db_session)
    repository.upsert(_record(source, digest="0" * 64))
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
    )
    store = ChromaVectorStore(settings.chroma_persist_dir, MockLLMClient())

    with pytest.raises(VectorIndexRebuildError, match="Source SHA mismatch"):
        rebuild_knowledge_document_collection(
            collection_name="literature_chunks",
            repository=repository,
            vector_store=store,
            settings=settings,
        )

    assert store.count("literature_chunks") == 0
