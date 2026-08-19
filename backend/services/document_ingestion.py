"""Review-first knowledge-document ingestion."""

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from backend.core.config import Settings
from backend.core.exceptions import ImportFileError
from backend.domain.documents import (
    DocumentIngestResponse,
    DocumentMetadata,
    DocumentPreviewResponse,
    DocumentRead,
)
from backend.domain.models import KnowledgeDocument
from backend.repositories.document_repository import DocumentRepository, canonical_document
from backend.services.document_parser import chunk_document, parse_document
from backend.services.vector_store import ChromaVectorStore


def preview_knowledge_document(
    *,
    content: bytes,
    filename: str,
    settings: Settings,
) -> DocumentPreviewResponse:
    """Parse and chunk a document without writing files or vectors."""

    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise ImportFileError(
            f"The uploaded document exceeds the {settings.max_upload_size_mb} MB limit."
        )
    parsed = parse_document(content, filename)
    chunks = chunk_document(parsed)
    return DocumentPreviewResponse(
        filename=Path(filename).name,
        page_count=parsed.page_count,
        character_count=sum(len(segment.text) for segment in parsed.segments),
        chunk_count=len(chunks),
        chunks=chunks,
        warnings=parsed.warnings,
    )


def ingest_knowledge_document(
    *,
    content: bytes,
    filename: str,
    metadata: DocumentMetadata,
    repository: DocumentRepository,
    vector_store: ChromaVectorStore,
    settings: Settings,
    document_id_override: str | None = None,
) -> DocumentIngestResponse:
    """Persist a human-confirmed document and replace identical prior content."""

    preview = preview_knowledge_document(
        content=content,
        filename=filename,
        settings=settings,
    )
    digest = hashlib.sha256(content).hexdigest()
    document_id = document_id_override or f"DOC-{digest[:16]}"
    existing_content_records = list(repository.for_content_sha256(digest))
    existing_canonical = canonical_document(existing_content_records)
    requested_identity_is_ad_hoc = document_id.startswith("DOC-")
    if (
        existing_canonical is not None
        and existing_canonical.document_id != document_id
        and (
            requested_identity_is_ad_hoc
            or not existing_canonical.document_id.startswith("DOC-")
        )
    ):
        _remove_duplicate_content_records(
            records=existing_content_records,
            keep_document_id=existing_canonical.document_id,
            repository=repository,
            vector_store=vector_store,
        )
        return DocumentIngestResponse(
            document=_to_read(existing_canonical),
            replaced_existing=True,
            message=(
                "This source content is already indexed as canonical document "
                f"'{existing_canonical.document_id}'. The duplicate upload was not added."
            ),
        )

    # A typed Literature V2 identity supersedes an earlier generic DOC alias,
    # but the old vectors are removed only after the canonical replacement is
    # safely persisted.
    superseded_records = (
        [
            record
            for record in existing_content_records
            if record.document_id != document_id
        ]
        if document_id_override is not None
        else []
    )

    replaced_existing = repository.get(document_id) is not None
    safe_filename = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(filename).name)
    stored_name = f"{digest[:16]}_{safe_filename}"
    storage_directory = settings.upload_dir / "knowledge"
    storage_directory.mkdir(parents=True, exist_ok=True)
    stored_path = storage_directory / stored_name
    stored_path.write_bytes(content)

    vector_store.upsert_document(
        document_id=document_id,
        filename=preview.filename,
        metadata=metadata,
        chunks=preview.chunks,
    )
    document = KnowledgeDocument(
        document_id=document_id,
        title=metadata.title,
        filename=preview.filename,
        document_type=metadata.document_type,
        collection_name=metadata.collection_name,
        publication_year=metadata.publication_year,
        source_path=str(stored_path),
        content_sha256=digest,
        chunk_count=preview.chunk_count,
        metadata_json=metadata.model_dump_json(),
        ingested_at=datetime.now(UTC),
    )
    repository.upsert(document)
    _remove_duplicate_content_records(
        records=superseded_records,
        keep_document_id=document_id,
        repository=repository,
        vector_store=vector_store,
    )
    replaced_content_identity = replaced_existing or bool(superseded_records)
    return DocumentIngestResponse(
        document=_to_read(document),
        replaced_existing=replaced_content_identity,
        message=(
            f"Indexed {preview.chunk_count} chunks from '{metadata.title}'"
            + (
                " and replaced the existing index."
                if replaced_content_identity
                else "."
            )
        ),
    )


def deduplicate_knowledge_documents(
    *,
    repository: DocumentRepository,
    vector_store: ChromaVectorStore,
) -> dict[str, str]:
    """Remove byte-identical vector/metadata aliases and retain canonical IDs."""

    records = list(repository.list_all())
    by_hash: dict[str, list[KnowledgeDocument]] = {}
    for record in records:
        by_hash.setdefault(record.content_sha256, []).append(record)
    removed: dict[str, str] = {}
    for duplicate_records in by_hash.values():
        canonical = canonical_document(duplicate_records)
        if canonical is None:
            continue
        for record in duplicate_records:
            if record.document_id == canonical.document_id:
                continue
            vector_store.delete_document(
                collection_name=record.collection_name,
                document_id=record.document_id,
            )
            repository.delete(record.document_id)
            removed[record.document_id] = canonical.document_id
    return removed


def _remove_duplicate_content_records(
    *,
    records: list[KnowledgeDocument],
    keep_document_id: str,
    repository: DocumentRepository,
    vector_store: ChromaVectorStore,
) -> None:
    for record in records:
        if record.document_id == keep_document_id:
            continue
        vector_store.delete_document(
            collection_name=record.collection_name,
            document_id=record.document_id,
        )
        repository.delete(record.document_id)


def parse_document_metadata_json(value: str) -> DocumentMetadata:
    """Validate multipart JSON metadata with a clear client-facing error."""

    try:
        raw = json.loads(value)
        return DocumentMetadata.model_validate(raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ImportFileError(f"Invalid document metadata: {exc}") from exc


def _to_read(document: KnowledgeDocument) -> DocumentRead:
    return DocumentRead(
        document_id=document.document_id,
        title=document.title,
        filename=document.filename,
        document_type=document.document_type,
        collection_name=document.collection_name,
        publication_year=document.publication_year,
        chunk_count=document.chunk_count,
        ingested_at=document.ingested_at,
    )
