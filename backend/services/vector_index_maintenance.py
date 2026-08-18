"""Deterministic maintenance operations for persisted vector indexes."""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

from backend.core.config import Settings
from backend.repositories.document_repository import DocumentRepository
from backend.services.document_ingestion import (
    parse_document_metadata_json,
    preview_knowledge_document,
)
from backend.services.vector_store import (
    ChromaVectorStore,
    VectorDocumentInput,
)


class VectorIndexRebuildError(RuntimeError):
    """A source or contract failed before the active collection was replaced."""


@dataclass(frozen=True)
class VectorIndexRebuildReport:
    """Auditable result of rebuilding one knowledge-document collection."""

    collection_name: str
    source_document_count: int
    source_chunk_count: int
    rebuilt_chunk_count: int
    embedding_dimension: int
    embedding_fingerprint: str
    source_manifest_sha256: str

    def to_dict(self) -> dict[str, str | int]:
        """Return a JSON-safe representation."""

        return asdict(self)


def rebuild_knowledge_document_collection(
    *,
    collection_name: str,
    repository: DocumentRepository,
    vector_store: ChromaVectorStore,
    settings: Settings,
) -> VectorIndexRebuildReport:
    """Reparse verified stored sources, then atomically replace their collection."""

    records = repository.for_collection(collection_name)
    if not records:
        raise VectorIndexRebuildError(
            f"No knowledge-document sources are registered for '{collection_name}'."
        )

    inputs: list[VectorDocumentInput] = []
    manifest_lines: list[str] = []
    source_chunk_count = 0
    for record in records:
        source_path = Path(record.source_path)
        if not source_path.is_file():
            raise VectorIndexRebuildError(
                f"Source file is missing for '{record.document_id}': {source_path}"
            )
        content = source_path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != record.content_sha256:
            raise VectorIndexRebuildError(
                f"Source SHA mismatch for '{record.document_id}': "
                f"expected {record.content_sha256}, got {digest}."
            )
        metadata = parse_document_metadata_json(record.metadata_json)
        if metadata.collection_name != collection_name:
            raise VectorIndexRebuildError(
                f"Metadata collection mismatch for '{record.document_id}'."
            )
        preview = preview_knowledge_document(
            content=content,
            filename=record.filename,
            settings=settings,
        )
        if preview.chunk_count != record.chunk_count:
            raise VectorIndexRebuildError(
                f"Chunk count changed for '{record.document_id}': "
                f"stored {record.chunk_count}, reparsed {preview.chunk_count}."
            )
        source_chunk_count += record.chunk_count
        inputs.append(
            VectorDocumentInput(
                document_id=record.document_id,
                filename=record.filename,
                metadata=metadata,
                chunks=tuple(preview.chunks),
            )
        )
        manifest_lines.append(
            "|".join(
                (
                    record.document_id,
                    digest,
                    str(record.chunk_count),
                    metadata.model_dump_json(),
                )
            )
        )

    source_manifest_sha256 = hashlib.sha256(
        "\n".join(manifest_lines).encode("utf-8")
    ).hexdigest()
    rebuilt = vector_store.replace_document_collection(collection_name, inputs)
    return VectorIndexRebuildReport(
        collection_name=collection_name,
        source_document_count=len(records),
        source_chunk_count=source_chunk_count,
        rebuilt_chunk_count=rebuilt.chunk_count,
        embedding_dimension=rebuilt.embedding_dimension,
        embedding_fingerprint=rebuilt.embedding_fingerprint,
        source_manifest_sha256=source_manifest_sha256,
    )
