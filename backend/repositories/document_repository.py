"""SQLite metadata repository for indexed knowledge documents."""

from __future__ import annotations

from collections.abc import Sequence

from sqlmodel import Session, col, select

from backend.domain.documents import DocumentListResponse, DocumentRead
from backend.domain.models import KnowledgeDocument


class DocumentRepository:
    """Persist document inventory independently from vector chunks."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get(self, document_id: str) -> KnowledgeDocument | None:
        """Return one document metadata entity."""

        return self._session.get(KnowledgeDocument, document_id)

    def for_content_sha256(self, content_sha256: str) -> Sequence[KnowledgeDocument]:
        """Return every metadata identity registered for identical source bytes."""

        return list(
            self._session.exec(
                select(KnowledgeDocument)
                .where(KnowledgeDocument.content_sha256 == content_sha256)
                .order_by(col(KnowledgeDocument.ingested_at).desc())
            ).all()
        )

    def delete(self, document_id: str) -> None:
        """Delete one metadata identity after its vectors have been removed."""

        document = self.get(document_id)
        if document is None:
            return
        self._session.delete(document)
        self._session.commit()

    def upsert(self, document: KnowledgeDocument) -> None:
        """Insert or replace metadata after successful vector indexing."""

        self._session.merge(document)
        self._session.commit()

    def list_all(self) -> Sequence[KnowledgeDocument]:
        """Return physical metadata rows for maintenance operations."""

        return list(
            self._session.exec(
                select(KnowledgeDocument).order_by(col(KnowledgeDocument.document_id))
            ).all()
        )

    def list(self) -> DocumentListResponse:
        """Return canonical indexed documents, newest first.

        Older deployments could register the same bytes through both the
        Literature V2 and generic knowledge-upload entry points.  Coalescing by
        content hash prevents those aliases from being presented as two source
        documents while the append-only source artifacts remain untouched.
        """

        documents = self._session.exec(
            select(KnowledgeDocument).order_by(col(KnowledgeDocument.ingested_at).desc())
        ).all()
        documents = _canonical_documents(documents)
        return DocumentListResponse(
            total=len(documents),
            items=[_to_read(document) for document in documents],
        )

    def for_collection(self, collection_name: str) -> Sequence[KnowledgeDocument]:
        """Return source records required to deterministically rebuild one index."""

        documents = self._session.exec(
            select(KnowledgeDocument).order_by(col(KnowledgeDocument.document_id))
        ).all()
        return [
            document
            for document in _canonical_documents(documents)
            if document.collection_name == collection_name
        ]


def canonical_document(
    documents: Sequence[KnowledgeDocument],
) -> KnowledgeDocument | None:
    """Choose the stable corpus identity for a set of byte-identical records."""

    if not documents:
        return None
    return max(documents, key=_canonical_priority)


def _canonical_documents(
    documents: Sequence[KnowledgeDocument],
) -> list[KnowledgeDocument]:
    by_hash: dict[str, list[KnowledgeDocument]] = {}
    for document in documents:
        by_hash.setdefault(document.content_sha256, []).append(document)
    canonical = [
        selected
        for records in by_hash.values()
        if (selected := canonical_document(records)) is not None
    ]
    return sorted(canonical, key=lambda item: item.ingested_at, reverse=True)


def _canonical_priority(document: KnowledgeDocument) -> tuple[int, int, int, float, str]:
    document_id = document.document_id.upper()
    document_type = document.document_type.casefold()
    typed_identity = (
        (document_id.startswith("THS-") and _is_thesis(document_type))
        or (document_id.startswith("PAT-") and _is_patent(document_type))
        or (document_id.startswith("LIT-") and _is_literature(document_type))
    )
    corpus_identity = document_id.startswith(("LIT-", "PAT-", "THS-"))
    real_collection = document.collection_name == "literature_chunks_real"
    return (
        int(typed_identity),
        int(corpus_identity),
        int(real_collection),
        document.ingested_at.timestamp(),
        document.document_id,
    )


def _is_thesis(value: str) -> bool:
    return any(token in value for token in ("thesis", "dissertation", "学位", "硕士", "博士"))


def _is_patent(value: str) -> bool:
    return "patent" in value or "专利" in value


def _is_literature(value: str) -> bool:
    return any(token in value for token in ("journal", "article", "literature", "期刊"))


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
