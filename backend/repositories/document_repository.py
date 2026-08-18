"""SQLite metadata repository for indexed knowledge documents."""

from __future__ import annotations

from collections.abc import Sequence

from sqlmodel import Session, col, func, select

from backend.domain.documents import DocumentListResponse, DocumentRead
from backend.domain.models import KnowledgeDocument


class DocumentRepository:
    """Persist document inventory independently from vector chunks."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get(self, document_id: str) -> KnowledgeDocument | None:
        """Return one document metadata entity."""

        return self._session.get(KnowledgeDocument, document_id)

    def upsert(self, document: KnowledgeDocument) -> None:
        """Insert or replace metadata after successful vector indexing."""

        self._session.merge(document)
        self._session.commit()

    def list(self) -> DocumentListResponse:
        """Return all indexed documents, newest first."""

        total = int(self._session.exec(select(func.count()).select_from(KnowledgeDocument)).one())
        documents = self._session.exec(
            select(KnowledgeDocument).order_by(col(KnowledgeDocument.ingested_at).desc())
        ).all()
        return DocumentListResponse(
            total=total,
            items=[_to_read(document) for document in documents],
        )

    def for_collection(self, collection_name: str) -> Sequence[KnowledgeDocument]:
        """Return source records required to deterministically rebuild one index."""

        return list(
            self._session.exec(
                select(KnowledgeDocument)
                .where(KnowledgeDocument.collection_name == collection_name)
                .order_by(col(KnowledgeDocument.document_id))
            ).all()
        )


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
