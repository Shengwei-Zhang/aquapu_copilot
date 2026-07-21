"""Knowledge-document preview and ingestion API."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlmodel import Session

from backend.api.dependencies import ensure_writes_allowed, get_vector_store
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.core.exceptions import ImportFileError
from backend.domain.documents import (
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentPreviewResponse,
)
from backend.repositories.document_repository import DocumentRepository
from backend.services.document_ingestion import (
    ingest_knowledge_document,
    parse_document_metadata_json,
    preview_knowledge_document,
)
from backend.services.vector_store import ChromaVectorStore

router = APIRouter(prefix="/documents", tags=["documents"])

SessionDependency = Annotated[Session, Depends(get_session)]
VectorStoreDependency = Annotated[ChromaVectorStore, Depends(get_vector_store)]
WritePermission = Annotated[None, Depends(ensure_writes_allowed)]


@router.post("/preview", response_model=DocumentPreviewResponse)
async def preview_document(
    file: Annotated[UploadFile, File(description="PDF, DOCX, TXT, or Markdown")],
) -> DocumentPreviewResponse:
    """Parse and chunk a document without persistence."""

    try:
        return preview_knowledge_document(
            content=await file.read(),
            filename=file.filename or "upload",
            settings=get_settings(),
        )
    except ImportFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/ingest", response_model=DocumentIngestResponse)
async def ingest_document(
    session: SessionDependency,
    vector_store: VectorStoreDependency,
    _write_permission: WritePermission,
    file: Annotated[UploadFile, File(description="Reviewed knowledge document")],
    metadata_json: Annotated[str, Form()],
) -> DocumentIngestResponse:
    """Reparse and index an explicitly confirmed document."""

    try:
        metadata = parse_document_metadata_json(metadata_json)
        return ingest_knowledge_document(
            content=await file.read(),
            filename=file.filename or "upload",
            metadata=metadata,
            repository=DocumentRepository(session),
            vector_store=vector_store,
            settings=get_settings(),
        )
    except ImportFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("", response_model=DocumentListResponse)
def list_documents(session: SessionDependency) -> DocumentListResponse:
    """Return indexed document metadata."""

    return DocumentRepository(session).list()
