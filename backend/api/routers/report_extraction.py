"""Review-first laboratory report extraction API."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlmodel import Session

from backend.api.dependencies import ensure_writes_allowed, get_llm_client
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.core.exceptions import ImportFileError
from backend.domain.report_extraction import (
    ReportExtractionCommitRequest,
    ReportExtractionCommitResponse,
    ReportExtractionPreview,
)
from backend.llm.base import LLMClient
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.report_extraction import (
    commit_report_extraction,
    preview_report_extraction,
)

router = APIRouter(prefix="/report-extraction", tags=["report-extraction"])
SessionDependency = Annotated[Session, Depends(get_session)]
LLMDependency = Annotated[LLMClient, Depends(get_llm_client)]
WritePermission = Annotated[None, Depends(ensure_writes_allowed)]


@router.post("/preview", response_model=ReportExtractionPreview)
async def preview(
    llm_client: LLMDependency,
    file: Annotated[UploadFile, File(description="PDF, DOCX, TXT, or Markdown lab report")],
) -> ReportExtractionPreview:
    """Extract traceable candidate fields without persistence."""

    settings = get_settings()
    try:
        return preview_report_extraction(
            content=await file.read(),
            filename=file.filename or "report",
            settings=settings,
            generation_client=llm_client if settings.llm_provider != "mock" else None,
        )
    except ImportFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/confirm", response_model=ReportExtractionCommitResponse)
def confirm(
    request: ReportExtractionCommitRequest,
    session: SessionDependency,
    _write_permission: WritePermission,
) -> ReportExtractionCommitResponse:
    """Persist only fields explicitly reviewed and submitted by a user."""

    try:
        return commit_report_extraction(
            request,
            repository=ExperimentRepository(session),
        )
    except ImportFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
