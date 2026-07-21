"""Traceable Markdown report API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.reports import ReportGenerateRequest, ReportListResponse, ReportRead
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.model_repository import ModelRepository
from backend.repositories.report_repository import ReportRepository
from backend.services.report_service import generate_report

router = APIRouter(prefix="/reports", tags=["reports"])
SessionDependency = Annotated[Session, Depends(get_session)]


@router.post("/generate", response_model=ReportRead)
def generate(
    request: ReportGenerateRequest,
    session: SessionDependency,
) -> ReportRead:
    """Generate and persist one source-labeled Markdown report."""

    try:
        report = generate_report(
            request,
            ExperimentRepository(session),
            DocumentRepository(session),
            ModelRepository(session),
            get_settings().report_artifact_dir,
        )
        if not get_settings().public_demo:
            ReportRepository(session).save(report)
        return report
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get("", response_model=ReportListResponse)
def list_reports(session: SessionDependency) -> ReportListResponse:
    """List generated reports."""

    return ReportRepository(session).list_reports()


@router.get("/{report_id}", response_model=ReportRead)
def get_report(report_id: str, session: SessionDependency) -> ReportRead:
    """Return one generated report."""

    report = ReportRepository(session).get(report_id)
    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report '{report_id}' was not found.",
        )
    return report
