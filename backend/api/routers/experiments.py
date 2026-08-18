"""Read-only experiment API for Milestone 2."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlmodel import Session

from backend.api.dependencies import ensure_writes_allowed
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.core.exceptions import ImportFileError
from backend.domain.ingestion import ImportCommitResponse, ImportPreviewResponse
from backend.domain.schemas import (
    ExperimentDetail,
    ExperimentFilterOptions,
    ExperimentListResponse,
    SimilarExperimentsResponse,
)
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.experiment_import import (
    commit_experiment_import,
    parse_mapping_json,
    preview_experiment_import,
)
from backend.services.similarity_service import find_similar_experiments

router = APIRouter(prefix="/experiments", tags=["experiments"])

SessionDependency = Annotated[Session, Depends(get_session)]
WritePermission = Annotated[None, Depends(ensure_writes_allowed)]


@router.post("/import/preview", response_model=ImportPreviewResponse)
async def preview_import(
    session: SessionDependency,
    file: Annotated[UploadFile, File(description="UTF-8 CSV or XLSX experiment table")],
    column_mapping: Annotated[str | None, Form()] = None,
) -> ImportPreviewResponse:
    """Preview mapping, normalization, and validation without persistence."""

    try:
        content = await file.read()
        mapping = parse_mapping_json(column_mapping)
        return preview_experiment_import(
            content=content,
            filename=file.filename or "upload",
            custom_mapping=mapping,
            repository=ExperimentRepository(session),
            settings=get_settings(),
        )
    except ImportFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/import", response_model=ImportCommitResponse)
async def confirm_import(
    session: SessionDependency,
    _write_permission: WritePermission,
    file: Annotated[UploadFile, File(description="Reviewed CSV or XLSX experiment table")],
    column_mapping: Annotated[str | None, Form()] = None,
) -> ImportCommitResponse:
    """Revalidate and persist an explicitly confirmed upload."""

    try:
        content = await file.read()
        mapping = parse_mapping_json(column_mapping)
        return commit_experiment_import(
            content=content,
            filename=file.filename or "upload",
            custom_mapping=mapping,
            repository=ExperimentRepository(session),
            settings=get_settings(),
        )
    except ImportFileError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("", response_model=ExperimentListResponse)
def list_experiments(
    session: SessionDependency,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 25,
    formulation_family: str | None = None,
    substrate: str | None = None,
    source_type: str | None = None,
    data_quality_status: str | None = None,
    polyol: str | None = None,
    diisocyanate: str | None = None,
    nco_oh_min: Annotated[float | None, Query(gt=0)] = None,
    nco_oh_max: Annotated[float | None, Query(gt=0)] = None,
    solid_content_min: Annotated[float | None, Query(ge=0, le=100)] = None,
    viscosity_max: Annotated[float | None, Query(ge=0)] = None,
) -> ExperimentListResponse:
    """Search structured experiments with stable pagination."""

    total, items = ExperimentRepository(session).search(
        offset=offset,
        limit=limit,
        formulation_family=formulation_family,
        substrate=substrate,
        source_type=source_type,
        data_quality_status=data_quality_status,
        polyol=polyol,
        diisocyanate=diisocyanate,
        nco_oh_min=nco_oh_min,
        nco_oh_max=nco_oh_max,
        solid_content_min=solid_content_min,
        viscosity_max=viscosity_max,
    )
    return ExperimentListResponse(total=total, offset=offset, limit=limit, items=items)


@router.get("/options", response_model=ExperimentFilterOptions)
def get_filter_options(
    session: SessionDependency,
    source_type: str | None = None,
) -> ExperimentFilterOptions:
    """Return available experiment filters and observed ranges."""

    return ExperimentRepository(session).filter_options(source_type=source_type)


@router.get("/{experiment_id}/similar", response_model=SimilarExperimentsResponse)
def get_similar_experiments(
    experiment_id: str,
    session: SessionDependency,
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> SimilarExperimentsResponse:
    """Return nearest historical experiments using interpretable features."""

    result = find_similar_experiments(
        ExperimentRepository(session),
        experiment_id,
        limit=limit,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' was not found.",
        )
    return result


@router.get("/{experiment_id}", response_model=ExperimentDetail)
def get_experiment(experiment_id: str, session: SessionDependency) -> ExperimentDetail:
    """Return a complete structured experiment."""

    experiment = ExperimentRepository(session).get(experiment_id)
    if experiment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Experiment '{experiment_id}' was not found.",
        )
    return experiment
