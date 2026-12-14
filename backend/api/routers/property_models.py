"""Property analytics and reproducible baseline model endpoints."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import Session

from backend.api.dependencies import ensure_writes_allowed
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.modeling import (
    FormalPropertyAnalyticsResponse,
    FormalPropertyGrouping,
    FormalPropertyOptionsResponse,
    ModelCard,
    ModelDataSource,
    ModelListResponse,
    PropertyAnalyticsResponse,
    PropertyTarget,
    TrainModelRequest,
)
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.repositories.model_repository import ModelRepository
from backend.services.formal_property_analytics import (
    analyze_formal_property,
    formal_property_options,
)
from backend.services.modeling_service import train_property_model
from backend.services.property_analytics import analyze_property

router = APIRouter(tags=["property-modeling"])
SessionDependency = Annotated[Session, Depends(get_session)]
WritePermission = Annotated[None, Depends(ensure_writes_allowed)]
GroupingField = Literal[
    "formulation_family",
    "substrate_pair",
    "polyol",
    "diisocyanate",
]


@router.get(
    "/analytics/formal-properties",
    response_model=FormalPropertyOptionsResponse,
)
def get_formal_property_options(
    session: SessionDependency,
) -> FormalPropertyOptionsResponse:
    """Return analyzable fields from active formal Literature V2 releases."""

    return formal_property_options(LiteratureReleaseRepository(session))


@router.get(
    "/analytics/formal-properties/{field_code}",
    response_model=FormalPropertyAnalyticsResponse,
)
def get_formal_property_analytics(
    field_code: str,
    session: SessionDependency,
    unit: Annotated[str | None, Query()] = None,
    group_by: Annotated[FormalPropertyGrouping, Query()] = "document_id",
) -> FormalPropertyAnalyticsResponse:
    """Analyze one formal field without mixing units or synthetic records."""

    try:
        return analyze_formal_property(
            LiteratureReleaseRepository(session),
            field_code=field_code,
            unit=unit,
            group_by=group_by,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/analytics/properties/{target}",
    response_model=PropertyAnalyticsResponse,
)
def get_property_analytics(
    target: PropertyTarget,
    session: SessionDependency,
    group_by: Annotated[GroupingField, Query()] = "formulation_family",
    data_source: Annotated[ModelDataSource, Query()] = "synthetic",
) -> PropertyAnalyticsResponse:
    """Return auditable descriptive and correlation analysis."""

    details = ExperimentRepository(session).all_details(source_type=data_source)
    return analyze_property(details, target, group_by, data_source=data_source)


@router.post("/models/train", response_model=ModelCard)
def train_model(
    request: TrainModelRequest,
    session: SessionDependency,
    _write_permission: WritePermission,
) -> ModelCard:
    """Train and persist an exploratory model after baseline comparison."""

    try:
        details = ExperimentRepository(session).all_details(source_type=request.data_source)
        card, _ = train_property_model(
            details,
            request,
            get_settings().model_artifact_dir,
        )
        ModelRepository(session).save(card)
        return card
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get("/models", response_model=ModelListResponse)
def list_models(session: SessionDependency) -> ModelListResponse:
    """List previously persisted model cards."""

    return ModelRepository(session).list_models()


@router.get("/models/{model_id}/metrics", response_model=ModelCard)
def get_model_metrics(model_id: str, session: SessionDependency) -> ModelCard:
    """Return metrics, diagnostics, and the full model card."""

    card = ModelRepository(session).get(model_id)
    if card is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' was not found.",
        )
    return card


@router.get("/models/{model_id}", response_model=ModelCard)
def get_model(model_id: str, session: SessionDependency) -> ModelCard:
    """Return one persisted model card."""

    card = ModelRepository(session).get(model_id)
    if card is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_id}' was not found.",
        )
    return card
