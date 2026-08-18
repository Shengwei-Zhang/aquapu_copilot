"""Constrained next-experiment recommendation API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.recommendations import (
    LiteratureBaselineOptionsResponse,
    LiteratureBaselineRequest,
    LiteratureBaselineResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.repositories.model_repository import ModelRepository
from backend.services.literature_recommendation_service import (
    generate_literature_baselines,
    literature_baseline_options,
)
from backend.services.recommendation_service import generate_recommendations

router = APIRouter(prefix="/recommendations", tags=["recommendations"])
SessionDependency = Annotated[Session, Depends(get_session)]


@router.get(
    "/literature-baselines/options",
    response_model=LiteratureBaselineOptionsResponse,
)
def literature_baseline_form_options(
    session: SessionDependency,
) -> LiteratureBaselineOptionsResponse:
    """Return formal-data-backed substrate and Sample/document suggestions."""

    return literature_baseline_options(LiteratureReleaseRepository(session))


@router.post(
    "/literature-baselines",
    response_model=LiteratureBaselineResponse,
)
def literature_baselines(
    request: LiteratureBaselineRequest,
    session: SessionDependency,
) -> LiteratureBaselineResponse:
    """Return evidence-backed starting points from active formal releases."""

    return generate_literature_baselines(
        LiteratureReleaseRepository(session),
        request,
    )


@router.post("/generate", response_model=RecommendationResponse)
def generate(
    request: RecommendationRequest,
    session: SessionDependency,
) -> RecommendationResponse:
    """Generate bounded and traceable next-experiment hypotheses."""

    try:
        return generate_recommendations(
            ExperimentRepository(session),
            ModelRepository(session),
            request,
            get_settings().model_artifact_dir,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
