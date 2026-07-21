"""Constrained next-experiment recommendation API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.recommendations import RecommendationRequest, RecommendationResponse
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.model_repository import ModelRepository
from backend.services.recommendation_service import generate_recommendations

router = APIRouter(prefix="/recommendations", tags=["recommendations"])
SessionDependency = Annotated[Session, Depends(get_session)]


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
