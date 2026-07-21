"""Read-only operational endpoints for pilot literature extraction."""

from fastapi import APIRouter, HTTPException, status

from backend.core.config import get_settings
from backend.domain.audit_schemas import ArtifactManifestEntry
from backend.domain.pilot_operations import (
    DocumentReviewSummaryResponse,
    PilotReviewQueueResponse,
    PilotStatusResponse,
    RoutingPolicyResponse,
)
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.pilot_operations import (
    PilotOperationsService,
)

router = APIRouter(tags=["pilot-literature"])


def _service() -> PilotOperationsService:
    return PilotOperationsService(get_settings())


@router.get(
    "/literature/pilot/status",
    response_model=PilotStatusResponse,
)
def pilot_status() -> PilotStatusResponse:
    return _service().status()


@router.get(
    "/literature/documents/{document_id}/review-summary",
    response_model=DocumentReviewSummaryResponse,
)
def document_review_summary(
    document_id: str,
) -> DocumentReviewSummaryResponse:
    if document_id not in get_settings().pilot_document_ids:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Pilot document not found.",
        )
    return _service().document_review_summary(document_id)


@router.get(
    "/literature/review/queue",
    response_model=PilotReviewQueueResponse,
)
def pilot_review_queue() -> PilotReviewQueueResponse:
    return _service().review_queue()


@router.get(
    "/llm/routing/policy",
    response_model=RoutingPolicyResponse,
)
def routing_policy() -> RoutingPolicyResponse:
    return _service().routing_policy()


@router.get(
    "/artifacts/current",
    response_model=list[ArtifactManifestEntry],
)
def current_artifacts() -> list[ArtifactManifestEntry]:
    return [
        item
        for item in ArtifactManifestService(get_settings()).list_artifacts()
        if item.status == "current"
    ]
