"""Human-review API for staged literature metadata and experiments."""

import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import ValidationError
from sqlmodel import Session

from backend.api.dependencies import ensure_writes_allowed
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.extraction_schemas import (
    LiteratureExperimentExtraction,
    LiteratureMetadataExtraction,
    ReviewDecisionRequest,
    ReviewQueueStageResponse,
)
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)
from backend.services.extraction_review_service import (
    load_experiment_artifact,
    record_review,
    stage_experiment_artifact,
    stage_metadata_artifact,
)
from backend.services.literature.artifacts import read_pages, read_tables

router = APIRouter(prefix="/literature-reviews", tags=["literature-reviews"])
logger = logging.getLogger(__name__)
SessionDependency = Annotated[Session, Depends(get_session)]
WritePermission = Annotated[None, Depends(ensure_writes_allowed)]


@router.post("/stage", response_model=ReviewQueueStageResponse)
def stage_review_queue(
    session: SessionDependency,
    _write_permission: WritePermission,
) -> ReviewQueueStageResponse:
    """Stage JSON artifacts in queryable tables without approving them."""

    settings = get_settings()
    repository = ExtractionReviewRepository(session)
    metadata_count = 0
    experiment_count = 0
    for path in sorted(settings.metadata_review_dir.glob("*.json")):
        if path.name.endswith("failures.json"):
            continue
        artifact = LiteratureMetadataExtraction.model_validate_json(
            path.read_text(encoding="utf-8")
        )
        stage_metadata_artifact(artifact, repository)
        metadata_count += 1
    for path in sorted(settings.experiment_review_dir.glob("*/merged_experiments.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        experiments = [LiteratureExperimentExtraction.model_validate(item) for item in payload]
        experiment_count += len(stage_experiment_artifact(path, experiments, repository))
    return ReviewQueueStageResponse(
        metadata_documents=metadata_count,
        experiments=experiment_count,
    )


@router.get("/metadata")
def metadata_queue() -> list[dict[str, Any]]:
    """Return metadata artifacts; deterministic manifest fields remain separate."""

    results = []
    for path in sorted(get_settings().metadata_review_dir.glob("*.json")):
        if not path.name.endswith("failures.json"):
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                results.append(value)
    return results


@router.get("/experiments")
def experiment_queue(session: SessionDependency) -> list[dict[str, Any]]:
    """Return queryable experiment records and their field evidence."""

    repository = ExtractionReviewRepository(session)
    results: list[dict[str, Any]] = []
    for record in repository.experiment_records():
        artifact: dict[str, Any] | None
        artifact_error: str | None = None
        try:
            artifact = load_experiment_artifact(record).model_dump(mode="json")
        except (OSError, json.JSONDecodeError, IndexError, ValidationError) as exc:
            logger.warning(
                "Review artifact unavailable for %s: %s",
                record.extraction_id,
                type(exc).__name__,
            )
            artifact = None
            artifact_error = (
                "The staged review artifact is unavailable in this deployment. "
                "Restage the latest review artifacts before reviewing this record."
            )
        results.append(
            {
            "record": record.model_dump(mode="json"),
            "artifact": artifact,
            "artifact_error": artifact_error,
            "fields": [
                field.model_dump(mode="json")
                for field in repository.fields_for_extraction(record.extraction_id)
            ],
            }
        )
    return results


@router.get("/context/{document_id}")
def source_context(
    document_id: str,
    pages: str = "",
    table_ids: str = "",
) -> dict[str, Any]:
    """Return only explicitly requested parsed pages and tables."""

    settings = get_settings()
    requested = {int(value) for value in pages.split(",") if value.strip().isdigit()}
    requested_tables = {
        value.strip() for value in table_ids.split(",") if value.strip()
    }
    page_records = read_pages(settings.literature_interim_dir, document_id)
    table_records = read_tables(settings.literature_interim_dir, document_id)
    page_records = [page for page in page_records if page.page_number in requested]
    table_records = [
        table for table in table_records if table.table_id in requested_tables
    ]
    return {
        "pages": [page.model_dump(mode="json") for page in page_records],
        "tables": [table.model_dump(mode="json") for table in table_records],
        "requested_pages": sorted(requested),
        "requested_table_ids": sorted(requested_tables),
        "missing_pages": sorted(requested - {page.page_number for page in page_records}),
        "missing_table_ids": sorted(
            requested_tables - {table.table_id for table in table_records}
        ),
    }


@router.post("/decisions")
def submit_decision(
    request: ReviewDecisionRequest,
    session: SessionDependency,
    _write_permission: WritePermission,
) -> dict[str, str]:
    """Persist approve/edit/reject/reprocess decisions explicitly."""

    record = record_review(
        repository=ExtractionReviewRepository(session),
        extraction_id=request.extraction_id,
        field_path=request.field_path,
        status=request.status,
        reviewed_by=request.reviewed_by,
        original_value=request.original_value,
        reviewed_value=request.reviewed_value,
        notes=request.notes,
    )
    return {"review_id": record.review_id, "status": record.status}
