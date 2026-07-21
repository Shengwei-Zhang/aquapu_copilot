"""Human approval is persisted explicitly and propagated to fields."""

import json
from pathlib import Path

from sqlmodel import Session

from backend.domain.extraction_schemas import (
    ExtractedField,
    LiteratureExperimentExtraction,
    ReviewStatus,
)
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)
from backend.services.extraction_review_service import (
    record_review,
    stage_experiment_artifact,
)


def test_approved_extraction_persistence(
    db_session: Session,
    tmp_path: Path,
) -> None:
    missing = ExtractedField.not_found("deepseek_experiment")
    artifact = LiteratureExperimentExtraction(
        document_id="DOC",
        source_experiment_id=missing,
        experiment_name=missing,
        formulation_family=missing,
        substrate_a=missing,
        substrate_b=missing,
        prompt_version="p1",
        schema_version="s1",
        model_name="mock",
    )
    path = tmp_path / "merged_experiments.json"
    path.write_text(json.dumps([artifact.model_dump(mode="json")]), encoding="utf-8")
    repository = ExtractionReviewRepository(db_session)
    extraction_id = stage_experiment_artifact(path, [artifact], repository)[0]
    record_review(
        repository=repository,
        extraction_id=extraction_id,
        status=ReviewStatus.APPROVED,
        reviewed_by="chemist",
    )
    records = repository.experiment_records(status="approved")
    assert records[0].reviewed_by == "chemist"
    assert all(
        field.review_status == "approved"
        for field in repository.fields_for_extraction(extraction_id)
    )
