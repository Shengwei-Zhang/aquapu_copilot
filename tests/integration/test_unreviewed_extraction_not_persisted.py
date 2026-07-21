"""Pending review artifacts stay outside the formal experiment tables."""

import json
from pathlib import Path

from sqlmodel import Session, select

from backend.domain.extraction_schemas import (
    ExtractedField,
    LiteratureExperimentExtraction,
)
from backend.domain.models import Experiment
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)
from backend.services.extraction_review_service import stage_experiment_artifact


def test_unreviewed_extraction_not_persisted(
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
    stage_experiment_artifact(
        path,
        [artifact],
        ExtractionReviewRepository(db_session),
    )
    assert db_session.exec(select(Experiment)).all() == []
