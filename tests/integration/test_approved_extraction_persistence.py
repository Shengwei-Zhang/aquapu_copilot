"""Human approval is persisted explicitly and propagated to fields."""

import json
from pathlib import Path

from sqlmodel import Session

from backend.core.config import Settings
from backend.domain.extraction_schemas import (
    ExtractedField,
    LiteratureExperimentExtraction,
    ReviewStatus,
)
from backend.domain.models import LiteratureExperimentExtractionRecord
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)
from backend.services.extraction_review_service import (
    load_experiment_artifact,
    record_review,
    resolve_experiment_artifact_path,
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


def test_review_artifact_path_rebases_legacy_workstation_data_path(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    deployed = data_dir / "review" / "experiments" / "DOC" / "merged_experiments.json"
    deployed.parent.mkdir(parents=True)
    deployed.write_text("[]", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        data_dir=data_dir,
        experiment_review_dir=data_dir / "review" / "experiments",
    )

    resolved = resolve_experiment_artifact_path(
        "/Users/example/old-project/data/review/experiments/DOC/merged_experiments.json",
        document_id="DOC",
        settings=settings,
    )

    assert resolved == deployed.resolve()


def test_load_experiment_artifact_uses_deployed_data_suffix(
    monkeypatch,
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
    deployed = (
        tmp_path / "data" / "review" / "experiments" / "DOC" / "merged_experiments.json"
    )
    deployed.parent.mkdir(parents=True)
    deployed.write_text(json.dumps([artifact.model_dump(mode="json")]), encoding="utf-8")
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        experiment_review_dir=tmp_path / "data" / "review" / "experiments",
    )
    monkeypatch.setattr(
        "backend.services.extraction_review_service.get_settings",
        lambda: settings,
    )
    record = LiteratureExperimentExtractionRecord(
        extraction_id="LEX-PORTABLE",
        document_id="DOC",
        review_status="pending",
        artifact_path=(
            "/Users/example/old-project/data/review/experiments/DOC/merged_experiments.json"
        ),
        artifact_index=0,
    )

    loaded = load_experiment_artifact(record)

    assert loaded.document_id == "DOC"
