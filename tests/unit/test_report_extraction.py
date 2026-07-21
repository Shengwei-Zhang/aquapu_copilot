"""Traceable laboratory-report extraction tests."""

from pathlib import Path

from sqlmodel import Session

from backend.core.config import Settings
from backend.domain.report_extraction import (
    ExtractedField,
    ReportExtractionCommitRequest,
)
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.report_extraction import (
    commit_report_extraction,
    preview_report_extraction,
)


def test_deterministic_report_preview_preserves_source_evidence(tmp_path: Path) -> None:
    preview = preview_report_extraction(
        content=(
            b"NCO/OH was 1.45. Viscosity was 1280 mPa\xc2\xb7s at 25 C. "
            b"Dry peel was 5.2 N/15mm. Wet peel was not measured."
        ),
        filename="report.txt",
        settings=Settings(_env_file=None, upload_dir=tmp_path),
        generation_client=None,
    )

    fields = {item.field: item for item in preview.fields}
    assert fields["nco_oh_ratio"].value == 1.45
    assert fields["viscosity_mpas"].source_text
    assert fields["wet_peel_n_15mm"].status == "missing"


def test_reviewed_report_fields_are_persisted_with_provenance(
    db_session: Session,
) -> None:
    repository = ExperimentRepository(db_session)
    result = commit_report_extraction(
        ReportExtractionCommitRequest(
            filename="lab-report.txt",
            fields=[
                ExtractedField(
                    field="experiment_id",
                    value="REAL-001",
                    source_text="Experiment REAL-001",
                    confidence=1.0,
                ),
                ExtractedField(
                    field="viscosity_mpas",
                    value=1.2,
                    unit="Pa.s",
                    source_text="Viscosity 1.2 Pa.s",
                    confidence=0.95,
                ),
            ],
        ),
        repository=repository,
        reviewer="chemist",
    )

    assert result.inserted is True
    detail = repository.get("REAL-001")
    assert detail is not None
    assert detail.characterization_results is not None
    assert detail.characterization_results.viscosity_mpas == 1200
