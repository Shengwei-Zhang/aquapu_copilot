"""Exact page and quote validation."""

from backend.domain.extraction_schemas import ExtractedField, ExtractionStatus
from backend.services.literature.artifacts import PageArtifact
from backend.services.literature.evidence_validation import validate_field_evidence


def test_evidence_quote_validation_rejects_missing_quote() -> None:
    field = ExtractedField(
        raw_value=42,
        normalized_value=42,
        status=ExtractionStatus.EXTRACTED,
        confidence=1,
        source_quote="solid content was 42%",
        page_number=2,
        extraction_method="deepseek_experiment",
    )
    result = validate_field_evidence(
        field,
        pages=[
            PageArtifact(
                document_id="DOC",
                page_number=2,
                text="The viscosity was 42 mPa·s.",
                character_count=29,
            )
        ],
        tables=[],
    )
    assert result.hallucination_suspected
    assert not result.accepted


def test_missing_page_reference_is_not_reported_as_out_of_range() -> None:
    field = ExtractedField(
        raw_value="WPU-1",
        normalized_value=None,
        status=ExtractionStatus.VALIDATION_ERROR,
        confidence=0,
        source_quote=None,
        extraction_method="deepseek_experiment",
    )
    result = validate_field_evidence(
        field,
        pages=[
            PageArtifact(
                document_id="DOC",
                page_number=1,
                pdf_page_index=0,
                text="Sample WPU-1",
                character_count=12,
            )
        ],
        tables=[],
    )

    assert "PDF page reference is missing" in result.warnings
    assert all("outside" not in warning for warning in result.warnings)
