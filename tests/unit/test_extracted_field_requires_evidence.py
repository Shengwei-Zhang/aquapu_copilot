"""Confidence never substitutes for source evidence."""

from backend.domain.extraction_schemas import ExtractedField, ExtractionStatus


def test_evidence_is_retained_for_extracted_field() -> None:
    field = ExtractedField(
        raw_value="IPDI",
        normalized_value="isophorone diisocyanate",
        status=ExtractionStatus.EXTRACTED,
        confidence=0.5,
        source_quote="IPDI was added to the reactor.",
        page_number=3,
        extraction_method="deepseek_experiment",
    )
    assert field.source_quote
    assert field.page_number == 3
