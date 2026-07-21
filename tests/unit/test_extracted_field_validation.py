"""Extraction status invariants."""

import pytest
from pydantic import ValidationError

from backend.domain.extraction_schemas import ExtractedField, ExtractionStatus


def test_extracted_field_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        ExtractedField(
            raw_value="42",
            normalized_value=42,
            status=ExtractionStatus.EXTRACTED,
            confidence=0.99,
            extraction_method="deepseek_experiment",
        )
