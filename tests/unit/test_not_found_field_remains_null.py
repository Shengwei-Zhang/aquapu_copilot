"""Missing values must remain explicit nulls."""

import pytest
from pydantic import ValidationError

from backend.domain.extraction_schemas import ExtractedField, ExtractionStatus


def test_not_found_field_remains_null() -> None:
    field = ExtractedField.not_found("deepseek_metadata")
    assert field.raw_value is None
    assert field.normalized_value is None
    with pytest.raises(ValidationError):
        ExtractedField(
            raw_value="guessed",
            status=ExtractionStatus.NOT_FOUND,
            extraction_method="deepseek_metadata",
        )
