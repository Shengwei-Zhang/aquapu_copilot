"""Lossless literature-unit normalization."""

from backend.services.unit_normalization import normalize_literature_unit


def test_peel_width_is_preserved_during_normalization() -> None:
    result = normalize_literature_unit(30, "N/15 mm", "peel")
    assert result.normalized_value == 2
    assert result.normalized_unit == "N/mm"
    assert result.sample_width_mm == 15


def test_unsupported_unit_remains_null() -> None:
    result = normalize_literature_unit(5, "unknown", "viscosity")
    assert result.normalized_value is None
    assert result.warning
