"""Synthetic data generation tests."""

import pytest

from backend.services.demo_data import (
    DEMO_EXPERIMENT_COUNT,
    generate_demo_experiments,
    normalize_demo_measurement,
)


def test_demo_generation_is_deterministic_and_complete() -> None:
    first = generate_demo_experiments()
    second = generate_demo_experiments()

    assert first == second
    assert len(first) == DEMO_EXPERIMENT_COUNT
    assert len({record.experiment_id for record in first}) == DEMO_EXPERIMENT_COUNT
    assert all("Synthetic demonstration record" in record.notes for record in first)


def test_demo_data_contains_controlled_quality_issues() -> None:
    records = generate_demo_experiments()

    assert any(record.wet_peel_value is None for record in records)
    assert any(record.viscosity_unit == "Pa·s" for record in records)
    assert any("potential duplicate" in record.notes for record in records)
    assert any(record.data_quality_status == "warning" for record in records)


def test_controlled_demo_units_are_normalized() -> None:
    assert normalize_demo_measurement(1.25, "Pa·s", "viscosity_mpas") == 1250
    assert normalize_demo_measurement(2.0, "N/cm", "dry_peel_n_15mm") == 3.0

    with pytest.raises(ValueError, match="Unsupported"):
        normalize_demo_measurement(1.0, "unknown", "viscosity_mpas")
