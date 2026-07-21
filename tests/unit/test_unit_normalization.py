"""Deterministic unit normalization tests."""

import pytest

from backend.services.unit_normalization import normalize_unit


def test_viscosity_and_peel_units_are_normalized() -> None:
    viscosity = normalize_unit(1.2, "Pa·s", "viscosity_mpas")
    peel = normalize_unit(2.0, "N/cm", "peel_n_15mm")

    assert viscosity.value == 1200
    assert viscosity.canonical_unit == "mPa·s"
    assert peel.value == 3.0
    assert peel.canonical_unit == "N/15mm"


def test_unknown_unit_is_not_guessed() -> None:
    with pytest.raises(ValueError, match="Unsupported unit"):
        normalize_unit(5.0, "rpm", "viscosity_mpas")
