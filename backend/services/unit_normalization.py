"""Deterministic normalization for supported experiment units."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizedMeasurement:
    """A converted numeric value and its canonical unit."""

    value: float
    canonical_unit: str
    converted: bool


@dataclass(frozen=True)
class LiteratureNormalizedMeasurement:
    """Lossless literature conversion retaining raw units and test width."""

    raw_value: float
    raw_unit: str
    normalized_value: float | None
    normalized_unit: str | None
    sample_width_mm: float | None = None
    warning: str | None = None


UNIT_RULES: dict[str, dict[str, tuple[float, str]]] = {
    "viscosity_mpas": {
        "mpa·s": (1.0, "mPa·s"),
        "mpa.s": (1.0, "mPa·s"),
        "mpas": (1.0, "mPa·s"),
        "cp": (1.0, "mPa·s"),
        "cps": (1.0, "mPa·s"),
        "pa·s": (1000.0, "mPa·s"),
        "pa.s": (1000.0, "mPa·s"),
        "pas": (1000.0, "mPa·s"),
    },
    "peel_n_15mm": {
        "n/15mm": (1.0, "N/15mm"),
        "n/1.5cm": (1.0, "N/15mm"),
        "n/cm": (1.5, "N/15mm"),
        "n/mm": (15.0, "N/15mm"),
    },
    "mass_g": {
        "g": (1.0, "g"),
        "gram": (1.0, "g"),
        "grams": (1.0, "g"),
        "kg": (1000.0, "g"),
        "mg": (0.001, "g"),
    },
}

LITERATURE_UNIT_RULES: dict[str, dict[str, tuple[float, float, str]]] = {
    "mass": {
        "g": (1.0, 0.0, "g"),
        "mg": (0.001, 0.0, "g"),
        "kg": (1000.0, 0.0, "g"),
    },
    "mass_fraction": {
        "wt%": (1.0, 0.0, "wt%"),
        "%": (1.0, 0.0, "wt%"),
        "phr": (1.0, 0.0, "phr"),
    },
    "temperature": {
        "°c": (1.0, 0.0, "°C"),
        "℃": (1.0, 0.0, "°C"),
        "c": (1.0, 0.0, "°C"),
        "k": (1.0, -273.15, "°C"),
    },
    "time": {
        "s": (1.0, 0.0, "s"),
        "sec": (1.0, 0.0, "s"),
        "min": (60.0, 0.0, "s"),
        "h": (3600.0, 0.0, "s"),
        "hr": (3600.0, 0.0, "s"),
    },
    "viscosity": {
        "mpa·s": (1.0, 0.0, "mPa·s"),
        "mpa.s": (1.0, 0.0, "mPa·s"),
        "mpas": (1.0, 0.0, "mPa·s"),
        "cp": (1.0, 0.0, "mPa·s"),
        "pa·s": (1000.0, 0.0, "mPa·s"),
        "pa.s": (1000.0, 0.0, "mPa·s"),
    },
    "strength": {
        "mpa": (1.0, 0.0, "MPa"),
        "kpa": (0.001, 0.0, "MPa"),
    },
    "particle_size": {
        "nm": (1.0, 0.0, "nm"),
        "μm": (1000.0, 0.0, "nm"),
        "µm": (1000.0, 0.0, "nm"),
        "um": (1000.0, 0.0, "nm"),
    },
    "solid_content": {
        "%": (1.0, 0.0, "%"),
        "wt%": (1.0, 0.0, "%"),
    },
}

PEEL_UNIT = re.compile(r"^n/(\d+(?:\.\d+)?)mm$", re.IGNORECASE)


def normalize_unit(value: float, unit: str, measurement_type: str) -> NormalizedMeasurement:
    """Convert a supported value without guessing unknown or missing units."""

    normalized_unit = unit.strip().lower().replace(" ", "")
    rules = UNIT_RULES.get(measurement_type, {})
    if normalized_unit not in rules:
        raise ValueError(f"Unsupported unit '{unit}' for {measurement_type}.")
    factor, canonical_unit = rules[normalized_unit]
    return NormalizedMeasurement(
        value=value * factor,
        canonical_unit=canonical_unit,
        converted=factor != 1.0 or unit != canonical_unit,
    )


def normalize_literature_unit(
    value: float,
    unit: str,
    measurement_type: str,
) -> LiteratureNormalizedMeasurement:
    """Normalize supported literature units without guessing missing context."""

    normalized_unit = unit.strip().lower().replace(" ", "")
    if measurement_type == "peel":
        if normalized_unit == "n/mm":
            return LiteratureNormalizedMeasurement(
                raw_value=value,
                raw_unit=unit,
                normalized_value=value,
                normalized_unit="N/mm",
                sample_width_mm=None,
            )
        match = PEEL_UNIT.fullmatch(normalized_unit)
        if match:
            sample_width_mm = float(match.group(1))
            return LiteratureNormalizedMeasurement(
                raw_value=value,
                raw_unit=unit,
                normalized_value=value / sample_width_mm,
                normalized_unit="N/mm",
                sample_width_mm=sample_width_mm,
            )
        return _unsupported(value, unit, measurement_type)

    rule = LITERATURE_UNIT_RULES.get(measurement_type, {}).get(normalized_unit)
    if rule is None:
        return _unsupported(value, unit, measurement_type)
    factor, offset, canonical_unit = rule
    return LiteratureNormalizedMeasurement(
        raw_value=value,
        raw_unit=unit,
        normalized_value=value * factor + offset,
        normalized_unit=canonical_unit,
    )


def _unsupported(
    value: float,
    unit: str,
    measurement_type: str,
) -> LiteratureNormalizedMeasurement:
    return LiteratureNormalizedMeasurement(
        raw_value=value,
        raw_unit=unit,
        normalized_value=None,
        normalized_unit=None,
        warning=f"Unsupported or ambiguous unit '{unit}' for {measurement_type}.",
    )
