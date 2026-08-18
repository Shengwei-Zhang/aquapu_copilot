"""Decimal unit conversion helpers for Stage 3C."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any


@dataclass(frozen=True, slots=True)
class UnitConversionResult:
    ok: bool
    normalized_value: Decimal | None
    normalized_unit: str | None
    rule_version: str
    warnings: list[str] = field(default_factory=list)
    identity: bool = False


_TEMP_C = {"c", "°c", "degc", "celsius"}
_TEMP_K = {"k", "kelvin"}
_TIME_S = {"s", "sec", "second", "seconds"}
_TIME_MIN = {"min", "mins", "minute", "minutes"}
_TIME_H = {"h", "hr", "hrs", "hour", "hours"}
_MASS_G = {"g", "gram", "grams"}
_MASS_KG = {"kg", "kilogram", "kilograms"}
_MASS_MG = {"mg", "milligram", "milligrams"}
_PERCENT = {"%", "percent", "pct"}
_MASS_PERCENT = {"wt%", "wt %", "mass%", "mass %", "weight%", "weight %"}
_MOLAR_PERCENT = {"mol%", "mol %", "mole%", "mole %"}
_FRACTION = {"fraction", "1", "ratio_fraction"}
_MOLAR_IDENTITY = {
    "mol",
    "mole",
    "moles",
    "mole ratio",
    "molar ratio",
    "mol ratio",
    "eq",
    "equivalent",
    "equivalents",
}


def _dec(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value).strip())
    except (InvalidOperation, ValueError, AttributeError):
        return None


def _norm_unit(unit: str | None) -> str:
    return " ".join((unit or "").strip().casefold().replace("％", "%").split())


def convert_unit(
    *,
    raw_value: Any,
    raw_unit: str | None,
    target_unit: str | None,
) -> UnitConversionResult:
    """Convert raw_value/unit to target_unit using Decimal arithmetic."""

    value = _dec(raw_value)
    src = _norm_unit(raw_unit)
    tgt = _norm_unit(target_unit)
    if value is None:
        return UnitConversionResult(
            ok=False,
            normalized_value=None,
            normalized_unit=target_unit,
            rule_version="unit-convert-v1",
            warnings=["non_numeric_raw_value"],
        )
    if not tgt or not src or src == tgt:
        return UnitConversionResult(
            ok=True,
            normalized_value=value,
            normalized_unit=raw_unit or target_unit,
            rule_version="unit-identity-v1",
            identity=True,
        )

    # Temperature
    if src in _TEMP_C and tgt in _TEMP_K:
        return UnitConversionResult(
            True, value + Decimal("273.15"), "K", "temp-c-k-v1"
        )
    if src in _TEMP_K and tgt in _TEMP_C:
        return UnitConversionResult(
            True, value - Decimal("273.15"), "°C", "temp-c-k-v1"
        )

    # Time → minutes canonical when requested
    if tgt in _TIME_MIN:
        if src in _TIME_MIN:
            return UnitConversionResult(True, value, "min", "time-min-v1", identity=True)
        if src in _TIME_S:
            return UnitConversionResult(True, value / Decimal(60), "min", "time-min-v1")
        if src in _TIME_H:
            return UnitConversionResult(True, value * Decimal(60), "min", "time-min-v1")
    if tgt in _TIME_H:
        if src in _TIME_H:
            return UnitConversionResult(True, value, "h", "time-h-v1", identity=True)
        if src in _TIME_MIN:
            return UnitConversionResult(True, value / Decimal(60), "h", "time-h-v1")
        if src in _TIME_S:
            return UnitConversionResult(True, value / Decimal(3600), "h", "time-h-v1")

    # Mass → g
    if tgt in _MASS_G:
        if src in _MASS_G:
            return UnitConversionResult(True, value, "g", "mass-g-v1", identity=True)
        if src in _MASS_KG:
            return UnitConversionResult(True, value * Decimal(1000), "g", "mass-g-v1")
        if src in _MASS_MG:
            return UnitConversionResult(True, value / Decimal(1000), "g", "mass-g-v1")

    # Generic percent ↔ fraction.  Mass and molar percentages are deliberately
    # separate value-basis families and must never be collapsed into a generic
    # fraction (or into one another) by a unit-only conversion.
    if (tgt in _FRACTION or tgt == "fraction") and src in _PERCENT:
        return UnitConversionResult(
            True, value / Decimal(100), "fraction", "percent-fraction-v1"
        )
    if tgt in _PERCENT and (src in _FRACTION or src in {"", "fraction"}):
        return UnitConversionResult(
            True, value * Decimal(100), "%", "percent-fraction-v1"
        )
    if src in _MASS_PERCENT and tgt in _MASS_PERCENT:
        return UnitConversionResult(
            True, value, raw_unit, "mass-percent-identity-v1", identity=True
        )
    if src in _MOLAR_PERCENT and tgt in _MOLAR_PERCENT:
        return UnitConversionResult(
            True, value, raw_unit, "molar-percent-identity-v1", identity=True
        )

    # Molar identity family
    if src in _MOLAR_IDENTITY and tgt in _MOLAR_IDENTITY:
        return UnitConversionResult(
            ok=True,
            normalized_value=value,
            normalized_unit=raw_unit,
            rule_version="molar-identity-v1",
            identity=True,
            warnings=["molar_unit_family_identity"],
        )

    return UnitConversionResult(
        ok=False,
        normalized_value=None,
        normalized_unit=target_unit,
        rule_version="unit-convert-v1",
        warnings=[f"unsupported_conversion:{src}->{tgt}"],
    )


def decimal_to_number(value: Decimal | None) -> float | None:
    if value is None:
        return None
    return float(value)
