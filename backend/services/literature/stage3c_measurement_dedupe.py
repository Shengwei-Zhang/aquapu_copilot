"""Collapse scalar + plus-minus Measurement duplicates from Stage 3B."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from backend.domain.literature_stage3c import (
    MeasurementUncertaintyAuditRecord,
    UncertaintyMergeDisposition,
)
from backend.domain.unified_extraction_schemas import Measurement
from backend.services.literature.stage3b_measurement_audit import (
    parse_measurement_expression,
)
from backend.services.literature.stage3b_validation import stable_id

_PLUS_MINUS = re.compile(r"±|\+/-")


def _is_plus_minus(raw: object | None) -> bool:
    return isinstance(raw, str) and bool(_PLUS_MINUS.search(raw))


def _central_matches(scalar: float, central: float | None, tol: float = 1e-9) -> bool:
    if central is None:
        return False
    return abs(float(scalar) - float(central)) <= tol


def audit_and_dedupe_measurements(
    *,
    document_id: str,
    measurements: list[Measurement],
) -> tuple[list[Measurement], list[MeasurementUncertaintyAuditRecord]]:
    """Return deduped measurements + audit rows.

    Stage 3B may have both a scalar Measurement and an ``x ± y`` Measurement for
    the same sample/property/method. Keep a single Measurement with the original
    plus-minus expression; never materialize uncertainty as its own Measurement.
    """

    groups: dict[tuple[str, str, str | None], list[Measurement]] = defaultdict(list)
    for item in measurements:
        key = (
            item.sample_id,
            str(item.canonical_property_code or item.property_name),
            item.test_method_id,
        )
        groups[key].append(item)

    kept: list[Measurement] = []
    audits: list[MeasurementUncertaintyAuditRecord] = []

    for (sample_id, prop, method_id), items in groups.items():
        scalars = [
            m
            for m in items
            if isinstance(m.raw_value, (int, float)) and not _is_plus_minus(m.raw_value)
        ]
        plus_minus = [m for m in items if _is_plus_minus(m.raw_value)]
        others = [m for m in items if m not in scalars and m not in plus_minus]

        if len(scalars) == 1 and len(plus_minus) == 1:
            scalar = scalars[0]
            pm = plus_minus[0]
            parsed = parse_measurement_expression(pm.raw_value)
            if _central_matches(float(scalar.raw_value), parsed.central_value):  # type: ignore[arg-type]
                merged = pm.model_copy(
                    update={
                        "uncertainty": parsed.uncertainty
                        if parsed.uncertainty is not None
                        else pm.uncertainty,
                        "statistic": None,
                    }
                )
                kept.append(merged)
                audits.append(
                    MeasurementUncertaintyAuditRecord(
                        audit_id=stable_id("AUD", sample_id, prop, "pm"),
                        document_id=document_id,
                        sample_id=sample_id,
                        canonical_property_code=prop,
                        test_method_id=method_id,
                        scalar_measurement_id=scalar.measurement_id,
                        plus_minus_measurement_id=pm.measurement_id,
                        raw_value_text=str(pm.raw_value),
                        central_value=parsed.central_value,
                        uncertainty=parsed.uncertainty,
                        disposition=UncertaintyMergeDisposition.MERGE_INTO_PLUS_MINUS,
                        kept_measurement_id=pm.measurement_id,
                        dropped_measurement_ids=[scalar.measurement_id],
                        notes="Collapsed scalar duplicate into plus-minus source expression.",
                    )
                )
                kept.extend(others)
                continue
            audits.append(
                MeasurementUncertaintyAuditRecord(
                    audit_id=stable_id("AUD", sample_id, prop, "conflict"),
                    document_id=document_id,
                    sample_id=sample_id,
                    canonical_property_code=prop,
                    test_method_id=method_id,
                    scalar_measurement_id=scalar.measurement_id,
                    plus_minus_measurement_id=pm.measurement_id,
                    raw_value_text=str(pm.raw_value),
                    central_value=parsed.central_value,
                    uncertainty=parsed.uncertainty,
                    disposition=UncertaintyMergeDisposition.CONFLICT,
                    notes="Scalar and plus-minus central values disagree; kept both for audit.",
                )
            )
            kept.extend(items)
            continue

        if len(plus_minus) == 1 and not scalars:
            pm = plus_minus[0]
            parsed = parse_measurement_expression(pm.raw_value)
            kept.append(
                pm.model_copy(
                    update={
                        "uncertainty": parsed.uncertainty
                        if parsed.uncertainty is not None
                        else pm.uncertainty,
                        "statistic": None,
                    }
                )
            )
            audits.append(
                MeasurementUncertaintyAuditRecord(
                    audit_id=stable_id("AUD", sample_id, prop, "single"),
                    document_id=document_id,
                    sample_id=sample_id,
                    canonical_property_code=prop,
                    test_method_id=method_id,
                    plus_minus_measurement_id=pm.measurement_id,
                    raw_value_text=str(pm.raw_value),
                    central_value=parsed.central_value,
                    uncertainty=parsed.uncertainty,
                    disposition=UncertaintyMergeDisposition.KEEP_SINGLE,
                    kept_measurement_id=pm.measurement_id,
                    notes="Single plus-minus measurement retained.",
                )
            )
            kept.extend(others)
            continue

        for item in items:
            audits.append(
                MeasurementUncertaintyAuditRecord(
                    audit_id=stable_id("AUD", item.measurement_id, "keep"),
                    document_id=document_id,
                    sample_id=sample_id,
                    canonical_property_code=prop,
                    test_method_id=method_id,
                    scalar_measurement_id=(
                        item.measurement_id
                        if isinstance(item.raw_value, (int, float))
                        else None
                    ),
                    plus_minus_measurement_id=(
                        item.measurement_id if _is_plus_minus(item.raw_value) else None
                    ),
                    raw_value_text=str(item.raw_value)
                    if item.raw_value is not None
                    else None,
                    disposition=UncertaintyMergeDisposition.KEEP_SINGLE,
                    kept_measurement_id=item.measurement_id,
                    notes="No scalar/plus-minus pair detected.",
                )
            )
            kept.append(item)

    # Guard: never keep a Measurement whose raw_value is only an uncertainty token.
    cleaned: list[Measurement] = []
    for item in kept:
        if isinstance(item.raw_value, str) and item.raw_value.strip().startswith("±"):
            continue
        cleaned.append(item)
    return cleaned, audits


def uncertainty_standalone_ids(measurements: list[Measurement]) -> list[str]:
    """Return measurement IDs that look like standalone uncertainty rows."""

    bad: list[str] = []
    for item in measurements:
        raw = item.raw_value
        if isinstance(raw, str) and raw.strip().startswith("±"):
            bad.append(item.measurement_id)
        if (
            isinstance(raw, (int, float))
            and item.uncertainty is not None
            and item.property_name
            and "uncertainty" in item.property_name.casefold()
        ):
            bad.append(item.measurement_id)
    return bad


def audit_summary(audits: list[MeasurementUncertaintyAuditRecord]) -> dict[str, Any]:
    merged = sum(
        1
        for row in audits
        if row.disposition == UncertaintyMergeDisposition.MERGE_INTO_PLUS_MINUS
    )
    return {
        "audit_rows": len(audits),
        "pairs_merged": merged,
        "conflicts": sum(
            1
            for row in audits
            if row.disposition == UncertaintyMergeDisposition.CONFLICT
        ),
    }
