"""Deterministic analytics over active formal Literature V2 Measurements."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from scipy.stats import spearmanr

from backend.domain.modeling import (
    CorrelationResult,
    DescriptiveStatistics,
    FormalMeasurementAnalyticsRow,
    FormalPropertyAnalyticsResponse,
    FormalPropertyGrouping,
    FormalPropertyOption,
    FormalPropertyOptionsResponse,
    GroupComparison,
)
from backend.repositories.literature_release_repository import LiteratureReleaseRepository

_POINT_VALUE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\s*±\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)?\s*$"
)
_UNIT_ALIASES = {
    "degree": "°",
    "degrees": "°",
    "deg": "°",
    "°": "°",
    "percent": "%",
    "%": "%",
    "mpa·s": "mPa·s",
    "mpa.s": "mPa·s",
    "mpa*s": "mPa·s",
}


@dataclass(frozen=True)
class _FormalMeasurement:
    measurement_id: str
    document_id: str
    sample_id: str
    sample_code: str
    test_method_id: str
    field_code: str
    field_label: str
    numeric_value: float | None
    display_unit: str
    raw_value: Any
    raw_unit: str | None
    normalized_value: Any
    normalized_unit: str | None
    value_source: str | None
    evidence_ids: tuple[str, ...]


def formal_property_options(
    repository: LiteratureReleaseRepository,
) -> FormalPropertyOptionsResponse:
    """List numeric formal fields and unit partitions without mixing sources."""

    measurements, active_release_count = _measurements(repository)
    by_field: dict[str, list[_FormalMeasurement]] = defaultdict(list)
    for measurement in measurements:
        by_field[measurement.field_code].append(measurement)

    properties: list[FormalPropertyOption] = []
    for field_code, items in by_field.items():
        numeric = [item for item in items if item.numeric_value is not None]
        labels = Counter(item.field_label for item in items if item.field_label)
        unit_counts = Counter(item.display_unit for item in numeric)
        properties.append(
            FormalPropertyOption(
                field_code=field_code,
                label=labels.most_common(1)[0][0] if labels else field_code,
                total_measurement_count=len(items),
                numeric_measurement_count=len(numeric),
                units=[
                    unit
                    for unit, _ in sorted(
                        unit_counts.items(), key=lambda item: (-item[1], item[0])
                    )
                ],
            )
        )
    properties.sort(
        key=lambda item: (-item.numeric_measurement_count, item.field_code)
    )
    return FormalPropertyOptionsResponse(
        active_release_count=active_release_count,
        total_measurement_count=len(measurements),
        properties=properties,
    )


def analyze_formal_property(
    repository: LiteratureReleaseRepository,
    *,
    field_code: str,
    unit: str | None,
    group_by: FormalPropertyGrouping,
) -> FormalPropertyAnalyticsResponse:
    """Analyze one field using one exact canonical unit partition."""

    measurements, _ = _measurements(repository)
    field_items = [item for item in measurements if item.field_code == field_code]
    if not field_items:
        raise ValueError(f"Formal Measurement field '{field_code}' was not found.")
    numeric_items = [item for item in field_items if item.numeric_value is not None]
    unit_counts = Counter(item.display_unit for item in numeric_items)
    if not unit_counts:
        raise ValueError(f"Formal Measurement field '{field_code}' has no numeric values.")
    selected_unit = unit or sorted(
        unit_counts, key=lambda value: (-unit_counts[value], value)
    )[0]
    if selected_unit not in unit_counts:
        raise ValueError(
            f"Unit '{selected_unit}' is not available for formal field '{field_code}'."
        )
    included = [item for item in numeric_items if item.display_unit == selected_unit]
    values = [float(item.numeric_value) for item in included if item.numeric_value is not None]
    grouped: dict[str, list[float]] = defaultdict(list)
    for item in included:
        if item.numeric_value is not None:
            grouped[_group_label(item, group_by)].append(float(item.numeric_value))
    comparisons = [
        _group_comparison(group, group_values)
        for group, group_values in sorted(grouped.items())
    ]
    label_counts = Counter(item.field_label for item in field_items if item.field_label)
    rows = [
        FormalMeasurementAnalyticsRow(
            measurement_id=item.measurement_id,
            document_id=item.document_id,
            sample_id=item.sample_id,
            sample_code=item.sample_code,
            test_method_id=item.test_method_id,
            field_code=item.field_code,
            numeric_value=float(item.numeric_value),
            display_unit=item.display_unit,
            raw_value=item.raw_value,
            raw_unit=item.raw_unit,
            normalized_value=item.normalized_value,
            normalized_unit=item.normalized_unit,
            value_source=item.value_source or "unavailable",
            evidence_ids=list(item.evidence_ids),
        )
        for item in included
        if item.numeric_value is not None
    ]
    rows.sort(key=lambda item: (item.document_id, item.sample_code, item.measurement_id))
    available = len(included)
    return FormalPropertyAnalyticsResponse(
        field_code=field_code,
        field_label=label_counts.most_common(1)[0][0] if label_counts else field_code,
        selected_unit=selected_unit,
        total_measurement_count=len(field_items),
        available_count=available,
        non_numeric_count=sum(item.numeric_value is None for item in field_items),
        other_unit_count=sum(
            item.numeric_value is not None and item.display_unit != selected_unit
            for item in field_items
        ),
        coverage_pct=round(available / len(field_items) * 100, 2),
        statistics=_statistics(values),
        grouped_by=group_by,
        grouped_comparisons=comparisons,
        correlations=_formal_correlations(measurements, included, field_code, selected_unit),
        measurements=rows,
        disclaimer=(
            "Statistics use active formal release/entity Measurements only. Values are "
            "partitioned by unit; non-numeric, unresolved, and other-unit records are "
            "excluded rather than inferred or converted. Associations are not causal."
        ),
    )


def _measurements(
    repository: LiteratureReleaseRepository,
) -> tuple[list[_FormalMeasurement], int]:
    active_releases = sorted(
        (item for item in repository.list_releases() if item.status == "released"),
        key=lambda item: (item.document_id, item.release_id),
    )
    result: list[_FormalMeasurement] = []
    for release in active_releases:
        entities = repository.entities_for_release(release.release_id)
        sample_codes = {
            entity.entity_id: _sample_code(_json_object(entity.payload_json), entity.entity_id)
            for entity in entities
            if entity.entity_type == "sample"
        }
        for entity in entities:
            if entity.entity_type != "measurement":
                continue
            payload = _json_object(entity.payload_json)
            field_code = str(
                entity.canonical_field_code
                or payload.get("canonical_property_code")
                or "unmapped"
            )
            sample_id = str(entity.sample_id or payload.get("sample_id") or "unlinked")
            test_method_id = str(
                entity.test_method_id or payload.get("test_method_id") or "unlinked"
            )
            value, source = _numeric_value(payload)
            raw_unit = _optional_string(payload.get("raw_unit"))
            normalized_unit = _optional_string(payload.get("normalized_unit"))
            result.append(
                _FormalMeasurement(
                    measurement_id=entity.entity_id,
                    document_id=entity.document_id,
                    sample_id=sample_id,
                    sample_code=sample_codes.get(sample_id, sample_id),
                    test_method_id=test_method_id,
                    field_code=field_code,
                    field_label=str(payload.get("property_name") or field_code),
                    numeric_value=value,
                    display_unit=_canonical_unit(normalized_unit or raw_unit),
                    raw_value=payload.get("raw_value"),
                    raw_unit=raw_unit,
                    normalized_value=payload.get("normalized_value"),
                    normalized_unit=normalized_unit,
                    value_source=source,
                    evidence_ids=tuple(
                        sorted(
                            set(
                                _string_list(payload.get("evidence_ids"))
                                + _json_string_list(entity.evidence_ids_json)
                            )
                        )
                    ),
                )
            )
    result.sort(key=lambda item: (item.document_id, item.measurement_id))
    return result, len(active_releases)


def _numeric_value(payload: dict[str, Any]) -> tuple[float | None, str | None]:
    for key in ("normalized_value", "raw_value"):
        value = payload.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number):
                return number, key
        if isinstance(value, str):
            match = _POINT_VALUE.fullmatch(value)
            if match:
                number = float(match.group(1))
                if math.isfinite(number):
                    return number, f"{key}_point_estimate"
    return None, None


def _canonical_unit(value: str | None) -> str:
    if not value:
        return "unitless"
    cleaned = " ".join(value.split())
    return _UNIT_ALIASES.get(cleaned.casefold(), cleaned)


def _sample_code(payload: dict[str, Any], fallback: str) -> str:
    return str(
        payload.get("sample_code")
        or payload.get("normalized_sample_code")
        or payload.get("source_sample_label")
        or fallback
    )


def _group_label(
    item: _FormalMeasurement,
    group_by: FormalPropertyGrouping,
) -> str:
    if group_by == "document_id":
        return item.document_id
    if group_by == "test_method_id":
        return item.test_method_id
    return f"{item.sample_code} · {item.document_id}"


def _statistics(values: list[float]) -> DescriptiveStatistics:
    if not values:
        return DescriptiveStatistics(
            count=0,
            mean=None,
            standard_deviation=None,
            median=None,
            minimum=None,
            maximum=None,
            q1=None,
            q3=None,
        )
    ordered = sorted(values)
    quartiles = (
        statistics.quantiles(ordered, n=4, method="inclusive")
        if len(ordered) >= 2
        else [ordered[0], ordered[0], ordered[0]]
    )
    return DescriptiveStatistics(
        count=len(ordered),
        mean=statistics.fmean(ordered),
        standard_deviation=statistics.stdev(ordered) if len(ordered) >= 2 else 0.0,
        median=statistics.median(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        q1=quartiles[0],
        q3=quartiles[2],
    )


def _group_comparison(group: str, values: list[float]) -> GroupComparison:
    summary = _statistics(values)
    return GroupComparison(
        group=group,
        count=summary.count,
        mean=summary.mean,
        median=summary.median,
        standard_deviation=summary.standard_deviation,
    )


def _formal_correlations(
    all_measurements: list[_FormalMeasurement],
    target_items: list[_FormalMeasurement],
    target_field: str,
    target_unit: str,
) -> list[CorrelationResult]:
    target_by_sample = _sample_averages(target_items)
    feature_groups: dict[tuple[str, str], list[_FormalMeasurement]] = defaultdict(list)
    for item in all_measurements:
        if item.numeric_value is None:
            continue
        key = (item.field_code, item.display_unit)
        if key == (target_field, target_unit):
            continue
        feature_groups[key].append(item)

    correlations: list[CorrelationResult] = []
    for (field_code, unit), items in feature_groups.items():
        feature_by_sample = _sample_averages(items)
        common = sorted(set(target_by_sample) & set(feature_by_sample))
        if len(common) < 3:
            continue
        coefficient = float(
            spearmanr(
                [feature_by_sample[key] for key in common],
                [target_by_sample[key] for key in common],
            ).statistic
        )
        if math.isfinite(coefficient):
            correlations.append(
                CorrelationResult(
                    feature=f"{field_code} [{unit}]",
                    coefficient=coefficient,
                    sample_count=len(common),
                )
            )
    correlations.sort(key=lambda item: (-abs(item.coefficient), item.feature))
    return correlations


def _sample_averages(items: list[_FormalMeasurement]) -> dict[tuple[str, str], float]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for item in items:
        if item.numeric_value is not None:
            values[(item.document_id, item.sample_id)].append(float(item.numeric_value))
    return {key: statistics.fmean(group) for key, group in values.items()}


def _json_object(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _json_string_list(raw: str) -> list[str]:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    return _string_list(value)


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _optional_string(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None
