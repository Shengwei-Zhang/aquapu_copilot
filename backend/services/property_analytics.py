"""Transparent descriptive analysis for experimental properties."""

import math
import statistics
from collections import defaultdict
from typing import Any

from scipy.stats import spearmanr

from backend.domain.modeling import (
    CorrelationResult,
    DescriptiveStatistics,
    GroupComparison,
    ModelDataSource,
    PropertyAnalyticsResponse,
    PropertyTarget,
)
from backend.domain.schemas import ExperimentDetail
from backend.services.property_features import (
    ANALYTICS_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    experiment_to_flat_record,
)

SYNTHETIC_WARNING = (
    "Results are exploratory and are derived from synthetic demonstration data; "
    "they are not validated industrial recommendations."
)


def _finite_values(values: list[Any]) -> list[float]:
    return [
        float(value)
        for value in values
        if isinstance(value, int | float) and math.isfinite(float(value))
    ]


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


def analyze_property(
    details: list[ExperimentDetail],
    target: PropertyTarget,
    group_by: str = "formulation_family",
    *,
    data_source: ModelDataSource = "synthetic",
) -> PropertyAnalyticsResponse:
    """Compute missingness, descriptive summaries, groups, and Spearman values."""

    if group_by not in CATEGORICAL_FEATURES:
        msg = f"Unsupported grouping field: {group_by}"
        raise ValueError(msg)

    records = [experiment_to_flat_record(detail) for detail in details]
    target_values = _finite_values([record.get(target) for record in records])
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        value = record.get(target)
        if isinstance(value, int | float) and math.isfinite(float(value)):
            grouped[str(record.get(group_by) or "Unknown")].append(float(value))

    comparisons = []
    for group, values in sorted(grouped.items()):
        summary = _statistics(values)
        comparisons.append(
            GroupComparison(
                group=group,
                count=summary.count,
                mean=summary.mean,
                median=summary.median,
                standard_deviation=summary.standard_deviation,
            )
        )

    correlations: list[CorrelationResult] = []
    for feature in ANALYTICS_NUMERIC_FEATURES:
        if feature == target:
            continue
        pairs = [
            (float(record[feature]), float(record[target]))
            for record in records
            if isinstance(record.get(feature), int | float)
            and isinstance(record.get(target), int | float)
            and math.isfinite(float(record[feature]))
            and math.isfinite(float(record[target]))
        ]
        if len(pairs) < 3:
            continue
        feature_values, paired_targets = zip(*pairs, strict=True)
        coefficient = float(spearmanr(feature_values, paired_targets).statistic)
        if math.isfinite(coefficient):
            correlations.append(
                CorrelationResult(
                    feature=feature,
                    coefficient=coefficient,
                    sample_count=len(pairs),
                )
            )
    correlations.sort(key=lambda item: abs(item.coefficient), reverse=True)

    total = len(records)
    available = len(target_values)
    return PropertyAnalyticsResponse(
        target=target,
        data_source=data_source,
        total_experiments=total,
        available_count=available,
        missing_count=total - available,
        coverage_pct=round((available / total * 100) if total else 0.0, 2),
        statistics=_statistics(target_values),
        grouped_by=group_by,
        grouped_comparisons=comparisons,
        correlations=correlations,
        synthetic_data_warning=SYNTHETIC_WARNING if data_source == "synthetic" else "",
    )
