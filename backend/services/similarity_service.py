"""Interpretable nearest-experiment retrieval."""

import math
import statistics
from dataclasses import dataclass

from backend.domain.schemas import (
    ExperimentDetail,
    SimilarExperiment,
    SimilarExperimentsResponse,
)
from backend.repositories.experiment_repository import ExperimentRepository

NUMERIC_FEATURES = (
    "nco_oh_ratio",
    "neutralization_degree_pct",
    "prepolymer_temperature_c",
    "dispersion_speed_rpm",
    "drying_temperature_c",
    "activation_temperature_c",
    "bonding_pressure_mpa",
    "solid_content_pct",
    "polyol_wt_pct",
    "diisocyanate_wt_pct",
    "internal_emulsifier_wt_pct",
    "chain_extender_wt_pct",
    "water_wt_pct",
)
CATEGORY_PENALTY = 0.35


@dataclass(frozen=True)
class SimilarityVector:
    """Numeric and categorical representation used only for retrieval."""

    experiment_id: str
    numeric: dict[str, float]
    categorical: dict[str, str]


def find_similar_experiments(
    repository: ExperimentRepository,
    experiment_id: str,
    *,
    limit: int = 5,
) -> SimilarExperimentsResponse | None:
    """Rank experiments using standardized formulation and process distances."""

    details = repository.all_details()
    vectors = [_vectorize(detail) for detail in details]
    query = next((item for item in vectors if item.experiment_id == experiment_id), None)
    if query is None:
        return None

    scales = _feature_scales(vectors)
    ranked: list[tuple[float, int, list[str], list[str], str]] = []
    for candidate in vectors:
        if candidate.experiment_id == experiment_id:
            continue
        shared = [
            feature
            for feature in scales
            if feature in query.numeric and feature in candidate.numeric
        ]
        if shared:
            numeric_distance = math.sqrt(
                sum(
                    ((query.numeric[feature] - candidate.numeric[feature]) / scales[feature]) ** 2
                    for feature in shared
                )
                / len(shared)
            )
        else:
            numeric_distance = 10.0

        matching: list[str] = []
        differing: list[str] = []
        for category, query_value in query.categorical.items():
            candidate_value = candidate.categorical.get(category)
            if candidate_value is None:
                continue
            if candidate_value == query_value:
                matching.append(category)
            else:
                differing.append(category)
        missing_feature_penalty = (
            (len(scales) - len(shared)) / len(scales) * 0.25 if scales else 0.0
        )
        distance = numeric_distance + len(differing) * CATEGORY_PENALTY + missing_feature_penalty
        ranked.append(
            (
                distance,
                len(shared),
                matching,
                differing,
                candidate.experiment_id,
            )
        )

    items: list[SimilarExperiment] = []
    for distance, shared_count, matching, differing, candidate_id in sorted(ranked)[:limit]:
        summary = repository.summary(candidate_id)
        if summary is None:
            continue
        items.append(
            SimilarExperiment(
                experiment=summary,
                similarity_score=round(1 / (1 + distance), 6),
                distance=round(distance, 6),
                shared_numeric_features=shared_count,
                matching_categories=matching,
                differing_categories=differing,
            )
        )
    return SimilarExperimentsResponse(
        query_experiment_id=experiment_id,
        feature_basis=list(scales),
        items=items,
    )


def _vectorize(detail: ExperimentDetail) -> SimilarityVector:
    process = detail.process_conditions
    results = detail.characterization_results
    numeric: dict[str, float] = {}

    process_fields = (
        "nco_oh_ratio",
        "neutralization_degree_pct",
        "prepolymer_temperature_c",
        "dispersion_speed_rpm",
        "drying_temperature_c",
        "activation_temperature_c",
        "bonding_pressure_mpa",
    )
    if process:
        for field in process_fields:
            value = getattr(process, field)
            if value is not None:
                numeric[field] = value
    if results and results.solid_content_pct is not None:
        numeric["solid_content_pct"] = results.solid_content_pct

    component_names: dict[str, str] = {}
    for component in detail.components:
        component_names[component.component_role] = component.component_name
        if component.wt_pct_total is not None:
            feature_name = f"{component.component_role}_wt_pct"
            if feature_name in NUMERIC_FEATURES:
                numeric[feature_name] = component.wt_pct_total

    categorical = {
        key: value
        for key, value in {
            "formulation_family": detail.formulation_family,
            "substrate_pair": (
                f"{detail.substrate_a}|{detail.substrate_b}"
                if detail.substrate_a and detail.substrate_b
                else None
            ),
            "polyol": component_names.get("polyol"),
            "diisocyanate": component_names.get("diisocyanate"),
        }.items()
        if value
    }
    return SimilarityVector(
        experiment_id=detail.experiment_id,
        numeric=numeric,
        categorical=categorical,
    )


def _feature_scales(vectors: list[SimilarityVector]) -> dict[str, float]:
    scales: dict[str, float] = {}
    for feature in NUMERIC_FEATURES:
        values = [vector.numeric[feature] for vector in vectors if feature in vector.numeric]
        if len(values) < 2:
            continue
        scale = statistics.pstdev(values)
        if scale > 1e-12:
            scales[feature] = scale
    return scales
