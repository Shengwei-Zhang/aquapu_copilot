"""Bounded, model-backed next-experiment candidate generation."""

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.domain.modeling import ModelCard, PropertyTarget, TrainModelRequest
from backend.domain.recommendations import (
    HistoricalNeighbor,
    PredictedProperty,
    RecommendationCandidate,
    RecommendationRequest,
    RecommendationResponse,
)
from backend.domain.schemas import ExperimentDetail
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.model_repository import ModelRepository
from backend.services.modeling_service import train_property_model
from backend.services.property_features import (
    PRE_EXPERIMENT_NUMERIC_FEATURES,
    data_version,
    experiment_to_flat_record,
    extract_model_records,
)

DISCLAIMER = (
    "This is an unvalidated experiment hypothesis and requires chemist review "
    "and laboratory verification."
)

HARD_BOUNDS: dict[str, tuple[float, float]] = {
    "nco_oh_ratio": (0.8, 2.2),
    "prepolymer_temperature_c": (40, 120),
    "prepolymer_time_min": (20, 360),
    "neutralization_degree_pct": (40, 120),
    "dispersion_temperature_c": (10, 60),
    "dispersion_speed_rpm": (200, 6000),
    "chain_extension_temperature_c": (10, 80),
    "chain_extension_time_min": (5, 240),
    "coat_weight_g_m2": (5, 200),
    "drying_temperature_c": (20, 150),
    "drying_time_min": (0.5, 30),
    "activation_temperature_c": (20, 130),
    "bonding_pressure_mpa": (0.05, 2),
    "bonding_time_s": (1, 180),
    "polyol_wt_pct": (10, 70),
    "diisocyanate_wt_pct": (5, 50),
    "internal_emulsifier_wt_pct": (0.5, 12),
    "chain_extender_wt_pct": (0, 15),
    "crosslinker_wt_pct": (0, 10),
}

TARGETS: tuple[PropertyTarget, ...] = (
    "dry_peel_n_15mm",
    "wet_peel_n_15mm",
    "viscosity_mpas",
)


@dataclass(frozen=True)
class LoadedModel:
    """Persisted model and card used for candidate ranking."""

    card: ModelCard
    pipeline: Any


@dataclass(frozen=True)
class RankedCandidate:
    """Internal scored candidate before public candidate IDs are assigned."""

    record: dict[str, Any]
    predictions: dict[str, tuple[float, float]]
    score: float
    ood_score: float
    nearest: list[tuple[float, dict[str, Any]]]
    risks: list[str]


def validate_candidate(
    record: dict[str, Any],
    request: RecommendationRequest,
    ranges: dict[str, tuple[float, float]],
) -> list[str]:
    """Return hard chemistry and operational constraint violations."""

    violations = []
    if record.get("polyol") not in request.approved_polyols:
        violations.append("Polyol is not in the approved list.")
    if record.get("diisocyanate") not in request.approved_diisocyanates:
        violations.append("Diisocyanate is not in the approved list.")
    for feature, (minimum, maximum) in ranges.items():
        value = record.get(feature)
        if isinstance(value, int | float) and not minimum <= float(value) <= maximum:
            violations.append(f"{feature} is outside the approved range.")
    crosslinker = float(record.get("crosslinker_wt_pct") or 0)
    if not request.allow_crosslinker and crosslinker > 1e-9:
        violations.append("Crosslinker is not allowed.")
    solid = _estimated_solid_content(record)
    if solid < request.minimum_solid_content_pct:
        violations.append("Estimated solid content is below the requested minimum.")
    if solid > 95:
        violations.append("Component mass balance leaves insufficient dispersion water.")
    return violations


def _estimated_solid_content(record: dict[str, Any]) -> float:
    return sum(
        float(record.get(feature) or 0)
        for feature in (
            "polyol_wt_pct",
            "diisocyanate_wt_pct",
            "internal_emulsifier_wt_pct",
            "chain_extender_wt_pct",
            "crosslinker_wt_pct",
        )
    )


def _resolved_ranges(
    records: list[dict[str, Any]],
    request: RecommendationRequest,
) -> dict[str, tuple[float, float]]:
    requested = {item.feature: (item.minimum, item.maximum) for item in request.variable_ranges}
    unsupported = set(requested) - set(HARD_BOUNDS)
    if unsupported:
        msg = f"Unsupported recommendation variables: {', '.join(sorted(unsupported))}."
        raise ValueError(msg)

    resolved = {}
    for feature, hard_range in HARD_BOUNDS.items():
        values = [
            float(record[feature])
            for record in records
            if isinstance(record.get(feature), int | float)
            and math.isfinite(float(record[feature]))
        ]
        observed = (min(values), max(values)) if values else hard_range
        desired = requested.get(feature, observed)
        minimum = max(hard_range[0], desired[0])
        maximum = min(hard_range[1], desired[1])
        if minimum > maximum:
            msg = f"Approved range for {feature} does not overlap safe bounds."
            raise ValueError(msg)
        resolved[feature] = (minimum, maximum)
    if not request.allow_crosslinker:
        resolved["crosslinker_wt_pct"] = (0.0, 0.0)
    return resolved


def _ensure_models(
    details: list[ExperimentDetail],
    model_repository: ModelRepository,
    artifact_dir: Path,
) -> dict[str, LoadedModel]:
    loaded: dict[str, LoadedModel] = {}
    for target in TARGETS:
        model_records, _, _ = extract_model_records(details, target, "pre_experiment")
        expected_data_version = data_version(model_records, target)
        card = model_repository.latest_for_target(target)
        if (
            card is None
            or not Path(card.artifact_path).exists()
            or card.data_version != expected_data_version
        ):
            card, pipeline = train_property_model(
                details,
                TrainModelRequest(target=target, model_scope="pre_experiment"),
                artifact_dir,
            )
            model_repository.save(card)
        else:
            artifact = joblib.load(card.artifact_path)
            pipeline = artifact["pipeline"]
        loaded[target] = LoadedModel(card=card, pipeline=pipeline)
    return loaded


def _generate_records(
    historical: list[dict[str, Any]],
    request: RecommendationRequest,
    ranges: dict[str, tuple[float, float]],
) -> list[dict[str, Any]]:
    eligible = [
        record
        for record in historical
        if record.get("polyol") in request.approved_polyols
        and record.get("diisocyanate") in request.approved_diisocyanates
    ]
    if not eligible:
        msg = "No historical experiments use the selected approved raw materials."
        raise ValueError(msg)

    rng = random.Random(request.random_seed)
    candidates: list[dict[str, Any]] = []
    fingerprints: set[tuple[Any, ...]] = set()
    attempts = request.candidate_pool_size * 4
    while len(candidates) < request.candidate_pool_size and attempts > 0:
        attempts -= 1
        seed = rng.choice(eligible)
        candidate = dict(seed)
        candidate["experiment_id"] = "candidate"
        candidate["substrate_pair"] = f"{request.substrate_a} / {request.substrate_b}"
        for feature in PRE_EXPERIMENT_NUMERIC_FEATURES:
            minimum, maximum = ranges[feature]
            seed_value = seed.get(feature)
            center = (
                float(seed_value)
                if isinstance(seed_value, int | float)
                else (minimum + maximum) / 2
            )
            spread = (maximum - minimum) * 0.12
            sampled = center if spread <= 1e-12 else rng.gauss(center, spread)
            candidate[feature] = min(max(sampled, minimum), maximum)
        if not request.allow_crosslinker:
            candidate["crosslinker_wt_pct"] = 0.0
        if validate_candidate(candidate, request, ranges):
            continue
        fingerprint = (
            candidate["polyol"],
            candidate["diisocyanate"],
            *(round(float(candidate[feature]), 2) for feature in ranges),
        )
        if fingerprint in fingerprints:
            continue
        fingerprints.add(fingerprint)
        candidates.append(candidate)
    return candidates


def _prediction_uncertainty(
    loaded: LoadedModel,
    frame: Any,
    predictions: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    preprocessor = loaded.pipeline.named_steps["preprocessor"]
    estimator = loaded.pipeline.named_steps["estimator"]
    trees = getattr(estimator, "estimators_", None)
    if trees is not None:
        transformed = preprocessor.transform(frame)
        tree_predictions = np.asarray(
            [tree.predict(transformed) for tree in trees],
            dtype=float,
        )
        return np.std(tree_predictions, axis=0)
    selected_metric = next(
        metric
        for metric in loaded.card.metrics
        if metric.algorithm == loaded.card.selected_algorithm
    )
    return np.full(len(predictions), selected_metric.cv_mae_mean, dtype=float)


def _predict_candidates(
    records: list[dict[str, Any]],
    models: dict[str, LoadedModel],
) -> dict[str, list[tuple[float, float]]]:
    results: dict[str, list[tuple[float, float]]] = {}
    for target, loaded in models.items():
        frame = pd.DataFrame(
            [
                {feature: record.get(feature) for feature in loaded.card.feature_names}
                for record in records
            ]
        )
        predicted = np.maximum(
            np.asarray(loaded.pipeline.predict(frame), dtype=float),
            0,
        )
        uncertainty = _prediction_uncertainty(loaded, frame, predicted)
        results[target] = [
            (float(value), max(0.0, float(error)))
            for value, error in zip(predicted, uncertainty, strict=True)
        ]
    return results


def _distance(
    left: dict[str, Any],
    right: dict[str, Any],
    scales: dict[str, float],
) -> float:
    shared = [
        feature
        for feature in PRE_EXPERIMENT_NUMERIC_FEATURES
        if feature in scales
        and isinstance(left.get(feature), int | float)
        and isinstance(right.get(feature), int | float)
    ]
    numeric = (
        math.sqrt(
            sum(
                ((float(left[feature]) - float(right[feature])) / scales[feature]) ** 2
                for feature in shared
            )
            / len(shared)
        )
        if shared
        else 5.0
    )
    categorical = sum(
        0.35
        for feature in ("formulation_family", "substrate_pair", "polyol", "diisocyanate")
        if left.get(feature) and right.get(feature) and left[feature] != right[feature]
    )
    return numeric + categorical


def _scales(records: list[dict[str, Any]]) -> dict[str, float]:
    scales = {}
    for feature in PRE_EXPERIMENT_NUMERIC_FEATURES:
        values = [
            float(record[feature])
            for record in records
            if isinstance(record.get(feature), int | float)
        ]
        standard_deviation = float(np.std(values)) if values else 0.0
        if standard_deviation > 1e-12:
            scales[feature] = standard_deviation
    return scales


def _target_score(
    predictions: dict[str, tuple[float, float]],
    solid: float,
    request: RecommendationRequest,
    ood_score: float,
) -> float:
    dry, dry_uncertainty = predictions["dry_peel_n_15mm"]
    wet, wet_uncertainty = predictions["wet_peel_n_15mm"]
    viscosity, viscosity_uncertainty = predictions["viscosity_mpas"]
    dry_score = min(dry / max(request.minimum_dry_peel_n_15mm, 1e-6), 1.5)
    wet_score = min(wet / max(request.minimum_wet_peel_n_15mm, 1e-6), 1.5)
    if request.viscosity_min_mpas <= viscosity <= request.viscosity_max_mpas:
        viscosity_score = 1.0
    else:
        distance = min(
            abs(viscosity - request.viscosity_min_mpas),
            abs(viscosity - request.viscosity_max_mpas),
        )
        viscosity_score = max(
            0.0,
            1 - distance / max(request.viscosity_max_mpas, 1),
        )
    uncertainty_penalty = (
        dry_uncertainty / max(request.minimum_dry_peel_n_15mm, 1)
        + wet_uncertainty / max(request.minimum_wet_peel_n_15mm, 1)
        + viscosity_uncertainty / max(request.viscosity_max_mpas - request.viscosity_min_mpas, 1)
    ) / 3
    solid_score = min(solid / max(request.minimum_solid_content_pct, 1), 1.2)
    return (
        0.3 * dry_score
        + 0.3 * wet_score
        + 0.2 * viscosity_score
        + 0.1 * solid_score
        - 0.15 * uncertainty_penalty
        - 0.2 * ood_score
    )


def _risk_flags(
    predictions: dict[str, tuple[float, float]],
    ood_score: float,
    request: RecommendationRequest,
    models: dict[str, LoadedModel],
) -> list[str]:
    flags = []
    dry = predictions["dry_peel_n_15mm"][0]
    wet = predictions["wet_peel_n_15mm"][0]
    viscosity = predictions["viscosity_mpas"][0]
    if dry < request.minimum_dry_peel_n_15mm:
        flags.append("Predicted dry peel is below the requested minimum.")
    if wet < request.minimum_wet_peel_n_15mm:
        flags.append("Predicted wet peel is below the requested minimum.")
    if not request.viscosity_min_mpas <= viscosity <= request.viscosity_max_mpas:
        flags.append("Predicted viscosity is outside the requested window.")
    if ood_score > 0.45:
        flags.append("Candidate is distant from historical experiments.")
    for target, loaded in models.items():
        if not loaded.card.baseline_outperformed:
            flags.append(f"{target} model did not outperform its median baseline.")
    return flags or ["No automated threshold flags; laboratory uncertainty remains."]


def _select_diverse(
    ranked: list[RankedCandidate],
    scales: dict[str, float],
    limit: int = 3,
) -> list[RankedCandidate]:
    selected: list[RankedCandidate] = []
    for candidate in ranked:
        if all(
            _distance(candidate.record, existing.record, scales) >= 0.18 for existing in selected
        ):
            selected.append(candidate)
        if len(selected) == limit:
            break
    if len(selected) < limit:
        for candidate in ranked:
            if candidate not in selected:
                selected.append(candidate)
            if len(selected) == limit:
                break
    return selected


def generate_recommendations(
    experiment_repository: ExperimentRepository,
    model_repository: ModelRepository,
    request: RecommendationRequest,
    artifact_dir: Path,
) -> RecommendationResponse:
    """Generate three bounded, diverse, evidence-linked experiment hypotheses."""

    details = experiment_repository.all_details(source_type="synthetic")
    if not details:
        raise ValueError("No synthetic demonstration experiments are available.")
    historical = [experiment_to_flat_record(detail) for detail in details]
    ranges = _resolved_ranges(historical, request)
    records = _generate_records(historical, request, ranges)
    if len(records) < 3:
        msg = "The approved constraints produced fewer than three valid candidates."
        raise ValueError(msg)

    models = _ensure_models(details, model_repository, artifact_dir)
    predictions_by_target = _predict_candidates(records, models)
    scales = _scales(historical)
    ranked: list[RankedCandidate] = []
    for index, record in enumerate(records):
        nearest = sorted(
            ((_distance(record, item, scales), item) for item in historical),
            key=lambda item: item[0],
        )[:3]
        nearest_distance = nearest[0][0]
        ood_score = min(max(nearest_distance / (1 + nearest_distance), 0.0), 1.0)
        predictions: dict[str, tuple[float, float]] = {
            target: predictions_by_target[target][index] for target in TARGETS
        }
        solid = _estimated_solid_content(record)
        ranked.append(
            RankedCandidate(
                record=record,
                predictions=predictions,
                score=_target_score(predictions, solid, request, ood_score),
                ood_score=ood_score,
                nearest=nearest,
                risks=_risk_flags(predictions, ood_score, request, models),
            )
        )
    ranked.sort(key=lambda candidate: candidate.score, reverse=True)
    selected = _select_diverse(ranked, scales)

    public_candidates = []
    for position, candidate in enumerate(selected, start=1):
        record = candidate.record
        nearest_items = [
            HistoricalNeighbor(
                experiment_id=str(neighbor["experiment_id"]),
                similarity_score=round(1 / (1 + distance), 6),
                dry_peel_n_15mm=neighbor.get("dry_peel_n_15mm"),
                wet_peel_n_15mm=neighbor.get("wet_peel_n_15mm"),
                viscosity_mpas=neighbor.get("viscosity_mpas"),
            )
            for distance, neighbor in candidate.nearest
        ]

        def predicted(
            target: str,
            candidate_predictions: dict[str, tuple[float, float]],
        ) -> PredictedProperty:
            value, uncertainty = candidate_predictions[target]
            return PredictedProperty(
                value=round(value, 4),
                uncertainty=round(uncertainty, 4),
                model_id=models[target].card.model_id,
            )

        public_candidates.append(
            RecommendationCandidate(
                candidate_id=f"CAND-{position:03d}",
                substrate_pair=f"{request.substrate_a} / {request.substrate_b}",
                formulation_variables={
                    "formulation_family": str(record.get("formulation_family") or ""),
                    "polyol": str(record["polyol"]),
                    "diisocyanate": str(record["diisocyanate"]),
                    "polyol_wt_pct": round(float(record["polyol_wt_pct"]), 3),
                    "diisocyanate_wt_pct": round(
                        float(record["diisocyanate_wt_pct"]),
                        3,
                    ),
                    "internal_emulsifier_wt_pct": round(
                        float(record["internal_emulsifier_wt_pct"]),
                        3,
                    ),
                    "chain_extender_wt_pct": round(
                        float(record["chain_extender_wt_pct"]),
                        3,
                    ),
                    "crosslinker_wt_pct": round(
                        float(record["crosslinker_wt_pct"]),
                        3,
                    ),
                    "water_wt_pct": round(100 - _estimated_solid_content(record), 3),
                },
                process_variables={
                    feature: round(float(record[feature]), 3)
                    for feature in (
                        "nco_oh_ratio",
                        "neutralization_degree_pct",
                        "prepolymer_temperature_c",
                        "prepolymer_time_min",
                        "dispersion_temperature_c",
                        "dispersion_speed_rpm",
                        "chain_extension_temperature_c",
                        "chain_extension_time_min",
                        "coat_weight_g_m2",
                        "drying_temperature_c",
                        "drying_time_min",
                        "activation_temperature_c",
                        "bonding_pressure_mpa",
                        "bonding_time_s",
                    )
                },
                estimated_solid_content_pct=round(
                    _estimated_solid_content(record),
                    3,
                ),
                predicted_dry_peel=predicted(
                    "dry_peel_n_15mm",
                    candidate.predictions,
                ),
                predicted_wet_peel=predicted(
                    "wet_peel_n_15mm",
                    candidate.predictions,
                ),
                predicted_viscosity=predicted(
                    "viscosity_mpas",
                    candidate.predictions,
                ),
                combined_score=round(candidate.score, 6),
                out_of_distribution_score=round(candidate.ood_score, 6),
                nearest_historical_experiments=nearest_items,
                main_evidence=[
                    (
                        "Nearest structured experiments: "
                        + ", ".join(item.experiment_id for item in nearest_items)
                    ),
                    (
                        "Predictions use pre-experiment models trained on "
                        f"{models['dry_peel_n_15mm'].card.sample_count} synthetic rows."
                    ),
                ],
                major_assumptions=[
                    "Input component percentages are treated as parts of a 100-part batch.",
                    "Process variables are assumed independently controllable.",
                    "Model associations are not evidence of chemical causation.",
                ],
                risk_flags=candidate.risks,
                recommended_validation_tests=[
                    "Confirm mass balance and NCO/OH calculation before synthesis.",
                    "Measure solid content, pH, and viscosity before coating.",
                    "Run replicated dry and wet peel tests on the target substrate pair.",
                    "Record failure mode and compare against the nearest experiments.",
                ],
            )
        )
    return RecommendationResponse(
        training_data_source="synthetic_demo",
        historical_experiment_count=len(historical),
        generated_candidates=request.candidate_pool_size,
        valid_candidates=len(records),
        selected_candidates=public_candidates,
        model_ids={target: loaded.card.model_id for target, loaded in models.items()},
        search_method=(
            "Deterministic bounded Gaussian sampling around approved historical "
            "experiments, hard-constraint filtering, model ranking, OOD penalty, "
            "near-duplicate removal, and diversity selection."
        ),
        disclaimer=DISCLAIMER,
    )
