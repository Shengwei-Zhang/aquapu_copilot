"""Leakage-aware feature extraction from normalized experiment records."""

import hashlib
import json
from typing import Any

from backend.domain.modeling import ModelScope, PropertyTarget
from backend.domain.schemas import ExperimentDetail

CATEGORICAL_FEATURES = [
    "formulation_family",
    "substrate_pair",
    "polyol",
    "diisocyanate",
]

PRE_EXPERIMENT_NUMERIC_FEATURES = [
    "nco_oh_ratio",
    "prepolymer_temperature_c",
    "prepolymer_time_min",
    "neutralization_degree_pct",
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
    "polyol_wt_pct",
    "diisocyanate_wt_pct",
    "internal_emulsifier_wt_pct",
    "chain_extender_wt_pct",
    "crosslinker_wt_pct",
]

POST_CHARACTERIZATION_NUMERIC_FEATURES = [
    "solid_content_pct",
    "ph",
    "viscosity_mpas",
    "particle_size_nm",
    "zeta_potential_mv",
    "tg_c",
    "tensile_strength_mpa",
    "elongation_pct",
    "water_absorption_pct",
]

ANALYTICS_NUMERIC_FEATURES = [
    *PRE_EXPERIMENT_NUMERIC_FEATURES,
    *POST_CHARACTERIZATION_NUMERIC_FEATURES,
]


def feature_names_for(
    target: PropertyTarget,
    model_scope: ModelScope,
) -> tuple[list[str], list[str]]:
    """Return categorical and target-safe numeric feature names."""

    numeric = list(PRE_EXPERIMENT_NUMERIC_FEATURES)
    if model_scope == "post_characterization":
        numeric.extend(name for name in POST_CHARACTERIZATION_NUMERIC_FEATURES if name != target)
    return list(CATEGORICAL_FEATURES), numeric


def experiment_to_flat_record(detail: ExperimentDetail) -> dict[str, Any]:
    """Flatten one experiment into stable analysis-ready values."""

    process = detail.process_conditions
    characterization = detail.characterization_results
    components_by_role: dict[str, list[Any]] = {}
    for component in detail.components:
        components_by_role.setdefault(component.component_role, []).append(component)

    def component_name(role: str) -> str | None:
        items = components_by_role.get(role, [])
        return items[0].component_name if items else None

    def component_wt_pct(role: str) -> float | None:
        values = [
            component.wt_pct_total
            for component in components_by_role.get(role, [])
            if component.wt_pct_total is not None
        ]
        return sum(values) if values else None

    record: dict[str, Any] = {
        "experiment_id": detail.experiment_id,
        "formulation_family": detail.formulation_family,
        "substrate_pair": (
            f"{detail.substrate_a} / {detail.substrate_b}"
            if detail.substrate_a and detail.substrate_b
            else None
        ),
        "polyol": component_name("polyol"),
        "diisocyanate": component_name("diisocyanate"),
    }
    for feature in PRE_EXPERIMENT_NUMERIC_FEATURES:
        if feature.endswith("_wt_pct"):
            role = feature.removesuffix("_wt_pct")
            record[feature] = component_wt_pct(role)
        else:
            record[feature] = getattr(process, feature, None) if process else None
    for feature in POST_CHARACTERIZATION_NUMERIC_FEATURES:
        record[feature] = getattr(characterization, feature, None) if characterization else None
    record["dry_peel_n_15mm"] = characterization.dry_peel_n_15mm if characterization else None
    record["wet_peel_n_15mm"] = characterization.wet_peel_n_15mm if characterization else None
    return record


def extract_model_records(
    details: list[ExperimentDetail],
    target: PropertyTarget,
    model_scope: ModelScope,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Return complete-target rows and explicitly separated feature classes."""

    categorical, numeric = feature_names_for(target, model_scope)
    records = [
        experiment_to_flat_record(detail)
        for detail in details
        if detail.characterization_results
        and getattr(detail.characterization_results, target) is not None
    ]
    return records, categorical, numeric


def data_version(records: list[dict[str, Any]], target: PropertyTarget) -> str:
    """Hash experiment IDs and target values for reproducibility metadata."""

    payload = [
        (record["experiment_id"], record[target])
        for record in sorted(records, key=lambda item: str(item["experiment_id"]))
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()[:16]
