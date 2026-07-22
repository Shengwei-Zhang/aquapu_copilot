"""Map GPT-reviewed literature extractions into Demo experiment bundles."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from backend.domain.extraction_schemas import (
    ExtractedField,
    ExtractionStatus,
    LiteratureExperimentExtraction,
)
from backend.domain.models import (
    CharacterizationResult,
    Experiment,
    FormulationComponent,
    ProcessConditions,
    ProvenanceRecord,
)
from backend.repositories.experiment_repository import ExperimentBundle
from backend.services.unit_normalization import normalize_literature_unit

PROCESS_ALIASES = {
    "nco_oh_ratio": "nco_oh_ratio",
    "prepolymer_temperature": "prepolymer_temperature_c",
    "prepolymer_temperature_c": "prepolymer_temperature_c",
    "prepolymer_time": "prepolymer_time_min",
    "prepolymer_time_min": "prepolymer_time_min",
    "neutralization_temperature": "neutralization_temperature_c",
    "dispersion_temperature": "dispersion_temperature_c",
    "dispersion_speed": "dispersion_speed_rpm",
    "dispersion_speed_rpm": "dispersion_speed_rpm",
    "chain_extension_temperature": "chain_extension_temperature_c",
    "chain_extension_time": "chain_extension_time_min",
    "curing_temperature": "curing_temperature_c",
    "curing_time": "curing_time_min",
    "drying_temperature": "drying_temperature_c",
    "drying_time": "drying_time_min",
    "activation_temperature": "activation_temperature_c",
    "conditioning_time": "conditioning_time_h",
}
CHARACTERIZATION_ALIASES = {
    "solid_content": "solid_content_pct",
    "solid_content_pct": "solid_content_pct",
    "ph": "ph",
    "viscosity": "viscosity_mpas",
    "viscosity_mpas": "viscosity_mpas",
    "particle_size": "particle_size_nm",
    "average_particle_size": "particle_size_nm",
    "wpu_particle_diameter": "particle_size_nm",
    "tensile_strength": "tensile_strength_mpa",
    "maximum_tensile_strength": "tensile_strength_mpa",
    "fracture_tensile_stress": "tensile_strength_mpa",
    "tensile_strength_before_immersion": "tensile_strength_mpa",
    "elongation": "elongation_pct",
    "elongation_at_break": "elongation_pct",
    "shore_hardness": "shore_hardness",
    "shore_hardness_before_immersion": "shore_hardness",
    "water_absorption": "water_absorption_pct",
    "failure_mode": "failure_mode",
}
PEEL_NAMES = {
    "peel_strength",
    "t_peel_strength",
    "final_t_peel_strength",
    "wood_pvc_final_peel_strength",
    "wood_pe_final_peel_strength",
    "wood_pu_final_peel_strength",
}


def build_reviewed_literature_bundle(
    extraction: LiteratureExperimentExtraction,
    *,
    review_tier: str,
) -> ExperimentBundle | None:
    """Build one evidence-backed bundle, or skip records without a sample ID."""

    source_id = _field_value(extraction.source_experiment_id)
    if not isinstance(source_id, str) or not source_id.strip():
        return None
    document_id = extraction.document_id
    experiment_id = _experiment_id(document_id, source_id)
    characterization, unmapped_measurements = _characterization(extraction)
    notes = {
        "review_actor": "GPT-5.6",
        "review_tier": review_tier,
        "experiment_name": _field_value(extraction.experiment_name),
        "unmapped_measurements": unmapped_measurements,
        "test_conditions": _extracted_values(extraction.test_conditions),
        "warnings": extraction.extraction_warnings,
    }
    return ExperimentBundle(
        experiment=Experiment(
            experiment_id=experiment_id,
            formulation_family=_string(_field_value(extraction.formulation_family)),
            substrate_a=_string(_field_value(extraction.substrate_a)),
            substrate_b=_string(_field_value(extraction.substrate_b)),
            source_type="gpt56_reviewed_literature",
            source_id=document_id,
            notes=json.dumps(notes, ensure_ascii=False),
            data_quality_status=(
                "ai_reviewed" if "database_candidate" in review_tier else "warning"
            ),
        ),
        components=_components(experiment_id, extraction),
        process_conditions=_process(experiment_id, extraction),
        characterization_results=CharacterizationResult(
            experiment_id=experiment_id,
            **characterization,
        ),
        provenance=_provenance(experiment_id, extraction),
    )


def _components(
    experiment_id: str,
    extraction: LiteratureExperimentExtraction,
) -> list[FormulationComponent]:
    components: list[FormulationComponent] = []
    seen: set[tuple[str, str]] = set()
    for component in extraction.components:
        name = component.name_normalized or component.name_raw
        key = (name, component.role.value)
        if key in seen:
            continue
        seen.add(key)
        components.append(
            FormulationComponent(
                experiment_id=experiment_id,
                component_name=name,
                component_role=component.role.value,
                mass_g=_number(component.mass),
                wt_pct_total=_number(component.mass_fraction),
                equivalent_weight=_number(component.equivalent_weight),
                supplier_grade=_string(_field_value(component.supplier_grade)),
            )
        )
    return components


def _process(
    experiment_id: str,
    extraction: LiteratureExperimentExtraction,
) -> ProcessConditions:
    values: dict[str, float] = {}
    for name, field in extraction.process_conditions.items():
        target = PROCESS_ALIASES.get(name)
        value = _number(field)
        if target and value is not None:
            values[target] = value
    return ProcessConditions(experiment_id=experiment_id, **values)


def _characterization(
    extraction: LiteratureExperimentExtraction,
) -> tuple[dict[str, Any], dict[str, Any]]:
    values: dict[str, Any] = {}
    unmapped: dict[str, Any] = {}
    for name, field in extraction.characterization_results.items():
        if field.status != ExtractionStatus.EXTRACTED:
            continue
        target = CHARACTERIZATION_ALIASES.get(name)
        if target:
            value = _field_value(field)
            if target == "failure_mode":
                values[target] = _string(value)
            elif isinstance(value, int | float):
                values[target] = float(value)
            continue
        if name in PEEL_NAMES:
            peel = _peel_n_15mm(field)
            if peel is not None:
                values.setdefault("dry_peel_n_15mm", peel)
                continue
        unmapped[name] = {
            "value": _field_value(field),
            "unit": field.normalized_unit or field.raw_unit,
            "page_number": field.page_number,
            "source_quote": field.source_quote,
        }
    test_standard = extraction.test_conditions.get("test_standard")
    if test_standard is not None:
        values["test_standard"] = _string(_field_value(test_standard))
    return values, unmapped


def _peel_n_15mm(field: ExtractedField) -> float | None:
    value = _field_value(field)
    unit = field.normalized_unit or field.raw_unit
    if not isinstance(value, int | float) or not unit:
        return None
    normalized = normalize_literature_unit(float(value), unit, "peel")
    if normalized.normalized_unit != "N/mm" or normalized.normalized_value is None:
        return None
    return normalized.normalized_value * 15


def _provenance(
    experiment_id: str,
    extraction: LiteratureExperimentExtraction,
) -> list[ProvenanceRecord]:
    records: list[ProvenanceRecord] = []
    fields = [
        extraction.source_experiment_id,
        extraction.experiment_name,
        extraction.formulation_family,
        extraction.substrate_a,
        extraction.substrate_b,
        *extraction.process_conditions.values(),
        *extraction.characterization_results.values(),
        *extraction.test_conditions.values(),
    ]
    for index, field in enumerate(fields):
        if field.status != ExtractionStatus.EXTRACTED or not field.source_quote:
            continue
        digest = hashlib.sha256(
            f"{experiment_id}|{index}|{field.source_quote}".encode()
        ).hexdigest()[:24]
        records.append(
            ProvenanceRecord(
                record_id=f"PROV-{digest}",
                experiment_id=experiment_id,
                source_document=extraction.document_id,
                page_number=field.page_number,
                source_text=field.source_quote,
                extraction_method=f"{field.extraction_method}+gpt56_reviewed",
                extraction_confidence=field.confidence,
                reviewed_by="GPT-5.6",
                reviewed_at=datetime.now(UTC),
            )
        )
    return records


def _extracted_values(fields: dict[str, ExtractedField]) -> dict[str, Any]:
    return {
        name: {
            "value": _field_value(field),
            "unit": field.normalized_unit or field.raw_unit,
            "page_number": field.page_number,
        }
        for name, field in fields.items()
        if field.status == ExtractionStatus.EXTRACTED
    }


def _field_value(field: ExtractedField | None) -> Any:
    if field is None or field.status == ExtractionStatus.NOT_FOUND:
        return None
    return field.normalized_value if field.normalized_value is not None else field.raw_value


def _number(field: ExtractedField | None) -> float | None:
    value = _field_value(field)
    return float(value) if isinstance(value, int | float) else None


def _string(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return None


def _experiment_id(document_id: str, source_id: str) -> str:
    digest = hashlib.sha256(f"{document_id}|{source_id}".encode()).hexdigest()[:16]
    return f"RLIT-{digest.upper()}"
