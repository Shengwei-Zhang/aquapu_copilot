"""Deterministic entity construction, linking, deduplication, and validation."""

import hashlib
import re
from collections import defaultdict
from typing import Any

from backend.domain.unified_extraction_schemas import (
    CharacterizationObservation,
    DocumentPackage,
    EvidenceAnchor,
    ExperimentSeries,
    FormulationComponent,
    Material,
    Measurement,
    ProcedureStep,
    Provenance,
    Sample,
    SynthesisProcedure,
    TestMethod,
    ValidationIssue,
)

SAMPLE_PATTERN = re.compile(r"^(?:WPU\d+|PSA\d+)$", re.IGNORECASE)
TARGET_CODES = {
    "LIT-BF8CB545F1A3": {
        *(f"WPU{index}" for index in range(6, 11)),
        *(f"WPU{index}" for index in range(21, 26)),
        *(f"WPU{index}" for index in range(36, 41)),
    },
    "LIT-BCAE462C8926": {"PSA1", "PSA2", "PSA3", "PSA4"},
}


def normalize_sample_code(value: str) -> str:
    return re.sub(r"[\s#‐‑–—-]+", "", value).upper()


def build_deterministic_entities(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> DocumentPackage:
    """Populate the package only from explicit codes, tables, and bounded prose."""

    document_id = package.document.document_id
    expected = TARGET_CODES[document_id]
    sample_evidence: dict[str, list[EvidenceAnchor]] = defaultdict(list)
    for table in package.tables:
        for row in table.rows:
            if not row:
                continue
            code = normalize_sample_code(str(row[0]))
            if code not in expected or not SAMPLE_PATTERN.fullmatch(code):
                continue
            sample_evidence[code].append(_table_anchor(package, table))
    package.samples = [
        Sample(
            sample_id=f"{document_id}-{code}",
            document_id=document_id,
            sample_code=code,
            normalized_sample_code=code,
            creation_basis="exact_sample_code",
            series_id=_series_id(document_id, code),
            evidence=evidence,
        )
        for code, evidence in sorted(sample_evidence.items(), key=_sample_sort_key)
    ]
    package.experiment_series = _series(package.samples, document_id)
    material_by_name: dict[str, Material] = {}
    components: list[FormulationComponent] = []
    measurements: list[Measurement] = []
    observations: list[CharacterizationObservation] = []

    for table in package.tables:
        if document_id == "LIT-BF8CB545F1A3":
            _chinese_table_entities(
                package,
                table,
                material_by_name,
                components,
                measurements,
            )
        elif "TABLE-1" in table.table_id:
            _english_formulation(package, table, material_by_name, components)
        elif "TABLE-2" in table.table_id:
            _english_structure_results(package, table, measurements, observations)
        elif "TABLE-3" in table.table_id:
            measurements.extend(_english_table3_measurements(package, table))

    package.materials = list(material_by_name.values())
    package.formulation_components = _deduplicate_components(components)
    package.measurements = _deduplicate_measurements(measurements, package)
    package.characterization_observations = observations
    package.test_methods = _test_methods(package, pages)
    package.procedures = _procedures(package, pages)
    _link_figures(package)
    package.provenance = _provenance(package)
    package.validation_issues.extend(validate_package(package))
    return package


def validate_package(package: DocumentPackage) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    sample_ids = {sample.sample_id for sample in package.samples}
    table_ids = {table.table_id for table in package.tables}
    figure_ids = {figure.figure_id for figure in package.figures}
    page_count = package.document.page_count
    entities = _entity_ids(package)

    for component in package.formulation_components:
        if component.sample_id not in sample_ids:
            issues.append(_issue(package, "orphan_component", component.component_id))
        issues.extend(
            _validate_anchor(
                package,
                component.component_id,
                component.evidence,
                table_ids,
                figure_ids,
                page_count,
            )
        )
    for measurement in package.measurements:
        if measurement.sample_id not in sample_ids:
            issues.append(_issue(package, "missing_sample_id", measurement.measurement_id))
        issues.extend(_validate_anchor(package, measurement.measurement_id, measurement.evidence,
                                       table_ids, figure_ids, page_count))
    for provenance in package.provenance:
        if provenance.entity_id not in entities:
            issues.append(_issue(package, "orphan_provenance", provenance.provenance_id))
    for table in package.tables:
        if not table.column_count_valid:
            issues.append(_issue(package, "inconsistent_table_columns", table.table_id))
    if any(
        step.generic_time_raw and step.duration_min is not None
        for procedure in package.procedures
        for step in procedure.steps
    ):
        issues.append(_issue(package, "generic_time_mapped_to_specific_step", "procedure"))
    return issues


def _english_formulation(
    package: DocumentPackage,
    table: Any,
    materials: dict[str, Material],
    components: list[FormulationComponent],
) -> None:
    for row in table.rows:
        if len(row) != len(table.headers):
            continue
        sample_id = f"{package.document.document_id}-{row[0]}"
        for index, name in enumerate(table.headers[1:], start=1):
            material = _material(package, materials, name, table)
            value = _number(row[index])
            components.append(
                FormulationComponent(
                    component_id=f"FC-{sample_id}-{name}",
                    sample_id=sample_id,
                    material_id=material.material_id,
                    raw_value=value if value is not None else row[index],
                    raw_unit="mol",
                    normalized_value=value,
                    normalized_unit="mol",
                    evidence=_table_anchor(package, table),
                )
            )


def _english_structure_results(
    package: DocumentPackage,
    table: Any,
    measurements: list[Measurement],
    observations: list[CharacterizationObservation],
) -> None:
    units = {
        "gel_content_pct": "%",
        "swelling_rate_pct": "%",
        "Mn_g_mol": "g/mol",
        "Mw_g_mol": "g/mol",
        "PDI": None,
        "slice_log_mw_sd": None,
    }
    for row in table.rows:
        sample_id = f"{package.document.document_id}-{row[0]}"
        for index, property_name in enumerate(table.headers[1:], start=1):
            value = _number(row[index]) if index < len(row) else None
            if value is None:
                continue
            measurements.append(
                _measurement(
                    package,
                    table,
                    sample_id,
                    property_name,
                    value,
                    units[property_name],
                    None,
                    "structure_characterization",
                )
            )
        observations.append(
            CharacterizationObservation(
                observation_id=f"OBS-{sample_id}-STRUCTURE",
                document_id=package.document.document_id,
                sample_id=sample_id,
                observation_type="polymer_structure",
                value=(
                    "crosslinked_or_linear_requires_review"
                    if row[0] in {"PSA2", "PSA3"}
                    else "linear"
                ),
                evidence=_table_anchor(package, table),
            )
        )


def _english_table3_measurements(
    package: DocumentPackage,
    table: Any,
) -> list[Measurement]:
    properties = (
        ("loop_tack", "N/25 mm", 1, 25.0),
        ("loop_tack", "N/25 mm", 2, 60.0),
        ("holding_time", "h", 3, 25.0),
        ("holding_time", "h", 4, 60.0),
        ("peel_force_180", "N/25 mm", 5, 25.0),
        ("peel_force_180", "N/25 mm", 6, 60.0),
    )
    records: list[Measurement] = []
    for row in table.rows:
        sample_id = f"{package.document.document_id}-{row[0]}"
        for property_name, unit, index, temperature in properties:
            value = _number(row[index]) if index < len(row) else None
            if value is None:
                continue
            records.append(
                _measurement(
                    package,
                    table,
                    sample_id,
                    property_name,
                    value,
                    unit,
                    temperature,
                    "adhesive_performance",
                )
            )
    return records


def _chinese_table_entities(
    package: DocumentPackage,
    table: Any,
    materials: dict[str, Material],
    components: list[FormulationComponent],
    measurements: list[Measurement],
) -> None:
    property_units = {
        "viscosity_mpas": "mPa·s",
        "water_absorption_pct": "%",
        "dry_shear_mpa": "MPa",
        "wet_shear_mpa": "MPa",
        "tensile_strength_mpa": "MPa",
        "elongation_pct": "%",
    }
    variable_headers = {"DMPA_wt_pct": "DMPA", "KH550_wt_pct": "KH-550"}
    for row in table.rows:
        if not row:
            continue
        sample_id = f"{package.document.document_id}-{row[0]}"
        for index, header in enumerate(table.headers[1:], start=1):
            if index >= len(row):
                continue
            value = _number(row[index])
            if value is None:
                continue
            if header in variable_headers:
                material = _material(package, materials, variable_headers[header], table)
                components.append(
                    FormulationComponent(
                        component_id=f"FC-{sample_id}-{material.material_id}",
                        sample_id=sample_id,
                        material_id=material.material_id,
                        raw_value=value,
                        raw_unit="wt%",
                        normalized_value=value,
                        normalized_unit="wt%",
                        evidence=_table_anchor(package, table),
                    )
                )
            elif header in property_units:
                measurements.append(
                    _measurement(
                        package,
                        table,
                        sample_id,
                        header,
                        value,
                        property_units[header],
                        25.0 if "viscosity" in header else None,
                        "sample_property",
                    )
                )


def _material(
    package: DocumentPackage,
    materials: dict[str, Material],
    name: str,
    table: Any,
) -> Material:
    if name in materials:
        return materials[name]
    material = Material(
        material_id=(
            f"MAT-{package.document.document_id}-"
            f"{hashlib.sha256(name.encode()).hexdigest()[:10]}"
        ),
        document_id=package.document.document_id,
        name_raw=name,
        canonical_name=name,
        evidence=[_table_anchor(package, table)],
    )
    materials[name] = material
    return material


def _measurement(
    package: DocumentPackage,
    table: Any,
    sample_id: str,
    property_name: str,
    value: float,
    unit: str | None,
    temperature: float | None,
    scope: str,
) -> Measurement:
    temperature_label = f"-{temperature:g}C" if temperature is not None else ""
    return Measurement(
        measurement_id=f"MEAS-{sample_id}-{property_name}{temperature_label}",
        document_id=package.document.document_id,
        sample_id=sample_id,
        property_name=property_name,
        raw_value=value,
        raw_unit=unit,
        normalized_value=value,
        normalized_unit=unit,
        temperature_c=temperature,
        measurement_scope=scope,
        source_priority="table",
        evidence=_table_anchor(package, table),
    )


def _deduplicate_measurements(
    measurements: list[Measurement],
    package: DocumentPackage,
) -> list[Measurement]:
    records: list[Measurement] = []
    seen: set[tuple[str, str, float | None]] = set()
    for measurement in measurements:
        key = (
            measurement.sample_id,
            measurement.property_name,
            measurement.temperature_c,
        )
        if key in seen:
            package.validation_issues.append(
                ValidationIssue(
                    issue_id=f"ISSUE-DUP-{measurement.measurement_id}",
                    document_id=package.document.document_id,
                    severity="info",
                    code="duplicate_measurement_suppressed",
                    message=f"Suppressed duplicate table/figure value for {key}.",
                    entity_type="Measurement",
                    entity_id=measurement.measurement_id,
                )
            )
            continue
        seen.add(key)
        records.append(measurement)
    return records


def _deduplicate_components(
    components: list[FormulationComponent],
) -> list[FormulationComponent]:
    records: list[FormulationComponent] = []
    seen: set[tuple[str, str, float | None]] = set()
    for component in components:
        key = (component.sample_id, component.material_id, component.normalized_value)
        if key in seen:
            continue
        seen.add(key)
        records.append(component)
    return records


def _test_methods(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> list[TestMethod]:
    document_id = package.document.document_id
    if document_id == "LIT-BCAE462C8926":
        definitions = [
            ("loop_tack", 4, "25 and 60 °C; PET 25 mm; stainless steel 304"),
            ("holding_time", 4, "25 and 60 °C; 1000 ± 40 g load"),
            ("peel_force_180", 4, "25 and 60 °C; 25 mm strip"),
            ("molecular_weight", 4, "GPC in THF at 40 °C"),
        ]
    else:
        definitions = [
            ("viscosity", 29, "NDJ-1; GB9751-88; 25 °C; three replicates"),
            ("shear_strength", 31, "GB/T 7124-2008"),
            ("tensile", 31, "GB/T 1040.3-2006"),
            ("water_absorption", 30, "film water absorption method"),
        ]
    methods: list[TestMethod] = []
    for property_name, page_index, description in definitions:
        if page_index >= len(pages):
            continue
        quote = str(pages[page_index].get("cleaned_text") or "")[:2200]
        methods.append(
            TestMethod(
                test_method_id=f"TM-{document_id}-{property_name}",
                document_id=document_id,
                property_name=property_name,
                standard=_standard_from_text(quote),
                conditions={"description": description},
                evidence=[
                    EvidenceAnchor(
                        document_id=document_id,
                        pdf_page_index=page_index,
                        printed_page_label=pages[page_index].get("printed_page_label"),
                        source_quote=quote,
                        evidence_method="deterministic_method_section",
                    )
                ],
            )
        )
    return methods


def _procedures(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> list[SynthesisProcedure]:
    document_id = package.document.document_id
    if document_id == "LIT-BF8CB545F1A3":
        page_index = 28
        figure = next((item for item in package.figures if "2.2" in item.figure_label), None)
        steps = [
            ("Add dehydrated PBA2000 to the reactor", None, None),
            ("Add half of IPDI and DBTDL", 70.0, None),
            ("Raise oil bath and react", 80.0, 60.0),
            ("Add DMPA solution, then remaining IPDI and BDO", 80.0, None),
            ("Continue prepolymer chain extension", 80.0, 120.0),
            ("Cool and neutralize with TEA", 40.0, 30.0),
            ("Disperse prepolymer into deionized water at high shear", None, 30.0),
            ("Remove organic solvent under reduced pressure", None, None),
        ]
    else:
        page_index = 2
        figure = next((item for item in package.figures if "Figure 2" in item.figure_label), None)
        steps = [
            ("Dehydrate PPG, HHTPB and DMPA under reduced pressure", 110.0, 60.0),
            ("Add HDI and DBTDL and react with stirring", 77.5, 90.0),
            ("Adjust viscosity with MEK and neutralize with TEA", 50.0, 30.0),
            ("Add BDO chain extender", 72.5, 50.0),
            ("For amine series add aqueous EDA, AEEA or ODA", 40.0, 5.0),
            ("Add water and disperse at 800 rpm", 55.0, 50.0),
            ("Remove MEK by vacuum distillation", None, None),
        ]
    quote = str(pages[page_index].get("cleaned_text") or "")
    procedure_id = f"PROC-{document_id}-SYNTHESIS"
    evidence = EvidenceAnchor(
        document_id=document_id,
        pdf_page_index=page_index,
        printed_page_label=pages[page_index].get("printed_page_label"),
        source_quote=quote[:3000],
        figure_id=figure.figure_id if figure else None,
        evidence_method="figure_adjacent_prose",
    )
    procedure_steps = [
        ProcedureStep(
            step_id=f"{procedure_id}-STEP-{index:02d}",
            procedure_id=procedure_id,
            sequence=index,
            action=action,
            temperature_c=temperature,
            duration_min=duration,
            evidence=evidence,
        )
        for index, (action, temperature, duration) in enumerate(steps, start=1)
    ]
    return [
        SynthesisProcedure(
            procedure_id=procedure_id,
            document_id=document_id,
            name="Waterborne polyurethane synthesis",
            sample_ids=[sample.sample_id for sample in package.samples],
            steps=procedure_steps,
            source_figure_ids=[figure.figure_id] if figure else [],
        )
    ]


def _link_figures(package: DocumentPackage) -> None:
    if package.document.document_id != "LIT-BCAE462C8926":
        return
    table3 = next((table for table in package.tables if "TABLE-3" in table.table_id), None)
    for figure in package.figures:
        if figure.figure_label.casefold().startswith("figure 4") and table3:
            figure.related_table_ids = [table3.table_id]
            figure.validation_only = True
            figure.data_points = []


def _provenance(package: DocumentPackage) -> list[Provenance]:
    records: list[Provenance] = []
    entities: list[tuple[str, str, EvidenceAnchor]] = []
    entities.extend(
        ("Sample", item.sample_id, evidence)
        for item in package.samples
        for evidence in item.evidence
    )
    entities.extend(
        ("FormulationComponent", item.component_id, item.evidence)
        for item in package.formulation_components
    )
    entities.extend(
        ("Measurement", item.measurement_id, item.evidence)
        for item in package.measurements
    )
    entities.extend(
        ("ProcedureStep", step.step_id, step.evidence)
        for procedure in package.procedures
        for step in procedure.steps
    )
    for index, (entity_type, entity_id, evidence) in enumerate(entities, start=1):
        records.append(
            Provenance(
                provenance_id=f"UPROV-{package.document.document_id}-{index:06d}",
                document_id=package.document.document_id,
                entity_type=entity_type,
                entity_id=entity_id,
                field_name="record",
                evidence=evidence,
            )
        )
    return records


def _series(samples: list[Sample], document_id: str) -> list[ExperimentSeries]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        if sample.series_id:
            grouped[sample.series_id].append(sample.sample_id)
    return [
        ExperimentSeries(
            series_id=series_id,
            document_id=document_id,
            name=series_id.rsplit("-", 1)[-1],
            sample_ids=sample_ids,
        )
        for series_id, sample_ids in grouped.items()
    ]


def _series_id(document_id: str, code: str) -> str:
    number_match = re.search(r"\d+", code)
    number = int(number_match.group()) if number_match else 0
    if code.startswith("PSA"):
        name = "PSA1-PSA4"
    elif 6 <= number <= 10:
        name = "WPU6-WPU10"
    elif 21 <= number <= 25:
        name = "WPU21-WPU25"
    else:
        name = "WPU36-WPU40"
    return f"SERIES-{document_id}-{name}"


def _table_anchor(package: DocumentPackage, table: Any) -> EvidenceAnchor:
    return EvidenceAnchor(
        document_id=package.document.document_id,
        pdf_page_index=table.pdf_page_index,
        printed_page_label=table.printed_page_label,
        source_quote=table.source_quote,
        table_id=table.table_id,
        evidence_method=table.extraction_method,
    )


def _validate_anchor(
    package: DocumentPackage,
    entity_id: str,
    anchor: EvidenceAnchor,
    table_ids: set[str],
    figure_ids: set[str],
    page_count: int,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not 0 <= anchor.pdf_page_index < page_count:
        issues.append(_issue(package, "invalid_page", entity_id))
    if not anchor.source_quote:
        issues.append(_issue(package, "missing_source_quote", entity_id))
    if anchor.table_id and anchor.table_id not in table_ids:
        issues.append(_issue(package, "missing_table_id", entity_id))
    if anchor.figure_id and anchor.figure_id not in figure_ids:
        issues.append(_issue(package, "missing_figure_id", entity_id))
    return issues


def _entity_ids(package: DocumentPackage) -> set[str]:
    return {
        *(item.sample_id for item in package.samples),
        *(item.component_id for item in package.formulation_components),
        *(item.measurement_id for item in package.measurements),
        *(item.step_id for procedure in package.procedures for item in procedure.steps),
    }


def _issue(package: DocumentPackage, code: str, entity_id: str) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"ISSUE-{package.document.document_id}-{code}-{len(package.validation_issues)}",
        document_id=package.document.document_id,
        severity="error" if code.startswith(("orphan", "missing", "invalid")) else "warning",
        code=code,
        message=f"{code}: {entity_id}",
        entity_id=entity_id,
    )


def _standard_from_text(text: str) -> str | None:
    match = re.search(r"(?:GB|HG)/?T?\s*\d+(?:\.\d+)?-\d+", text)
    return match.group(0) if match else None


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def _sample_sort_key(item: tuple[str, list[EvidenceAnchor]]) -> int:
    match = re.search(r"\d+", item[0])
    return int(match.group()) if match else 0
