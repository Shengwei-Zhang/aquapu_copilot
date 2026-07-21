"""Deterministic pilot correction logic for unified extraction v2."""

import hashlib
import re
from typing import Any

from backend.domain.unified_extraction_schemas import (
    UNIFIED_V2_SCHEMA_VERSION,
    DataReleaseState,
    DocumentPackage,
    EvidenceAnchor,
    ExperimentSeries,
    FormulationComponent,
    HumanReviewState,
    MachineValidationState,
    Material,
    Measurement,
    ProcedureBranch,
    ProcedureStep,
    Provenance,
    RecordLineage,
    ReviewDecision,
    ReviewState,
    Sample,
    SynthesisProcedure,
    TestMethod,
    ValidationIssue,
)

CHINESE_ID = "LIT-BF8CB545F1A3"
ENGLISH_ID = "LIT-BCAE462C8926"

SERIES_CONFIG: dict[str, dict[str, Any]] = {
    "R": {
        "name": "R value series",
        "type": "formulation_variable",
        "variable": "R_value",
        "unit": "ratio",
        "tables": ("3.5", "3.6"),
        "codes": tuple(f"WPU{index}" for index in range(1, 6)),
        "procedure": "base_wpu",
    },
    "DMPA": {
        "name": "DMPA content series",
        "type": "formulation_variable",
        "variable": "DMPA_content",
        "unit": "wt%",
        "tables": ("3.7", "3.8"),
        "codes": tuple(f"WPU{index}" for index in range(6, 11)),
        "procedure": "base_wpu",
    },
    "BDO": {
        "name": "BDO content series",
        "type": "formulation_variable",
        "variable": "BDO_content",
        "unit": "wt%",
        "tables": ("3.9", "3.10"),
        "codes": tuple(f"WPU{index}" for index in range(11, 16)),
        "procedure": "base_wpu",
    },
    "NEUTRALIZATION": {
        "name": "neutralization degree series",
        "type": "process_variable",
        "variable": "neutralization_degree",
        "unit": "%",
        "tables": ("3.4",),
        "codes": (),
        "procedure": "base_wpu",
    },
    "KH550": {
        "name": "KH-550 content series",
        "type": "modification_variable",
        "variable": "KH550_content",
        "unit": "wt%",
        "tables": ("4.1", "4.2"),
        "codes": tuple(f"WPU{index}" for index in range(21, 26)),
        "procedure": "kh550_modified",
    },
    "MMA_BA": {
        "name": "MMA/BA ratio series",
        "type": "formulation_variable",
        "variable": "MMA_BA_ratio",
        "unit": "ratio",
        "tables": ("5.1", "5.2"),
        "codes": tuple(f"WPU{index}" for index in range(26, 31)),
        "procedure": "acrylate_modified",
    },
    "ACRYLATE": {
        "name": "acrylate content series",
        "type": "modification_variable",
        "variable": "acrylate_content",
        "unit": "wt%",
        "tables": ("5.3", "5.4"),
        "codes": tuple(f"WPU{index}" for index in range(31, 36)),
        "procedure": "acrylate_modified",
    },
    "DUAL": {
        "name": "dual-modification KH-550 content series",
        "type": "modification_variable",
        "variable": "KH550_content",
        "unit": "wt%",
        "tables": ("6.1", "6.2"),
        "codes": tuple(f"WPU{index}" for index in range(36, 41)),
        "procedure": "dual_modified",
    },
}

PROPERTY_UNITS = {
    "solid_content": "%",
    "viscosity": "mPa·s",
    "water_absorption": "%",
    "dry_shear_strength": "MPa",
    "wet_shear_strength": "MPa",
    "tensile_strength": "MPa",
    "elongation_at_break": "%",
    "gel_content": "%",
    "swelling_rate": "%",
    "Mn": "g/mol",
    "Mw": "g/mol",
    "PDI": None,
    "slice_log_mw_sd": None,
    "loop_tack": "N/25 mm",
    "holding_time": "h",
    "peel_force_180": "N/25 mm",
}

VARIABLE_COLUMNS = {
    "R_value",
    "DMPA_content",
    "BDO_content",
    "neutralization_degree",
    "KH550_content",
    "MMA_BA_ratio",
    "acrylate_content",
}

MATERIAL_ROLES = {
    "PPG": "polyol",
    "HHTPB": "polyol",
    "HDI": "isocyanate",
    "DMPA": "hydrophilic_chain_extender",
    "BDO": "chain_extender",
    "EDA": "amine_chain_extender",
    "AEEA": "amine_chain_extender",
    "ODA": "amine_chain_extender",
    "KH-550": "silane_modifier",
    "acrylate": "acrylate_modifier",
}

VARIABLE_MATERIALS = {
    "DMPA_content": "DMPA",
    "BDO_content": "BDO",
    "KH550_content": "KH-550",
    "acrylate_content": "acrylate",
}


def build_corrected_v2(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> DocumentPackage:
    """Rebuild pilot entities from registered tables and scoped method prose."""

    package.schema_version = UNIFIED_V2_SCHEMA_VERSION
    package.samples = []
    package.experiment_series = []
    package.materials = []
    package.formulation_components = []
    package.measurements = []
    package.test_methods = []
    package.procedures = []
    package.procedure_branches = []
    package.provenance = []
    package.record_lineage = []
    package.review_decisions = []
    if package.document.document_id == CHINESE_ID:
        _build_chinese_samples_and_series(package)
    else:
        _build_english_samples_and_series(package)
    _build_materials_components_and_measurements(package)
    _build_test_methods(package, pages)
    _link_measurement_methods(package)
    _build_procedures(package, pages)
    _finalize_figures(package)
    _build_lineage_and_provenance(package)
    _build_review_queue(package)
    package.validation_issues.extend(validate_corrected_v2(package, pages))
    return package


def _build_chinese_samples_and_series(package: DocumentPackage) -> None:
    table_by_number = {
        table.table_number: table for table in package.tables if table.table_number
    }
    for key, config in SERIES_CONFIG.items():
        tables = [
            table_by_number[number]
            for number in config["tables"]
            if number in table_by_number
        ]
        series_id = f"SERIES-{CHINESE_ID}-{key}"
        samples: list[Sample] = []
        if key == "NEUTRALIZATION":
            table = tables[0]
            for row in table.rows:
                value = str(row[1])
                sample_id = f"{CHINESE_ID}-NEUTRALIZATION-{value}"
                samples.append(
                    _sample(
                        package,
                        sample_id=sample_id,
                        series_id=series_id,
                        source_label=None,
                        display_name=f"Neutralization degree {value}%",
                        variable_name=config["variable"],
                        variable_value=value,
                        variable_unit=config["unit"],
                        tables=tables,
                        origin="system_generated",
                        creation_basis="explicit_variable_level",
                    )
                )
        else:
            for code in config["codes"]:
                rows = [
                    (table, row)
                    for table in tables
                    for row in table.rows
                    if row and str(row[0]) == code
                ]
                if not rows:
                    continue
                variable_index = rows[0][0].headers.index(config["variable"])
                variable_value: Any = rows[0][1][variable_index]
                samples.append(
                    _sample(
                        package,
                        sample_id=f"{CHINESE_ID}-{code}",
                        series_id=series_id,
                        source_label=code,
                        display_name=code,
                        variable_name=config["variable"],
                        variable_value=variable_value,
                        variable_unit=config["unit"],
                        tables=tables,
                    )
                )
        package.samples.extend(samples)
        package.experiment_series.append(
            ExperimentSeries(
                series_id=series_id,
                document_id=CHINESE_ID,
                name=config["name"],
                series_name=config["name"],
                series_type=config["type"],
                independent_variable_name=config["variable"],
                independent_variable_unit=config["unit"],
                shared_formulation_context={
                    "source": "author experimental tables",
                    "variable_only": True,
                },
                shared_procedure_id=f"PROC-{CHINESE_ID}-{config['procedure']}",
                source_section=_series_section(config["tables"][0]),
                source_pages=sorted({table.pdf_page_index for table in tables}),
                sample_ids=[sample.sample_id for sample in samples],
            )
        )


def _build_english_samples_and_series(package: DocumentPackage) -> None:
    table1 = next(table for table in package.tables if table.table_number == "1")
    variable_values = {
        "PSA1": "BDO",
        "PSA2": "BDO + EDA",
        "PSA3": "BDO + AEEA",
        "PSA4": "BDO + ODA",
    }
    series_id = f"SERIES-{ENGLISH_ID}-CHAIN-EXTENDER"
    tables = list(package.tables)
    for code, value in variable_values.items():
        package.samples.append(
            _sample(
                package,
                sample_id=f"{ENGLISH_ID}-{code}",
                series_id=series_id,
                source_label=code,
                display_name=code,
                variable_name="chain_extender_type",
                variable_value=value,
                variable_unit="categorical",
                tables=tables,
            )
        )
    package.experiment_series.append(
        ExperimentSeries(
            series_id=series_id,
            document_id=ENGLISH_ID,
            name="chain extender type series",
            series_name="chain extender type series",
            series_type="categorical_formulation_variable",
            independent_variable_name="chain_extender_type",
            independent_variable_unit="categorical",
            shared_formulation_context={"basis": "relative_molar_composition"},
            shared_procedure_id=f"PROC-{ENGLISH_ID}-SHARED",
            source_section="2.2 Syntheses of WPU-PSAs",
            source_pages=sorted({table.pdf_page_index for table in tables}),
            sample_ids=[sample.sample_id for sample in package.samples],
        )
    )
    assert table1.table_type == "formulation"


def _sample(
    package: DocumentPackage,
    *,
    sample_id: str,
    series_id: str,
    source_label: str | None,
    display_name: str,
    variable_name: str,
    variable_value: Any,
    variable_unit: str,
    tables: list[Any],
    origin: str = "source",
    creation_basis: str = "exact_sample_code",
) -> Sample:
    evidence = [_table_anchor(package, table) for table in tables]
    return Sample(
        sample_id=sample_id,
        document_id=package.document.document_id,
        sample_code=source_label or sample_id.rsplit("-", 1)[-1],
        normalized_sample_code=source_label or sample_id,
        series_id=series_id,
        creation_basis=creation_basis,
        variable_level=variable_value,
        evidence=evidence,
        source_sample_label=source_label,
        display_name=display_name,
        variable_name=variable_name,
        raw_variable_value=variable_value,
        raw_variable_unit=variable_unit,
        normalized_variable_value=variable_value,
        normalized_variable_unit=variable_unit,
        sample_label_origin=origin,
        source_table_ids=[table.table_id for table in tables],
        source_pages=sorted({table.pdf_page_index for table in tables}),
    )


def _build_materials_components_and_measurements(package: DocumentPackage) -> None:
    material_by_name: dict[str, Material] = {}
    samples = {sample.source_sample_label: sample for sample in package.samples}
    for table in package.tables:
        if table.table_type not in {"formulation", "process", "measurement"}:
            continue
        for row in table.rows:
            if not row or row[0] is None:
                continue
            sample = samples.get(str(row[0]))
            if sample is None:
                continue
            for index, column in enumerate(table.headers[1:], start=1):
                if index >= len(row) or row[index] is None:
                    continue
                if table.table_type == "formulation":
                    material = _get_material(package, material_by_name, column, table)
                    value = _float(row[index])
                    package.formulation_components.append(
                        FormulationComponent(
                            component_id=f"FC-{sample.sample_id}-{column}",
                            sample_id=sample.sample_id,
                            material_id=material.material_id,
                            raw_value=value if value is not None else str(row[index]),
                            raw_unit="molar_ratio",
                            normalized_value=value,
                            normalized_unit="molar_ratio",
                            evidence=_table_anchor(package, table),
                            material_name_raw=column,
                            material_name_normalized=column,
                            component_role=MATERIAL_ROLES.get(column),
                            basis="relative_molar_composition",
                            component_presence=(value or 0) > 0,
                            source_table_id=table.table_id,
                            source_page=table.pdf_page_index,
                        )
                    )
                elif column in VARIABLE_MATERIALS:
                    material_name = VARIABLE_MATERIALS[column]
                    material = _get_material(
                        package, material_by_name, material_name, table
                    )
                    value = _float(row[index])
                    package.formulation_components.append(
                        FormulationComponent(
                            component_id=(
                                f"FC-{sample.sample_id}-{material_name}"
                            ),
                            sample_id=sample.sample_id,
                            material_id=material.material_id,
                            raw_value=value if value is not None else str(row[index]),
                            raw_unit=sample.raw_variable_unit,
                            normalized_value=value,
                            normalized_unit=sample.normalized_variable_unit,
                            evidence=_table_anchor(package, table),
                            material_name_raw=material_name,
                            material_name_normalized=material_name,
                            component_role=MATERIAL_ROLES.get(material_name),
                            basis="independent_variable_level",
                            component_presence=(value or 0) > 0,
                            source_table_id=table.table_id,
                            source_page=table.pdf_page_index,
                        )
                    )
                elif column not in VARIABLE_COLUMNS:
                    value = _float(row[index])
                    if value is None:
                        continue
                    property_name, temperature = _property_and_temperature(column)
                    unit = PROPERTY_UNITS.get(property_name)
                    package.measurements.append(
                        Measurement(
                            measurement_id=(
                                f"MEAS-{sample.sample_id}-{property_name}-"
                                f"{temperature if temperature is not None else 'NA'}"
                            ),
                            document_id=package.document.document_id,
                            sample_id=sample.sample_id,
                            property_name=property_name,
                            raw_value=value,
                            raw_unit=unit,
                            normalized_value=value,
                            normalized_unit=unit,
                            temperature_c=temperature,
                            test_temperature_c=temperature,
                            measurement_scope="table_measurement",
                            source_priority="table",
                            evidence=_table_anchor(package, table),
                        )
                    )
    package.materials = list(material_by_name.values())
    package.formulation_components = _deduplicate_components(
        package.formulation_components
    )
    package.measurements = _deduplicate_measurements(package.measurements)


def _get_material(
    package: DocumentPackage,
    materials: dict[str, Material],
    name: str,
    table: Any,
) -> Material:
    clean_name = re.sub(r"_(?:mol|g|wt|wt_pct)$", "", name, flags=re.IGNORECASE)
    if clean_name in materials:
        return materials[clean_name]
    material = Material(
        material_id=(
            f"MAT-{package.document.document_id}-"
            f"{hashlib.sha256(clean_name.encode()).hexdigest()[:10]}"
        ),
        document_id=package.document.document_id,
        name_raw=clean_name,
        canonical_name=clean_name,
        role=MATERIAL_ROLES.get(clean_name),
        evidence=[_table_anchor(package, table)],
    )
    materials[clean_name] = material
    return material


def _build_test_methods(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    if package.document.document_id == CHINESE_ID:
        definitions = _chinese_method_definitions(pages)
    else:
        definitions = _english_method_definitions(pages)
    package.test_methods = [
        TestMethod(
            test_method_id=f"TM-{package.document.document_id}-{method_id}",
            document_id=package.document.document_id,
            property_name=property_name,
            standard=standard,
            standard_raw=standard,
            standard_normalized=standard,
            standard_source_quote=quote if standard else None,
            standard_source_page=page_index if standard else None,
            standard_validation_status="validated" if standard else "not_found",
            conditions=conditions,
            evidence=[
                EvidenceAnchor(
                    document_id=package.document.document_id,
                    pdf_page_index=page_index,
                    printed_page_label=pages[page_index].get("printed_page_label"),
                    source_quote=quote,
                    evidence_method="scoped_test_method_parser",
                )
            ],
        )
        for method_id, property_name, page_index, quote, standard, conditions in definitions
    ]


def _chinese_method_definitions(
    pages: list[dict[str, Any]],
) -> list[tuple[str, str, int, str, str | None, dict[str, Any]]]:
    page29 = str(pages[29]["cleaned_text"])
    page30 = str(pages[30]["cleaned_text"])
    page31 = str(pages[31]["cleaned_text"])
    return [
        (
            "viscosity",
            "viscosity",
            29,
            _between(page29, "(2) 粘度", "(3) 稳定性测试"),
            "GB9751-88",
            {"temperature_c": 25, "replicates": 3, "instrument": "NDJ-1"},
        ),
        (
            "solid_content",
            "solid_content",
            30,
            _between(page30, "(4) 固含量测试", "(5) 压缩剪切测试"),
            "GB-T 2793-1995",
            {"temperature_c": 105, "duration_h": 3},
        ),
        (
            "shear_adhesion",
            "shear_strength",
            30,
            _between(page30, "(5) 压缩剪切测试", "(6) 耐水性测试"),
            "HG /T 2727-2010",
            {"substrate": "birch", "replicates": 3},
        ),
        (
            "water_absorption",
            "water_absorption",
            30,
            _between(page30, "(1) 吸水性测试", "(2) 红外光谱测试"),
            None,
            {"specimen": "2 cm × 2 cm", "immersion_h": 24},
        ),
        (
            "tensile",
            "tensile",
            31,
            _between(page31, "(4) 拉伸测试", None),
            "GB/T 1049.3-2006",
            {"speed_mm_min": 200, "replicates": 3},
        ),
    ]


def _english_method_definitions(
    pages: list[dict[str, Any]],
) -> list[tuple[str, str, int, str, str | None, dict[str, Any]]]:
    page4 = str(pages[4]["cleaned_text"])
    page5 = str(pages[5]["cleaned_text"])
    return [
        (
            "soxhlet",
            "gel_and_swelling",
            4,
            _between(page4, "Soxhlet extraction", "The average molecular weights"),
            None,
            {"solvent": "THF", "temperature_c": 90, "duration_h": 24},
        ),
        (
            "gpc",
            "molecular_weight",
            4,
            _between(page4, "The average molecular weights", "The loop tack"),
            None,
            {"solvent": "THF", "column_temperature_c": 40},
        ),
        (
            "loop_tack",
            "loop_tack",
            4,
            _between(page4, "The loop tack", "The holding time"),
            None,
            {
                "temperature_c": "25 and 60",
                "backing": "PET",
                "width_mm": 25,
                "adhesive_thickness_um": "40-50",
                "substrate": "stainless steel 304",
                "speed_mm_min": 100,
            },
        ),
        (
            "holding_power",
            "holding_time",
            4,
            _between(page4, "The holding time", "The 180"),
            None,
            {
                "width_mm": 25,
                "substrate": "stainless steel 304",
                "load_g": "1000 ± 40",
            },
        ),
        (
            "peel_180",
            "peel_force_180",
            4,
            _between(page4 + "\n" + page5, "The 180", "The viscoelasticity"),
            None,
            {
                "angle_degree": 180,
                "width_mm": 25,
                "substrate": "stainless steel 304",
                "speed_mm_min": 150,
            },
        ),
    ]


def _link_measurement_methods(package: DocumentPackage) -> None:
    method_map = {}
    for method in package.test_methods:
        if method.property_name == "shear_strength":
            method_map.update(
                {
                    "dry_shear_strength": method.test_method_id,
                    "wet_shear_strength": method.test_method_id,
                }
            )
        elif method.property_name == "tensile":
            method_map.update(
                {
                    "tensile_strength": method.test_method_id,
                    "elongation_at_break": method.test_method_id,
                }
            )
        elif method.property_name == "gel_and_swelling":
            method_map.update(
                {
                    "gel_content": method.test_method_id,
                    "swelling_rate": method.test_method_id,
                }
            )
        elif method.property_name == "molecular_weight":
            method_map.update(
                {
                    "Mn": method.test_method_id,
                    "Mw": method.test_method_id,
                    "PDI": method.test_method_id,
                    "slice_log_mw_sd": method.test_method_id,
                }
            )
        else:
            method_map[method.property_name] = method.test_method_id
    for measurement in package.measurements:
        measurement.test_method_id = method_map.get(measurement.property_name)
        if measurement.test_method_id is None:
            measurement.machine_validation_status = MachineValidationState.WARNING
            measurement.human_review_required = True


def _build_procedures(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    if package.document.document_id == ENGLISH_ID:
        _english_procedure(package, pages)
    else:
        _chinese_procedures(package, pages)


def _english_procedure(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    quote = str(pages[2]["cleaned_text"])
    all_ids = [sample.sample_id for sample in package.samples]
    psa1 = [f"{ENGLISH_ID}-PSA1"]
    amine = [f"{ENGLISH_ID}-PSA{index}" for index in range(2, 5)]
    procedure_id = f"PROC-{ENGLISH_ID}-SHARED"
    package.procedure_branches = [
        ProcedureBranch(
            branch_id=f"{procedure_id}-COMMON",
            procedure_id=procedure_id,
            branch_name="Shared prepolymer procedure",
            applies_to_sample_ids=all_ids,
            source_pages=[2],
        ),
        ProcedureBranch(
            branch_id=f"{procedure_id}-A",
            procedure_id=procedure_id,
            branch_name="Branch A — BDO chain extension",
            applies_to_sample_ids=psa1,
            parent_branch_id=f"{procedure_id}-COMMON",
            source_pages=[2],
        ),
        ProcedureBranch(
            branch_id=f"{procedure_id}-B",
            procedure_id=procedure_id,
            branch_name="Branch B — partial BDO and amine chain extension",
            applies_to_sample_ids=amine,
            parent_branch_id=f"{procedure_id}-COMMON",
            source_pages=[2],
        ),
    ]
    specs = [
        (
            "COMMON",
            all_ids,
            "prepolymer",
            "Dehydrate PPG, HHTPB and DMPA",
            110,
            60,
            "-0.1 MPa",
            None,
        ),
        (
            "COMMON",
            all_ids,
            "prepolymer",
            "Add HDI and DBTDL",
            77.5,
            90,
            None,
            "130 rpm",
        ),
        (
            "COMMON",
            all_ids,
            "neutralization",
            "Add MEK and neutralize with TEA",
            50,
            30,
            None,
            None,
        ),
        ("A", psa1, "chain_extension", "BDO chain extension", 72.5, 50, None, None),
        ("A", psa1, "dispersion", "Water dispersion", 20, 50, None, "800 rpm"),
        ("B", amine, "chain_extension", "Partial BDO chain extension", 75, 50, None, None),
        ("B", amine, "amine_chain_extension", "Add aqueous EDA, AEEA or ODA", 40, 5, None, None),
        ("B", amine, "dispersion", "Water dispersion", 55, 50, None, "800 rpm"),
    ]
    steps = [
        _step(
            package,
            procedure_id,
            index,
            branch,
            applies,
            stage,
            action,
            temperature,
            duration,
            pressure,
            speed,
            2,
            quote,
        )
        for index, (
            branch,
            applies,
            stage,
            action,
            temperature,
            duration,
            pressure,
            speed,
        ) in enumerate(specs, start=1)
    ]
    package.procedures = [
        SynthesisProcedure(
            procedure_id=procedure_id,
            document_id=ENGLISH_ID,
            name="Shared WPU-PSA synthesis with chain-extension branches",
            sample_ids=all_ids,
            steps=steps,
            source_figure_ids=_figure_ids(package, "2"),
        )
    ]


def _chinese_procedures(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    quote = str(pages[28]["cleaned_text"])
    groups = {
        "base_wpu": _sample_ids_for_series(package, {"R", "DMPA", "BDO", "NEUTRALIZATION"}),
        "kh550_modified": _sample_ids_for_series(package, {"KH550"}),
        "acrylate_modified": _sample_ids_for_series(package, {"MMA_BA", "ACRYLATE"}),
        "dual_modified": _sample_ids_for_series(package, {"DUAL"}),
    }
    package.procedure_branches = [
        ProcedureBranch(
            branch_id=f"PROC-{CHINESE_ID}-{name}-{name.upper()}",
            procedure_id=f"PROC-{CHINESE_ID}-{name}",
            branch_name=name.replace("_", " "),
            applies_to_sample_ids=sample_ids,
            source_pages=[28],
        )
        for name, sample_ids in groups.items()
    ]
    base_specs: list[tuple[str, str, float | None, float | None]] = [
        ("prepolymer", "Add dehydrated PBA2000, IPDI and DBTDL", 70, None),
        ("prepolymer", "React prepolymer", 80, 60),
        ("chain_extension", "Add DMPA, remaining IPDI and BDO", 80, 120),
        ("neutralization", "Cool and neutralize with TEA", 40, 30),
        ("dispersion", "Disperse in deionized water", None, 30),
    ]
    additions: dict[
        str, list[tuple[str, str, float | None, float | None]]
    ] = {
        "base_wpu": [],
        "kh550_modified": [
            ("silane_modification", "Cool to 60 °C and add KH-550", 60, 60),
        ],
        "acrylate_modified": [
            ("end_capping", "End-cap WPU with HEMA", 80, 30),
            ("acrylate_polymerization", "Add BA and MMA", 90, None),
            ("initiation", "Add APS dropwise", 90, 120),
            ("post_polymerization", "Continue polymerization", 90, 60),
        ],
        "dual_modified": [
            ("silane_modification", "React KH-550 with WPU", 60, 60),
            ("end_capping", "End-cap with HEMA", 60, 30),
            ("acrylate_polymerization", "Add BA and MMA", 90, None),
            ("initiation", "Add APS dropwise", 90, 120),
        ],
    }
    for name, sample_ids in groups.items():
        procedure_id = f"PROC-{CHINESE_ID}-{name}"
        specs = [*base_specs, *additions[name]]
        steps = [
            _step(
                package,
                procedure_id,
                index,
                name,
                sample_ids,
                stage,
                action,
                temperature,
                duration,
                None,
                None,
                28,
                quote,
            )
            for index, (stage, action, temperature, duration) in enumerate(
                specs, start=1
            )
        ]
        package.procedures.append(
            SynthesisProcedure(
                procedure_id=procedure_id,
                document_id=CHINESE_ID,
                name=name.replace("_", " "),
                sample_ids=sample_ids,
                steps=steps,
                source_figure_ids=_figure_ids(package, "2.2"),
            )
        )


def _step(
    package: DocumentPackage,
    procedure_id: str,
    order: int,
    branch: str,
    applies: list[str],
    stage: str,
    action: str,
    temperature: float | None,
    duration: float | None,
    pressure: str | None,
    speed: str | None,
    page_index: int,
    quote: str,
) -> ProcedureStep:
    figure_id = next(iter(_figure_ids(package, "2")), None)
    evidence = EvidenceAnchor(
        document_id=package.document.document_id,
        pdf_page_index=page_index,
        source_quote=quote,
        figure_id=figure_id,
        evidence_method="bounded_procedure_semantic_split",
    )
    return ProcedureStep(
        step_id=f"{procedure_id}-STEP-{order:02d}",
        procedure_id=procedure_id,
        sequence=order,
        step_order=order,
        action=action,
        temperature_c=temperature,
        duration_min=duration,
        applies_to_sample_ids=applies,
        branch_id=f"{procedure_id}-{branch.upper()}",
        stage=stage,
        temperature=f"{temperature:g} °C" if temperature is not None else None,
        duration=f"{duration:g} min" if duration is not None else None,
        pressure=pressure,
        stirring_speed=speed,
        source_page=page_index,
        source_figure_id=figure_id,
        source_quote=quote,
        evidence=evidence,
    )


def _finalize_figures(package: DocumentPackage) -> None:
    series_ids = [series.series_id for series in package.experiment_series]
    for figure in package.figures:
        number = figure.figure_number or ""
        if package.document.document_id == ENGLISH_ID:
            figure.linked_series_ids = series_ids
        elif number.startswith("3."):
            figure.linked_series_ids = series_ids[:4]
        elif number.startswith("4."):
            figure.linked_series_ids = [series_ids[4]]
        elif number.startswith("5."):
            figure.linked_series_ids = series_ids[5:7]
        elif number.startswith("6."):
            figure.linked_series_ids = [series_ids[7]]
        figure.linked_sample_ids = [
            sample.sample_id
            for sample in package.samples
            if sample.series_id in figure.linked_series_ids
        ]
        if package.document.document_id == ENGLISH_ID and number == "4":
            table3 = next(table for table in package.tables if table.table_number == "3")
            figure.related_table_ids = [table3.table_id]
            figure.validation_only = True
            figure.contains_unique_information = False
            figure.data_points = []


def _build_lineage_and_provenance(package: DocumentPackage) -> None:
    evidence_by_entity: list[tuple[str, str, EvidenceAnchor]] = []
    for sample in package.samples:
        package.record_lineage.append(
            RecordLineage(
                lineage_id=f"LIN-{sample.sample_id}",
                document_id=package.document.document_id,
                parent_entity_type="ExperimentSeries",
                parent_entity_id=str(sample.series_id),
                child_entity_type="Sample",
                child_entity_id=sample.sample_id,
                relation_type="contains",
                source_table_id=sample.source_table_ids[0],
            )
        )
        evidence_by_entity.extend(
            ("Sample", sample.sample_id, evidence) for evidence in sample.evidence
        )
    for component in package.formulation_components:
        package.record_lineage.append(
            RecordLineage(
                lineage_id=f"LIN-{component.component_id}",
                document_id=package.document.document_id,
                parent_entity_type="Sample",
                parent_entity_id=component.sample_id,
                child_entity_type="FormulationComponent",
                child_entity_id=component.component_id,
                relation_type="has_component",
                source_table_id=component.source_table_id,
            )
        )
        evidence_by_entity.append(
            ("FormulationComponent", component.component_id, component.evidence)
        )
    for measurement in package.measurements:
        package.record_lineage.append(
            RecordLineage(
                lineage_id=f"LIN-{measurement.measurement_id}",
                document_id=package.document.document_id,
                parent_entity_type="Sample",
                parent_entity_id=measurement.sample_id,
                child_entity_type="Measurement",
                child_entity_id=measurement.measurement_id,
                relation_type="has_measurement",
                source_table_id=measurement.evidence.table_id,
            )
        )
        evidence_by_entity.append(
            ("Measurement", measurement.measurement_id, measurement.evidence)
        )
    for method in package.test_methods:
        evidence_by_entity.extend(
            ("TestMethod", method.test_method_id, evidence)
            for evidence in method.evidence
        )
    for procedure in package.procedures:
        evidence_by_entity.extend(
            ("ProcedureStep", step.step_id, step.evidence) for step in procedure.steps
        )
    package.provenance = [
        Provenance(
            provenance_id=f"PROV-{package.document.document_id}-{index:06d}",
            document_id=package.document.document_id,
            entity_type=entity_type,
            entity_id=entity_id,
            field_name="record",
            evidence=evidence,
            schema_version=UNIFIED_V2_SCHEMA_VERSION,
        )
        for index, (entity_type, entity_id, evidence) in enumerate(
            evidence_by_entity, start=1
        )
    ]


def _build_review_queue(package: DocumentPackage) -> None:
    if package.document.document_id == CHINESE_ID:
        neutral = next(
            series
            for series in package.experiment_series
            if series.series_name == "neutralization degree series"
        )
        package.review_decisions.append(
            _review(
                package,
                "system_generated_sample_labels",
                "ExperimentSeries",
                neutral.series_id,
                "Verify generated IDs for neutralization levels without source sample codes.",
            )
        )
    if package.document.missing_supporting_references:
        package.review_decisions.append(
            _review(
                package,
                "missing_supporting_information",
                "Document",
                package.document.document_id,
                "Supporting Information is referenced but not available.",
            )
        )
    for figure in package.figures:
        if figure.visual_extraction_status != "cropped":
            package.review_decisions.append(
                _review(
                    package,
                    "figure_crop_failed",
                    "Figure",
                    figure.figure_id,
                    "Figure needs manual crop verification.",
                )
            )
    for measurement in package.measurements:
        if measurement.test_method_id is None:
            package.review_decisions.append(
                _review(
                    package,
                    "unconfirmed_test_method",
                    "Measurement",
                    measurement.measurement_id,
                    "No scoped test method could be confirmed.",
                )
            )


def validate_corrected_v2(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    registries = _registries(package)
    all_ids = set().union(*registries.values())
    duplicate_count = sum(
        len(values) - len(set(values)) for values in registries.values()
    )
    if duplicate_count:
        issues.append(_issue(package, "duplicate_primary_key", str(duplicate_count)))
    table_ids = set(registries["Table"])
    figure_ids = set(registries["Figure"])
    sample_ids = set(registries["Sample"])
    method_ids = set(registries["TestMethod"])
    for measurement in package.measurements:
        if measurement.sample_id not in sample_ids:
            issues.append(_issue(package, "orphan_measurement_sample", measurement.measurement_id))
        if measurement.test_method_id and measurement.test_method_id not in method_ids:
            issues.append(_issue(package, "orphan_test_method", measurement.measurement_id))
        issues.extend(_evidence_issues(package, measurement.measurement_id, measurement.evidence,
                                       pages, table_ids, figure_ids))
    for component in package.formulation_components:
        if component.sample_id not in sample_ids:
            issues.append(_issue(package, "orphan_component_sample", component.component_id))
        if re.search(r"_(?:mol|g|wt|wt_pct)$", component.material_name_normalized or ""):
            issues.append(_issue(package, "material_name_contains_unit", component.component_id))
    for provenance in package.provenance:
        if provenance.entity_id not in all_ids:
            issues.append(_issue(package, "orphan_provenance", provenance.provenance_id))
    for lineage in package.record_lineage:
        if lineage.parent_entity_id not in all_ids or lineage.child_entity_id not in all_ids:
            issues.append(_issue(package, "orphan_lineage", lineage.lineage_id))
    if any(
        sample.data_release_status == DataReleaseState.MODELING_READY
        for sample in package.samples
    ):
        issues.append(_issue(package, "unapproved_modeling_status", "Samples"))
    return issues


def _evidence_issues(
    package: DocumentPackage,
    entity_id: str,
    evidence: EvidenceAnchor,
    pages: list[dict[str, Any]],
    table_ids: set[str],
    figure_ids: set[str],
) -> list[ValidationIssue]:
    issues = []
    if not 0 <= evidence.pdf_page_index < len(pages):
        issues.append(_issue(package, "invalid_pdf_page_index", entity_id))
        return issues
    page = pages[evidence.pdf_page_index]
    source = (
        str(page.get("native_text") or "")
        + "\n"
        + str(page.get("cleaned_text") or "")
    )
    if evidence.source_quote and _normalize(evidence.source_quote) not in _normalize(source):
        issues.append(_issue(package, "source_quote_not_found", entity_id))
    if not evidence.source_quote:
        issues.append(_issue(package, "missing_source_quote", entity_id))
    if evidence.table_id and evidence.table_id not in table_ids:
        issues.append(_issue(package, "orphan_table_reference", entity_id))
    if evidence.figure_id and evidence.figure_id not in figure_ids:
        issues.append(_issue(package, "orphan_figure_reference", entity_id))
    return issues


def _registries(package: DocumentPackage) -> dict[str, list[str]]:
    return {
        "Table": [item.table_id for item in package.tables],
        "Figure": [item.figure_id for item in package.figures],
        "ExperimentSeries": [item.series_id for item in package.experiment_series],
        "Sample": [item.sample_id for item in package.samples],
        "Material": [item.material_id for item in package.materials],
        "FormulationComponent": [
            item.component_id for item in package.formulation_components
        ],
        "Measurement": [item.measurement_id for item in package.measurements],
        "TestMethod": [item.test_method_id for item in package.test_methods],
        "Procedure": [item.procedure_id for item in package.procedures],
        "ProcedureStep": [
            step.step_id for procedure in package.procedures for step in procedure.steps
        ],
        "ProcedureBranch": [item.branch_id for item in package.procedure_branches],
    }


def _table_anchor(package: DocumentPackage, table: Any) -> EvidenceAnchor:
    return EvidenceAnchor(
        document_id=package.document.document_id,
        pdf_page_index=table.pdf_page_index,
        printed_page_label=table.printed_page_label,
        source_quote=table.source_quote,
        table_id=table.table_id,
        evidence_method=table.extraction_method,
    )


def _property_and_temperature(column: str) -> tuple[str, float | None]:
    match = re.fullmatch(r"(.+)_(25|60)_c", column)
    if match:
        return match.group(1), float(match.group(2))
    return column, 25.0 if column == "viscosity" else None


def _deduplicate_measurements(records: list[Measurement]) -> list[Measurement]:
    deduplicated: dict[tuple[str, str, float | None], Measurement] = {}
    for record in records:
        key = (record.sample_id, record.property_name, record.test_temperature_c)
        deduplicated.setdefault(key, record)
    return list(deduplicated.values())


def _deduplicate_components(
    records: list[FormulationComponent],
) -> list[FormulationComponent]:
    deduplicated: dict[
        tuple[str, str, float | None], FormulationComponent
    ] = {}
    for record in records:
        key = (record.sample_id, record.material_id, record.normalized_value)
        deduplicated.setdefault(key, record)
    return list(deduplicated.values())


def _series_section(table_number: str) -> str:
    return {
        "3": "第3章 水性聚氨酯乳液的合成及表征",
        "4": "第4章 有机硅改性水性聚氨酯胶黏剂",
        "5": "第5章 丙烯酸酯改性水性聚氨酯胶黏剂",
        "6": "第6章 丙烯酸酯有机硅复合改性水性聚氨酯胶黏剂",
    }[table_number.split(".", maxsplit=1)[0]]


def _sample_ids_for_series(
    package: DocumentPackage,
    series_keys: set[str],
) -> list[str]:
    ids = {f"SERIES-{CHINESE_ID}-{key}" for key in series_keys}
    return [sample.sample_id for sample in package.samples if sample.series_id in ids]


def _figure_ids(package: DocumentPackage, number: str) -> list[str]:
    return [
        figure.figure_id
        for figure in package.figures
        if figure.figure_number == number
    ]


def _between(text: str, start: str, end: str | None) -> str:
    start_index = text.find(start)
    if start_index < 0:
        return text[:2500]
    end_index = text.find(end, start_index + len(start)) if end else len(text)
    if end_index < 0:
        end_index = len(text)
    return text[start_index:end_index].strip()


def _review(
    package: DocumentPackage,
    issue_type: str,
    entity_type: str,
    entity_id: str,
    notes: str,
) -> ReviewDecision:
    return ReviewDecision(
        decision_id=(
            f"REVIEW-{package.document.document_id}-"
            f"{len(package.review_decisions) + 1:04d}"
        ),
        document_id=package.document.document_id,
        entity_type=entity_type,
        entity_id=entity_id,
        status=ReviewState.PENDING,
        issue_type=issue_type,
        human_review_status=HumanReviewState.NOT_REVIEWED,
        notes=notes,
    )


def _issue(package: DocumentPackage, code: str, entity_id: str) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"V2-{package.document.document_id}-{code}-{entity_id}",
        document_id=package.document.document_id,
        severity="error",
        code=code,
        message=f"{code}: {entity_id}",
        entity_id=entity_id,
    )


def _float(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()
