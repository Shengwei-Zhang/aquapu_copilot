"""Semantic correction and cell-level evidence for the two v3 pilot documents."""

import hashlib
import re
from typing import Any

from backend.domain.unified_extraction_schemas import (
    UNIFIED_V3_SCHEMA_VERSION,
    CategoricalMeasurement,
    CharacterizationObservation,
    DocumentPackage,
    EvidenceAnchor,
    ExperimentSeries,
    FormulationComponent,
    Material,
    Measurement,
    Sample,
    Table,
    TableCell,
    TestMethod,
    ValidationIssue,
)

CHINESE_ID = "LIT-BF8CB545F1A3"
ENGLISH_ID = "LIT-BCAE462C8926"

MATERIAL_DEFINITIONS = {
    "PBA2000": ("formulation_material", ("PBA2000",)),
    "IPDI": ("formulation_material", ("IPDI",)),
    "DMPA": ("formulation_material", ("DMPA",)),
    "DBTDL": ("catalyst", ("DBTDL",)),
    "BDO": ("formulation_material", ("BDO",)),
    "TEA": ("neutralizer", ("TEA",)),
    "NMP": ("process_solvent", ("NMP",)),
    "DMF": ("process_solvent", ("DMF",)),
    "DNBA": ("test_reagent", ("DNBA", "二正丁胺")),
    "HCl": ("test_reagent", ("HCl", "盐酸")),
    "KH-550": ("formulation_material", ("KH-550",)),
    "HEMA": ("formulation_material", ("HEMA", "HEA")),
    "BA": ("formulation_material", ("BA", "丙烯酸丁酯")),
    "MMA": ("formulation_material", ("MMA", "甲基丙烯酸甲酯")),
    "APS": ("formulation_material", ("APS", "过硫酸铵")),
    "deionized water": ("process_solvent", ("去离子水",)),
    "acetone": ("test_reagent", ("丙酮",)),
    "ethanol": ("test_reagent", ("乙醇",)),
    "isopropanol": ("test_reagent", ("异丙醇",)),
    "bromophenol blue": ("test_reagent", ("溴酚蓝",)),
    "toluene": ("test_reagent", ("甲苯",)),
    "birch": ("substrate", ("桦木",)),
}

VARIABLE_HEADER_BY_NAME = {
    "R_value": "R_value",
    "DMPA_content": "DMPA_content",
    "BDO_content": "BDO_content",
    "neutralization_degree": "neutralization_degree",
    "KH550_content": "KH550_content",
    "MMA_BA_ratio": "MMA_BA_ratio",
    "acrylate_content": "acrylate_content",
    "chain_extender_type": None,
}

TGA_SAMPLE_IDS = {
    "base": f"{CHINESE_ID}-TGA-BASE",
    "kh550": f"{CHINESE_ID}-TGA-KH550",
    "acrylate": f"{CHINESE_ID}-TGA-ACRYLATE",
    "dual": f"{CHINESE_ID}-TGA-DUAL",
}

TGA_CURVE_MAP = {
    "3.11": {"BASE-WPU": "base"},
    "4.3": {"A": "base", "B": "kh550"},
    "5.5": {"A": "base", "B": "acrylate"},
    "6.3": {"A": "base", "B": "acrylate", "C": "kh550", "D": "dual"},
}


def build_semantic_v3(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> DocumentPackage:
    package.schema_version = UNIFIED_V3_SCHEMA_VERSION
    if package.document.document_id == CHINESE_ID:
        _augment_chinese_categorical_tables(package)
        _add_tga_samples(package)
        _expand_chinese_materials(package, pages)
    else:
        for component in package.formulation_components:
            component.formulation_completeness = "full"
    package.table_cells = _build_table_cells(package)
    _link_existing_records_to_cells(package)
    if package.document.document_id == CHINESE_ID:
        _add_categorical_measurements(package)
        _add_tga_measurements(package, pages)
        _add_mma_ba_components(package)
    _link_procedure_materials(package)
    _add_characterization_observations(package, pages)
    _validate_cell_links(package)
    return package


def _augment_chinese_categorical_tables(package: DocumentPackage) -> None:
    for table in package.tables:
        if table.table_number == "3.4":
            _append_column(
                table,
                "appearance",
                _neutralization_values(table.source_quote or "", "appearance"),
            )
            _append_column(
                table,
                "emulsification_status",
                _neutralization_values(table.source_quote or "", "emulsification"),
            )
            _append_column(
                table,
                "emulsion_stability",
                _stability_values(table.source_quote or ""),
            )
            continue
        if table.table_number not in {
            "3.5",
            "3.7",
            "3.9",
            "4.1",
            "5.1",
            "5.3",
            "6.1",
        }:
            continue
        expected = len(table.rows)
        appearances = _appearance_values(table.source_quote or "")
        stability = _stability_values(table.source_quote or "")
        if len(appearances) == expected:
            _append_column(table, "appearance", appearances)
        if len(stability) == expected:
            _append_column(table, "emulsion_stability", stability)


def _append_column(table: Table, header: str, values: list[str]) -> None:
    if header in table.headers or len(values) != len(table.rows):
        return
    table.headers.append(header)
    for row, value in zip(table.rows, values, strict=True):
        row.append(value)
    table.column_count_valid = all(len(row) == len(table.headers) for row in table.rows)


def _appearance_values(text: str) -> list[str]:
    block = _between_any(text, ("外观",), ("固含量", "粘度", "稳定性"))
    compact = re.sub(r"\s+", "", block)
    pattern = re.compile(
        r"乳白色，带蓝光，少量凝胶|乳白色，带蓝光，有凝胶|"
        r"乳白色，静置分层|乳白色，有少量凝胶|乳白色，有凝胶|"
        r"乳白色有少量凝胶|乳白色有凝胶|乳白色含少量凝胶|"
        r"乳白色，难以乳化|乳白色泛蓝光|"
        r"乳白色带蓝光|乳白色泛蓝|微白半透明|半透明偏白|"
        r"半透明|乳白色"
    )
    return pattern.findall(compact)


def _stability_values(text: str) -> list[str]:
    block = _between_any(text, ("稳定性",), ("吸水率", "从表", "由表"))
    return [re.sub(r"\s+", "", match) for match in re.findall(r"六个月\s*(?:以上|以下)", block)]


def _neutralization_values(text: str, kind: str) -> list[str]:
    if kind == "appearance":
        block = _between_any(text, ("乳液外观",), ("乳化情况",))
        compact = re.sub(r"\s+", "", block)
        return re.findall(r"乳白色?，?产生沉淀|乳白色|凝胶", compact)
    block = _between_any(text, ("乳化情况",), ("稳定性",))
    compact = re.sub(r"\s+", "", block)
    return re.findall(r"不完全乳化|基本乳化|完全乳化|乳化失败", compact)


def _add_tga_samples(package: DocumentPackage) -> None:
    tga_tables = [table for table in package.tables if table.table_number in TGA_CURVE_MAP]
    if not tga_tables:
        return
    existing = {sample.sample_id for sample in package.samples}
    labels = {
        "base": "unmodified WPU",
        "kh550": "1.5 wt% KH-550 modified WPU",
        "acrylate": "50 wt% acrylate modified WPU",
        "dual": "KH-550/acrylate dual-modified WPU",
    }
    sample_ids: list[str] = []
    for kind, sample_id in TGA_SAMPLE_IDS.items():
        if sample_id in existing:
            sample_ids.append(sample_id)
            continue
        source_tables = [
            table
            for table in tga_tables
            if kind in TGA_CURVE_MAP.get(table.table_number or "", {}).values()
        ]
        package.samples.append(
            Sample(
                sample_id=sample_id,
                document_id=CHINESE_ID,
                sample_code=labels[kind],
                normalized_sample_code=kind.upper(),
                series_id=f"SERIES-{CHINESE_ID}-TGA",
                creation_basis="explicit_variable_level",
                source_sample_label=labels[kind],
                display_name=labels[kind],
                sample_label_origin="document_defined_or_generated",
                source_table_ids=[table.table_id for table in source_tables],
                source_pages=sorted({table.pdf_page_index for table in source_tables}),
                evidence=[_table_anchor(package, table) for table in source_tables],
            )
        )
        sample_ids.append(sample_id)
    package.experiment_series.append(
        ExperimentSeries(
            series_id=f"SERIES-{CHINESE_ID}-TGA",
            document_id=CHINESE_ID,
            name="TGA material class comparison",
            series_name="TGA material class comparison",
            series_type="characterization_comparison",
            sample_ids=sample_ids,
            independent_variable_name="modification_type",
            independent_variable_unit="categorical",
            source_section="thermal stability analysis",
            source_pages=sorted({table.pdf_page_index for table in tga_tables}),
        )
    )


def _expand_chinese_materials(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    source_indices = (23, 28, 29, 30)
    source_text = "\n".join(_page_text(pages[index]) for index in source_indices)
    materials = {
        material.canonical_name: material
        for material in package.materials
        if material.canonical_name
    }
    for canonical, (scope, aliases) in MATERIAL_DEFINITIONS.items():
        matched_alias = next((alias for alias in aliases if alias in source_text), None)
        if matched_alias is None:
            continue
        page_index = next(
            index for index in source_indices if matched_alias in _page_text(pages[index])
        )
        quote = _quote_around(_page_text(pages[page_index]), matched_alias)
        if canonical in materials:
            materials[canonical].material_scope = scope
            continue
        material = Material(
            material_id=(f"MAT-{CHINESE_ID}-{hashlib.sha256(canonical.encode()).hexdigest()[:10]}"),
            document_id=CHINESE_ID,
            name_raw=matched_alias,
            canonical_name=canonical,
            abbreviation=aliases[0] if aliases[0].isascii() else None,
            role=scope,
            material_scope=scope,
            evidence=[
                EvidenceAnchor(
                    document_id=CHINESE_ID,
                    pdf_page_index=page_index,
                    printed_page_label=pages[page_index].get("printed_page_label"),
                    source_quote=quote,
                    evidence_method="deterministic_material_registry",
                )
            ],
        )
        materials[canonical] = material
    package.materials = list(materials.values())
    for component in package.formulation_components:
        component.formulation_completeness = (
            "variable_only" if package.document.document_id == CHINESE_ID else "full"
        )


def _build_table_cells(package: DocumentPackage) -> list[TableCell]:
    samples_by_label = {
        sample.source_sample_label: sample
        for sample in package.samples
        if sample.source_sample_label
    }
    neutral_samples = {
        str(sample.raw_variable_value): sample
        for sample in package.samples
        if sample.series_id and sample.series_id.endswith("NEUTRALIZATION")
    }
    cells: list[TableCell] = []
    for table in package.tables:
        for column_index, row in enumerate(table.rows):
            if not row:
                continue
            row_label = str(row[0]) if row[0] is not None else ""
            sample = samples_by_label.get(row_label)
            if table.table_number == "3.4" and len(row) > 1:
                sample = neutral_samples.get(str(row[1]))
            if table.table_number in TGA_CURVE_MAP:
                kind = TGA_CURVE_MAP[str(table.table_number)].get(row_label)
                sample = next(
                    (
                        item
                        for item in package.samples
                        if kind and item.sample_id == TGA_SAMPLE_IDS[kind]
                    ),
                    None,
                )
            for row_index, property_name in enumerate(table.headers[1:], start=1):
                if row_index >= len(row) or row[row_index] is None:
                    continue
                raw = str(row[row_index])
                cells.append(
                    TableCell(
                        cell_id=(f"CELL-{table.table_id}-R{row_index:02d}-C{column_index:02d}"),
                        table_id=table.table_id,
                        document_id=table.document_id,
                        pdf_page_index=table.pdf_page_index,
                        printed_page_label=table.printed_page_label,
                        row_index=row_index - 1,
                        column_index=column_index,
                        row_label_raw=property_name,
                        row_label_normalized=property_name,
                        column_label_raw=(
                            sample.source_sample_label
                            if sample and sample.source_sample_label
                            else row_label
                        ),
                        column_label_normalized=(sample.sample_id if sample else row_label),
                        cell_value_raw=raw,
                        cell_value_normalized=_number_or_text(raw),
                        sample_id=sample.sample_id if sample else None,
                        property_name=property_name,
                        extraction_method=f"{table.extraction_method}:cell_alignment",
                    )
                )
    return cells


def _link_existing_records_to_cells(package: DocumentPackage) -> None:
    cell_index = {
        (cell.table_id, cell.sample_id, cell.property_name): cell for cell in package.table_cells
    }
    sample_by_id = {sample.sample_id: sample for sample in package.samples}
    for sample in package.samples:
        header = VARIABLE_HEADER_BY_NAME.get(sample.variable_name or "")
        if header is None:
            continue
        for table_id in sample.source_table_ids:
            cell = cell_index.get((table_id, sample.sample_id, header))
            if cell:
                sample.source_variable_cell_id = cell.cell_id
                break
    for measurement in package.measurements:
        measurement_table_id = measurement.evidence.table_id
        if measurement_table_id is None:
            continue
        cell_property = _cell_property_for_measurement(measurement)
        cell = cell_index.get(
            (
                measurement_table_id,
                measurement.sample_id,
                cell_property,
            )
        )
        if cell is None:
            continue
        measurement.source_cell_id = cell.cell_id
        measurement.row_label = cell.row_label_raw
        measurement.column_label = cell.column_label_raw
        measurement.evidence.source_quote = cell.cell_value_raw
    material_by_id = {material.material_id: material for material in package.materials}
    for component in package.formulation_components:
        material = material_by_id.get(component.material_id)
        component_sample = sample_by_id.get(component.sample_id)
        candidate_properties = [
            material.canonical_name if material else None,
            component_sample.variable_name if component_sample else None,
        ]
        for property_name in candidate_properties:
            if not property_name or not component.source_table_id:
                continue
            cell = cell_index.get((component.source_table_id, component.sample_id, property_name))
            if cell:
                component.source_cell_id = cell.cell_id
                component.evidence.source_quote = cell.cell_value_raw
                break


def _add_categorical_measurements(package: DocumentPackage) -> None:
    appearance_method = _ensure_categorical_method(
        package, "appearance", "visual appearance inspection"
    )
    stability_method = _ensure_categorical_method(
        package, "emulsion_stability", "centrifugal and storage stability"
    )
    records: list[CategoricalMeasurement] = []
    for cell in package.table_cells:
        if cell.sample_id is None or cell.property_name not in {
            "appearance",
            "emulsion_stability",
            "emulsification_status",
        }:
            continue
        method_id = (
            appearance_method.test_method_id
            if cell.property_name == "appearance"
            else stability_method.test_method_id
        )
        records.append(
            _categorical_record(
                package,
                cell,
                cell.property_name,
                cell.cell_value_raw,
                _normalize_category(cell.property_name, cell.cell_value_raw),
                method_id,
            )
        )
        if cell.property_name == "appearance":
            for derived_property, category in _appearance_derivatives(cell.cell_value_raw):
                records.append(
                    _categorical_record(
                        package,
                        cell,
                        derived_property,
                        cell.cell_value_raw,
                        category,
                        method_id,
                    )
                )
    package.categorical_measurements = records


def _categorical_record(
    package: DocumentPackage,
    cell: TableCell,
    property_name: str,
    raw_value: str,
    category: str,
    method_id: str,
) -> CategoricalMeasurement:
    suffix = hashlib.sha256(f"{cell.cell_id}:{property_name}".encode()).hexdigest()[:12]
    return CategoricalMeasurement(
        categorical_measurement_id=f"CAT-{package.document.document_id}-{suffix}",
        document_id=package.document.document_id,
        sample_id=str(cell.sample_id),
        test_method_id=method_id,
        property_name=property_name,
        value_type=(
            "ordinal"
            if property_name in {"emulsion_stability", "emulsification_status"}
            else "categorical"
        ),
        raw_text_value=raw_value,
        normalized_category=category,
        ordinal_rank=_ordinal_rank(property_name, category),
        source_table_id=cell.table_id,
        source_cell_id=cell.cell_id,
        source_page=cell.pdf_page_index,
    )


def _ensure_categorical_method(
    package: DocumentPackage,
    property_name: str,
    description: str,
) -> TestMethod:
    existing = next(
        (method for method in package.test_methods if method.property_name == property_name),
        None,
    )
    if existing:
        return existing
    method = TestMethod(
        test_method_id=f"TM-{package.document.document_id}-{property_name}",
        document_id=package.document.document_id,
        property_name=property_name,
        conditions={"description": description},
    )
    package.test_methods.append(method)
    return method


def _add_tga_measurements(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    method = TestMethod(
        test_method_id=f"TM-{CHINESE_ID}-tga",
        document_id=CHINESE_ID,
        property_name="thermal_decomposition",
        conditions={
            "instrument": "NETZSCH STA 449 F5/F3 Jupiter",
            "heating_rate_c_min": 10,
            "range_c": "0-500",
        },
        evidence=[
            EvidenceAnchor(
                document_id=CHINESE_ID,
                pdf_page_index=31,
                printed_page_label=pages[31].get("printed_page_label"),
                source_quote=_quote_around(_page_text(pages[31]), "NETZSCH"),
                evidence_method="scoped_test_method_parser",
            )
        ],
    )
    package.test_methods = [
        item for item in package.test_methods if item.test_method_id != method.test_method_id
    ]
    package.test_methods.append(method)
    preferred_tables = {
        "base": "3.11",
        "kh550": "4.3",
        "acrylate": "5.5",
        "dual": "6.3",
    }
    cells = {
        (cell.table_id, cell.sample_id, cell.property_name): cell for cell in package.table_cells
    }
    table_by_number = {table.table_number: table for table in package.tables if table.table_number}
    for kind, table_number in preferred_tables.items():
        sample_id = TGA_SAMPLE_IDS[kind]
        table = table_by_number.get(table_number)
        if table is None:
            continue
        for property_name in ("T5_pct_c", "T10_pct_c", "T50_pct_c", "Tmax_c"):
            cell = cells.get((table.table_id, sample_id, property_name))
            if cell is None:
                continue
            value = float(str(cell.cell_value_normalized))
            package.measurements.append(
                Measurement(
                    measurement_id=f"MEAS-{sample_id}-{property_name}",
                    document_id=CHINESE_ID,
                    sample_id=sample_id,
                    test_method_id=method.test_method_id,
                    property_name=property_name,
                    raw_value=value,
                    raw_unit="°C",
                    normalized_value=value,
                    normalized_unit="°C",
                    measurement_scope="thermal_characterization",
                    evidence=EvidenceAnchor(
                        document_id=CHINESE_ID,
                        pdf_page_index=cell.pdf_page_index,
                        printed_page_label=cell.printed_page_label,
                        source_quote=cell.cell_value_raw,
                        table_id=cell.table_id,
                        evidence_method="native_text_tga_cell",
                    ),
                    source_cell_id=cell.cell_id,
                    row_label=cell.row_label_raw,
                    column_label=cell.column_label_raw,
                )
            )


def _add_mma_ba_components(package: DocumentPackage) -> None:
    material_by_name = {
        material.canonical_name: material
        for material in package.materials
        if material.canonical_name
    }
    cell_by_id = {cell.cell_id: cell for cell in package.table_cells}
    additions: list[FormulationComponent] = []
    for sample in package.samples:
        if sample.variable_name != "MMA_BA_ratio" or not sample.source_variable_cell_id:
            continue
        values = str(sample.raw_variable_value).split(":")
        if len(values) != 2:
            continue
        raw_values = [float(value) for value in values]
        total = sum(raw_values)
        cell = cell_by_id[sample.source_variable_cell_id]
        for material_name, raw_value in zip(("MMA", "BA"), raw_values, strict=True):
            material = material_by_name[material_name]
            normalized = raw_value / total * 100
            for basis, value, unit in (
                ("reported_ratio", raw_value, "ratio_part"),
                ("normalized_ratio_percent", normalized, "%"),
            ):
                additions.append(
                    FormulationComponent(
                        component_id=(f"FC-{sample.sample_id}-{material_name}-{basis}"),
                        sample_id=sample.sample_id,
                        material_id=material.material_id,
                        raw_value=value,
                        raw_unit=unit,
                        normalized_value=value,
                        normalized_unit=unit,
                        evidence=EvidenceAnchor(
                            document_id=CHINESE_ID,
                            pdf_page_index=cell.pdf_page_index,
                            printed_page_label=cell.printed_page_label,
                            source_quote=cell.cell_value_raw,
                            table_id=cell.table_id,
                            evidence_method="python_ratio_split",
                        ),
                        material_name_raw=material_name,
                        material_name_normalized=material_name,
                        component_role="acrylate_monomer",
                        basis=basis,
                        component_presence=raw_value > 0,
                        source_table_id=cell.table_id,
                        source_page=cell.pdf_page_index,
                        source_cell_id=cell.cell_id,
                        formulation_completeness="variable_only",
                    )
                )
    package.formulation_components.extend(additions)


def _link_procedure_materials(package: DocumentPackage) -> None:
    aliases: dict[str, Material] = {}
    for material in package.materials:
        values = {
            material.canonical_name,
            material.abbreviation,
            material.name_raw,
        }
        for value in values:
            if value:
                aliases[value.casefold()] = material
    for procedure in package.procedures:
        for step in procedure.steps:
            matched: dict[str, Material] = {}
            action = step.action.casefold()
            for alias, material in aliases.items():
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", action):
                    matched[material.material_id] = material
            step.material_ids = list(matched)
            step.materials_involved = [
                material.canonical_name or material.name_raw for material in matched.values()
            ]
            step.material_roles_in_step = {
                material.material_id: material.material_scope for material in matched.values()
            }


def _add_characterization_observations(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
) -> None:
    observations = list(package.characterization_observations)
    if package.document.document_id == CHINESE_ID:
        peak_specs = [
            (32, 3390.0, "N-H bending vibration"),
            (32, 1701.0, "C=O characteristic peak"),
            (32, 2950.0, "urethane C-H characteristic peak"),
            (32, 1510.0, "-NHCO- characteristic peak"),
            (62, 1240.0, "Si-CH2 bending vibration"),
            (62, 840.0, "Si-CH2 stretching vibration"),
            (62, 1130.0, "Si-O-Si characteristic vibration"),
            (62, 1184.0, "C-O-C characteristic vibration"),
        ]
        for page_index, peak, assignment in peak_specs:
            text = _page_text(pages[page_index])
            quote = _quote_around(text, f"{peak:g}")
            observations.append(
                CharacterizationObservation(
                    observation_id=f"OBS-{CHINESE_ID}-FTIR-{peak:g}",
                    document_id=CHINESE_ID,
                    observation_type="ftir_peak_assignment",
                    value=assignment,
                    property_name="FTIR",
                    raw_observation=quote,
                    normalized_observation=assignment,
                    peak_position=peak,
                    peak_unit="cm-1",
                    assignment=assignment,
                    source_page=page_index,
                    source_quote=quote,
                    extraction_method="explicit_prose_peak_extraction",
                    evidence=EvidenceAnchor(
                        document_id=CHINESE_ID,
                        pdf_page_index=page_index,
                        printed_page_label=pages[page_index].get("printed_page_label"),
                        source_quote=quote,
                        evidence_method="explicit_prose_peak_extraction",
                    ),
                )
            )
        for page_index, kind in (
            (45, "base_wpu_tga_interpretation"),
            (59, "acrylate_tga_interpretation"),
            (66, "dual_modification_tga_interpretation"),
        ):
            text = _page_text(pages[page_index])
            quote = _sentence_with(text, "热稳定")
            observations.append(_text_observation(package, pages, page_index, kind, quote))
    else:
        for page_index, kind, needle in (
            (6, "gel_swelling_observation", "swollen"),
            (8, "residual_adhesive_observation", "residual glue"),
            (9, "gel_structure_observation", "detectable gel"),
        ):
            text = _page_text(pages[page_index])
            quote = _sentence_with(text, needle)
            observations.append(_text_observation(package, pages, page_index, kind, quote))
    package.characterization_observations = _deduplicate_observations(observations)


def _text_observation(
    package: DocumentPackage,
    pages: list[dict[str, Any]],
    page_index: int,
    kind: str,
    quote: str,
) -> CharacterizationObservation:
    return CharacterizationObservation(
        observation_id=f"OBS-{package.document.document_id}-{kind}",
        document_id=package.document.document_id,
        observation_type=kind,
        value=quote,
        property_name=kind,
        raw_observation=quote,
        normalized_observation=quote,
        source_page=page_index,
        source_quote=quote,
        extraction_method="explicit_prose_observation",
        evidence=EvidenceAnchor(
            document_id=package.document.document_id,
            pdf_page_index=page_index,
            printed_page_label=pages[page_index].get("printed_page_label"),
            source_quote=quote,
            evidence_method="explicit_prose_observation",
        ),
    )


def _deduplicate_observations(
    observations: list[CharacterizationObservation],
) -> list[CharacterizationObservation]:
    return list({item.observation_id: item for item in observations}.values())


def _validate_cell_links(package: DocumentPackage) -> None:
    cells = {cell.cell_id: cell for cell in package.table_cells}
    for measurement in package.measurements:
        if measurement.evidence.table_id and not measurement.source_cell_id:
            package.validation_issues.append(
                _issue(package, "measurement_missing_cell", measurement.measurement_id)
            )
            continue
        if not measurement.source_cell_id:
            continue
        cell = cells.get(measurement.source_cell_id)
        if cell is None:
            package.validation_issues.append(
                _issue(package, "orphan_measurement_cell", measurement.measurement_id)
            )
            continue
        if cell.sample_id != measurement.sample_id:
            package.validation_issues.append(
                _issue(package, "cell_sample_mismatch", measurement.measurement_id)
            )
        if cell.property_name != _cell_property_for_measurement(measurement):
            package.validation_issues.append(
                _issue(package, "cell_property_mismatch", measurement.measurement_id)
            )
        if _canonical(cell.cell_value_raw) != _canonical(measurement.raw_value):
            package.validation_issues.append(
                _issue(package, "cell_value_mismatch", measurement.measurement_id)
            )


def _appearance_derivatives(raw: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    if "少量凝胶" in raw:
        records.append(("gel_presence", "slight_gel"))
    elif "凝胶" in raw:
        records.append(("gel_presence", "gel_present"))
    else:
        records.append(("gel_presence", "no_gel_reported"))
    if any(value in raw for value in ("泛蓝", "带蓝")):
        records.append(("blue_opalescence", "present"))
    if "分层" in raw:
        records.append(("phase_separation", "present"))
    if "沉淀" in raw:
        records.append(("precipitation", "present"))
    return records


def _normalize_category(property_name: str, raw: str) -> str:
    if property_name == "emulsion_stability":
        return "at_least_six_months" if "以上" in raw else "less_than_six_months"
    if property_name == "emulsification_status":
        return {
            "不完全乳化": "incomplete",
            "基本乳化": "basic",
            "完全乳化": "complete",
            "乳化失败": "failed",
        }.get(raw, "unknown")
    if "少量凝胶" in raw:
        return "slight_gel"
    if "凝胶" in raw:
        return "gel_present"
    if "半透明" in raw:
        return "semi_transparent"
    if any(value in raw for value in ("泛蓝", "带蓝")):
        return "blue_opalescent"
    return "milky"


def _ordinal_rank(property_name: str, category: str) -> int | None:
    if property_name == "emulsion_stability":
        return 2 if category == "at_least_six_months" else 1
    if property_name == "emulsification_status":
        return {"failed": 0, "incomplete": 1, "basic": 2, "complete": 3}.get(category)
    return None


def _table_anchor(package: DocumentPackage, table: Table) -> EvidenceAnchor:
    return EvidenceAnchor(
        document_id=package.document.document_id,
        pdf_page_index=table.pdf_page_index,
        printed_page_label=table.printed_page_label,
        source_quote=table.source_quote,
        table_id=table.table_id,
        evidence_method=table.extraction_method,
    )


def _between_any(
    text: str,
    starts: tuple[str, ...],
    ends: tuple[str, ...],
) -> str:
    start_positions = [text.find(value) for value in starts if text.find(value) >= 0]
    if not start_positions:
        return ""
    start = min(start_positions)
    end_positions = [
        text.find(value, start + 1) for value in ends if text.find(value, start + 1) >= 0
    ]
    end = min(end_positions) if end_positions else len(text)
    return text[start:end]


def _quote_around(text: str, needle: str, radius: int = 220) -> str:
    index = text.find(needle)
    if index < 0:
        return needle
    return text[max(0, index - radius) : min(len(text), index + radius)]


def _sentence_with(text: str, needle: str) -> str:
    compact = re.sub(r"\s+", " ", text)
    for sentence in re.split(r"(?<=[。.!?])\s*", compact):
        if needle.casefold() in sentence.casefold():
            return sentence
    return _quote_around(compact, needle)


def _number_or_text(value: str) -> str | float:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return value


def _cell_property_for_measurement(measurement: Measurement) -> str:
    temperature = measurement.test_temperature_c
    if temperature is None:
        return measurement.property_name
    suffix = f"_{int(temperature)}_c"
    if measurement.property_name == "peel_force_180":
        return f"peel_force_180{suffix}"
    if measurement.property_name in {"loop_tack", "holding_time"}:
        return f"{measurement.property_name}{suffix}"
    return measurement.property_name


def _page_text(page: dict[str, Any]) -> str:
    return str(page.get("cleaned_text") or page.get("text") or "")


def _canonical(value: Any) -> str:
    try:
        return f"{float(str(value).replace(',', '')):.12g}"
    except ValueError:
        return re.sub(r"\s+", "", str(value)).casefold()


def _issue(
    package: DocumentPackage,
    code: str,
    entity_id: str,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=f"V3-{package.document.document_id}-{code}-{entity_id}",
        document_id=package.document.document_id,
        severity="error",
        code=code,
        message=f"{code}: {entity_id}",
        entity_id=entity_id,
    )
