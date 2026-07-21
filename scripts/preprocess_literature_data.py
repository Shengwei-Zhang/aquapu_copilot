"""Convert literature evidence into AquaPU canonical review tables."""

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

EXPERIMENT_FIELDS = (
    "candidate_id",
    "record_type",
    "experiment_date",
    "formulation_family",
    "substrate_a",
    "substrate_b",
    "operator",
    "source_type",
    "source_id",
    "notes",
    "data_quality_status",
    "importable",
)

PROCESS_FIELDS = (
    "candidate_id",
    "sample_id",
    "record_type",
    "measurement_scope",
    "nco_oh_ratio",
    "prepolymer_temperature_c",
    "prepolymer_time_min",
    "residual_nco_pct",
    "neutralization_degree_pct",
    "neutralization_temperature_c",
    "dispersion_temperature_c",
    "dispersion_speed_rpm",
    "water_addition_time_min",
    "chain_extension_temperature_c",
    "chain_extension_time_min",
    "curing_temperature_c",
    "curing_time_min",
    "coat_weight_g_m2",
    "drying_temperature_c",
    "drying_time_min",
    "activation_temperature_c",
    "bonding_pressure_mpa",
    "bonding_time_s",
    "conditioning_time_h",
)

CHARACTERIZATION_FIELDS = (
    "experiment_id",
    "solid_content_pct",
    "ph",
    "viscosity_mpas",
    "viscosity_temperature_c",
    "particle_size_nm",
    "zeta_potential_mv",
    "tg_c",
    "melting_temperature_c",
    "tensile_strength_mpa",
    "elongation_pct",
    "shore_hardness",
    "dry_peel_n_15mm",
    "wet_peel_n_15mm",
    "lap_shear_mpa",
    "water_absorption_pct",
    "open_time_min",
    "heat_resistance_c",
    "failure_mode",
    "test_standard",
    "replicate_count",
    "standard_deviation",
)

PROCESS_FIELD_MAPPING = {
    "nco_oh_ratio": "nco_oh_ratio",
    "drying_temperature_c": "drying_temperature_c",
    "drying_time_h": "drying_time_min",
    "curing_temperature_c": "curing_temperature_c",
    "curing_time_h": "curing_time_min",
}

CHARACTERIZATION_FIELD_MAPPING = {
    field: field for field in CHARACTERIZATION_FIELDS if field != "experiment_id"
}

COMPONENT_FIELDS = (
    "mention_id",
    "candidate_id",
    "sample_id",
    "record_type",
    "component_name",
    "component_role",
    "mass_g",
    "solids_mass_g",
    "wt_pct_total",
    "wt_pct_solids",
    "equivalent_weight",
    "functional_group",
    "functionality",
    "smiles",
    "supplier_grade",
    "source_id",
    "page_number",
    "review_status",
)

PROVENANCE_FIELDS = (
    "record_id",
    "candidate_id",
    "sample_id",
    "record_type",
    "measurement_scope",
    "field",
    "source_document",
    "source_id",
    "page_number",
    "source_text",
    "raw_value",
    "raw_unit",
    "normalized_value",
    "normalized_unit",
    "extraction_method",
    "extraction_confidence",
    "review_status",
    "reviewed_by",
    "reviewed_at",
)

SAMPLE_FIELDS = (
    "sample_id",
    "candidate_id",
    "record_type",
    "sample_label",
    "source_id",
    "page_number",
    "review_status",
    "importable",
)

TEST_METHOD_FIELDS = (
    "test_method_id",
    "candidate_id",
    "sample_id",
    "record_type",
    "measurement_scope",
    "property_field",
    "test_standard",
    "source_id",
    "page_number",
    "review_status",
)

MEASUREMENT_FIELDS = (
    "measurement_id",
    "candidate_id",
    "sample_id",
    "test_method_id",
    "record_type",
    "measurement_scope",
    "field",
    "raw_value",
    "raw_unit",
    "normalized_value",
    "normalized_unit",
    "source_id",
    "page_number",
    "review_status",
)

LINEAGE_FIELDS = (
    "lineage_id",
    "from_record_type",
    "from_record_id",
    "to_record_type",
    "to_record_id",
    "relationship",
    "review_status",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/real_data/literature_extraction_review.xlsx"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/real_data/aquapu_literature_preprocessed.xlsx"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/real_data/preprocessing_report.json"),
    )
    args = parser.parse_args()
    preprocess(args.input.resolve(), args.output.resolve(), args.report.resolve())


def preprocess(input_path: Path, output_path: Path, report_path: Path) -> None:
    workbook = load_workbook(input_path, read_only=True, data_only=True)
    sources = _sheet_records(workbook, "Sources")
    measurements = _sheet_records(workbook, "Measurements")
    process_rows = _sheet_records(workbook, "Process_Conditions")
    components = _sheet_records(workbook, "Components")
    table_values = _sheet_records(workbook, "Mapped_Table_Values")
    source_by_id = {str(row["source_id"]): row for row in sources}
    accepted_sources = {
        source_id
        for source_id, source in source_by_id.items()
        if source.get("relevance_status") in {"high", "medium"}
        and source.get("duplicate_of") in {None, ""}
    }

    evidence_by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    candidate_meta: dict[str, dict[str, Any]] = {}
    for row in [*measurements, *process_rows, *table_values]:
        source_id = str(row["source_id"])
        if source_id not in accepted_sources:
            continue
        page_number = int(row["page_number"])
        experiment_id = _candidate_id(source_id, page_number)
        candidate_meta[experiment_id] = {
            "source_id": source_id,
            "filename": row["filename"],
            "page_number": page_number,
        }
        if row in measurements or row in process_rows:
            evidence_by_candidate[experiment_id].append(row)

    experiments: list[dict[str, Any]] = []
    canonical_process: list[dict[str, Any]] = []
    characterization: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for experiment_id, metadata in sorted(candidate_meta.items()):
        candidate_evidence = evidence_by_candidate[experiment_id]
        experiments.append(
            {
                "candidate_id": experiment_id,
                "record_type": "candidate_experiment",
                "experiment_date": None,
                "formulation_family": None,
                "substrate_a": None,
                "substrate_b": None,
                "operator": None,
                "source_type": "literature_candidate",
                "source_id": metadata["source_id"],
                "notes": (
                    f"Evidence grouped from page {metadata['page_number']}; "
                    "experiment boundary is not confirmed."
                ),
                "data_quality_status": "needs_review",
                "importable": False,
            }
        )
        process_record: dict[str, Any] = {field: None for field in PROCESS_FIELDS}
        process_record.update(
            {
                "candidate_id": experiment_id,
                "sample_id": _sample_id(experiment_id),
                "record_type": "candidate_process_conditions",
                "measurement_scope": "candidate_process",
            }
        )
        characterization_record: dict[str, Any] = {field: None for field in CHARACTERIZATION_FIELDS}
        characterization_record["experiment_id"] = experiment_id
        _assign_unique_values(
            experiment_id,
            candidate_evidence,
            process_record,
            PROCESS_FIELD_MAPPING,
            issues,
        )
        _assign_unique_values(
            experiment_id,
            candidate_evidence,
            characterization_record,
            CHARACTERIZATION_FIELD_MAPPING,
            issues,
        )
        canonical_process.append(process_record)
        characterization.append(characterization_record)
        issues.extend(
            [
                _issue(
                    experiment_id,
                    "error",
                    "unconfirmed_experiment_boundary",
                    "Values grouped by page may belong to multiple formulations or experiments.",
                    None,
                ),
                _issue(
                    experiment_id,
                    "warning",
                    "missing_substrate",
                    "Literature evidence has not established both adhesive substrates.",
                    "substrate_a/substrate_b",
                ),
            ]
        )
        if any(
            characterization_record.get(field) is not None
            for field in CHARACTERIZATION_FIELDS
            if field not in {"experiment_id", "test_standard"}
        ):
            issues.append(
                _issue(
                    experiment_id,
                    "warning",
                    "missing_test_standard",
                    "Property values cannot be compared until the test standard is confirmed.",
                    "test_standard",
                )
            )
        provenance.extend(_provenance_records(experiment_id, candidate_evidence, len(provenance)))

    canonical_components = _canonical_components(
        components,
        accepted_sources,
        set(candidate_meta),
    )
    samples = _samples(candidate_meta)
    normalized_measurements = _measurements(
        measurements,
        process_rows,
        table_values,
        accepted_sources,
        set(candidate_meta),
    )
    table_evidence = _table_evidence(table_values, accepted_sources, set(candidate_meta))
    test_methods = _test_methods(normalized_measurements)
    lineage = _record_lineage(samples)
    provenance.extend(_table_provenance(table_values, accepted_sources, len(provenance)))
    candidate_ids = set(candidate_meta)
    orphan_provenance = [
        row
        for row in provenance
        if row.get("candidate_id") not in candidate_ids and not row.get("sample_id")
    ]
    if orphan_provenance:
        raise ValueError(f"Found {len(orphan_provenance)} orphan provenance records")
    issues.extend(_source_issues(sources))
    issues.extend(_table_issues(table_values, accepted_sources))

    _write_output(
        output_path,
        sources,
        experiments,
        samples,
        test_methods,
        normalized_measurements,
        canonical_components,
        canonical_process,
        provenance,
        lineage,
        table_evidence,
        issues,
    )
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_workbook": str(input_path),
        "output_workbook": str(output_path),
        "source_documents": len(sources),
        "accepted_relevant_sources": len(accepted_sources),
        "candidate_experiments": len(experiments),
        "samples": len(samples),
        "test_methods": len(test_methods),
        "measurements": len(normalized_measurements),
        "component_mentions": len(canonical_components),
        "field_provenance_records": len(provenance),
        "orphan_provenance_records": len(orphan_provenance),
        "validation_issues": len(issues),
        "importable_experiments": 0,
        "blocking_reason": (
            "Experiment boundaries, licenses, substrates, and test methods require "
            "human review. No literature candidate is auto-approved."
        ),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _assign_unique_values(
    experiment_id: str,
    evidence: list[dict[str, Any]],
    target: dict[str, Any],
    mapping: dict[str, str],
    issues: list[dict[str, Any]],
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in evidence:
        source_field = str(row["field"])
        if source_field in mapping:
            grouped[mapping[source_field]].append(row)
    for target_field, rows in grouped.items():
        values = {
            _convert_time_if_needed(
                target_field,
                str(row["field"]),
                row["normalized_value"],
            )
            for row in rows
            if row.get("normalized_value") is not None
        }
        if len(values) == 1:
            target[target_field] = values.pop()
        elif len(values) > 1:
            issues.append(
                _issue(
                    experiment_id,
                    "error",
                    "multiple_values_same_property",
                    (
                        f"Multiple {target_field} values were found on the same page; "
                        "they were preserved in Provenance and not collapsed."
                    ),
                    target_field,
                )
            )


def _canonical_components(
    component_rows: list[dict[str, Any]],
    accepted_sources: set[str],
    experiment_ids: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in component_rows:
        source_id = str(row["source_id"])
        if source_id not in accepted_sources:
            continue
        experiment_id = _candidate_id(source_id, int(row["page_number"]))
        if experiment_id not in experiment_ids:
            continue
        key = (experiment_id, str(row["component_name"]))
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "mention_id": f"MENTION-{len(records) + 1:06d}",
                "candidate_id": experiment_id,
                "sample_id": _sample_id(experiment_id),
                "record_type": "material_mention",
                "component_name": row["component_name"],
                "component_role": row["role"],
                "mass_g": None,
                "solids_mass_g": None,
                "wt_pct_total": None,
                "wt_pct_solids": None,
                "equivalent_weight": None,
                "functional_group": None,
                "functionality": None,
                "smiles": None,
                "supplier_grade": None,
                "source_id": source_id,
                "page_number": row["page_number"],
                "review_status": "mention_only_needs_amount_review",
            }
        )
    return records


def _provenance_records(
    experiment_id: str,
    evidence: list[dict[str, Any]],
    offset: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, row in enumerate(evidence, start=offset + 1):
        records.append(
            {
                "record_id": f"PROV-LIT-{index:06d}",
                "candidate_id": experiment_id,
                "sample_id": _sample_id(experiment_id),
                "record_type": "field_evidence",
                "measurement_scope": _measurement_scope(str(row["field"])),
                "field": row["field"],
                "source_document": row["filename"],
                "source_id": row["source_id"],
                "page_number": row["page_number"],
                "source_text": row["source_text"],
                "raw_value": row["source_value"],
                "raw_unit": row["source_unit"],
                "normalized_value": row["normalized_value"],
                "normalized_unit": row["normalized_unit"],
                "extraction_method": "deterministic_regex",
                "extraction_confidence": 0.85,
                "review_status": "needs_review",
                "reviewed_by": None,
                "reviewed_at": None,
            }
        )
    return records


def _table_provenance(
    rows: list[dict[str, Any]],
    accepted_sources: set[str],
    offset: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        source_id = str(row["source_id"])
        if source_id not in accepted_sources:
            continue
        index = offset + len(records) + 1
        experiment_id = _candidate_id(source_id, int(row["page_number"]))
        records.append(
            {
                "record_id": f"PROV-TABLE-{index:06d}",
                "candidate_id": experiment_id,
                "sample_id": _sample_id(experiment_id),
                "record_type": "table_evidence",
                "measurement_scope": "unresolved_table_measurement",
                "field": row["field"],
                "source_document": row["filename"],
                "source_id": source_id,
                "page_number": row["page_number"],
                "source_text": row["row_context_json"],
                "raw_value": row["source_value"],
                "raw_unit": None,
                "normalized_value": None,
                "normalized_unit": None,
                "extraction_method": "table_header_mapping",
                "extraction_confidence": 0.6,
                "review_status": "needs_unit_and_experiment_review",
                "reviewed_by": None,
                "reviewed_at": None,
            }
        )
    return records


def _samples(candidate_meta: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": _sample_id(candidate_id),
            "candidate_id": candidate_id,
            "record_type": "provisional_sample",
            "sample_label": None,
            "source_id": metadata["source_id"],
            "page_number": metadata["page_number"],
            "review_status": "needs_sample_identity_review",
            "importable": False,
        }
        for candidate_id, metadata in sorted(candidate_meta.items())
    ]


def _measurements(
    measurement_rows: list[dict[str, Any]],
    process_rows: list[dict[str, Any]],
    table_rows: list[dict[str, Any]],
    accepted_sources: set[str],
    candidate_ids: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source_kind, rows in (
        ("property", measurement_rows),
        ("process", process_rows),
        ("table", table_rows),
    ):
        for row in rows:
            source_id = str(row["source_id"])
            if source_id not in accepted_sources:
                continue
            candidate_id = _candidate_id(source_id, int(row["page_number"]))
            if candidate_id not in candidate_ids:
                continue
            field = str(row["field"])
            scope = _measurement_scope(field, source_kind)
            records.append(
                {
                    "measurement_id": row.get("evidence_id")
                    or f"MEAS-TABLE-{len(records) + 1:06d}",
                    "candidate_id": candidate_id,
                    "sample_id": _sample_id(candidate_id),
                    "test_method_id": (
                        _test_method_id(candidate_id, field)
                        if scope == "sample_property"
                        else None
                    ),
                    "record_type": (
                        "table_measurement_candidate"
                        if source_kind == "table"
                        else "measurement_candidate"
                    ),
                    "measurement_scope": scope,
                    "field": field,
                    "raw_value": row.get("source_value"),
                    "raw_unit": row.get("source_unit"),
                    "normalized_value": row.get("normalized_value"),
                    "normalized_unit": row.get("normalized_unit"),
                    "source_id": source_id,
                    "page_number": row["page_number"],
                    "review_status": row.get("review_status") or "needs_review",
                }
            )
    return records


def _test_methods(measurements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in measurements:
        test_method_id = row.get("test_method_id")
        if not test_method_id or str(test_method_id) in seen:
            continue
        seen.add(str(test_method_id))
        records.append(
            {
                "test_method_id": test_method_id,
                "candidate_id": row["candidate_id"],
                "sample_id": row["sample_id"],
                "record_type": "test_method_candidate",
                "measurement_scope": row["measurement_scope"],
                "property_field": row["field"],
                "test_standard": None,
                "source_id": row["source_id"],
                "page_number": row["page_number"],
                "review_status": "needs_test_method_review",
            }
        )
    return records


def _table_evidence(
    rows: list[dict[str, Any]],
    accepted_sources: set[str],
    candidate_ids: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        source_id = str(row["source_id"])
        candidate_id = _candidate_id(source_id, int(row["page_number"]))
        if source_id not in accepted_sources or candidate_id not in candidate_ids:
            continue
        records.append(
            {
                "candidate_id": candidate_id,
                "sample_id": _sample_id(candidate_id),
                "record_type": "table_evidence",
                "measurement_scope": "unresolved_table_measurement",
                **row,
            }
        )
    return records


def _record_lineage(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "lineage_id": f"LINEAGE-{index:06d}",
            "from_record_type": "candidate_experiment",
            "from_record_id": sample["candidate_id"],
            "to_record_type": "provisional_sample",
            "to_record_id": sample["sample_id"],
            "relationship": "candidate_to_provisional_sample",
            "review_status": "needs_lineage_review",
        }
        for index, sample in enumerate(samples, start=1)
    ]


def _source_issues(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    issues = []
    for source in sources:
        source_id = str(source["source_id"])
        if source.get("relevance_status") == "low":
            issues.append(
                _issue(
                    None,
                    "warning",
                    "source_excluded_low_relevance",
                    f"{source['filename']} was excluded from candidate experiments.",
                    source_id,
                )
            )
        if source.get("duplicate_of"):
            issues.append(
                _issue(
                    None,
                    "warning",
                    "source_excluded_duplicate",
                    f"{source['filename']} duplicates {source['duplicate_of']}.",
                    source_id,
                )
            )
        issues.append(
            _issue(
                None,
                "error",
                "license_review_required",
                f"Confirm redistribution rights before publishing {source['filename']}.",
                source_id,
            )
        )
    return issues


def _table_issues(
    table_values: list[dict[str, Any]],
    accepted_sources: set[str],
) -> list[dict[str, Any]]:
    return [
        _issue(
            _candidate_id(str(row["source_id"]), int(row["page_number"])),
            "warning",
            "table_value_missing_unit_context",
            (
                f"Table value {row['source_value']!r} for {row['field']} requires "
                "header, unit, and experiment-boundary review."
            ),
            str(row["field"]),
        )
        for row in table_values
        if str(row["source_id"]) in accepted_sources
    ]


def _write_output(
    output_path: Path,
    sources: list[dict[str, Any]],
    experiments: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    test_methods: list[dict[str, Any]],
    measurements: list[dict[str, Any]],
    components: list[dict[str, Any]],
    process_conditions: list[dict[str, Any]],
    provenance: list[dict[str, Any]],
    lineage: list[dict[str, Any]],
    table_values: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> None:
    workbook = Workbook()
    active_sheet = workbook.active
    if active_sheet is not None:
        workbook.remove(active_sheet)
    _add_sheet(
        workbook,
        "README",
        [
            {
                "item": "Status",
                "value": "Human review required; zero records are importable.",
            },
            {
                "item": "Workflow",
                "value": (
                    "Confirm source license → candidate boundary → sample identity → "
                    "test method → measurement scope → mark reviewed records importable."
                ),
            },
            {
                "item": "No silent correction",
                "value": (
                    "Conflicting values remain in Provenance. Canonical cells stay empty "
                    "until one value is confirmed."
                ),
            },
            {
                "item": "Chemistry calculations",
                "value": (
                    "NCO/OH, solid content, neutralization degree, and hard-segment proxy "
                    "were not calculated because equivalent weights and complete masses "
                    "were not reliably available."
                ),
            },
        ],
    )
    _add_sheet(workbook, "Sources", sources)
    _add_sheet(workbook, "Candidate_Experiments", experiments, list(EXPERIMENT_FIELDS))
    _add_sheet(workbook, "Samples", samples, list(SAMPLE_FIELDS))
    _add_sheet(workbook, "Test_Methods", test_methods, list(TEST_METHOD_FIELDS))
    _add_sheet(workbook, "Measurements", measurements, list(MEASUREMENT_FIELDS))
    _add_sheet(workbook, "Material_Mentions", components, list(COMPONENT_FIELDS))
    _add_sheet(
        workbook,
        "Process_Conditions",
        process_conditions,
        list(PROCESS_FIELDS),
    )
    _add_sheet(workbook, "Provenance", provenance, list(PROVENANCE_FIELDS))
    _add_sheet(workbook, "Record_Lineage", lineage, list(LINEAGE_FIELDS))
    _add_sheet(workbook, "Table_Evidence", table_values)
    _add_sheet(workbook, "Validation_Issues", issues)
    _add_sheet(workbook, "Data_Dictionary", _data_dictionary())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


def _add_sheet(
    workbook: Workbook,
    title: str,
    records: list[dict[str, Any]],
    headers: list[str] | None = None,
) -> None:
    sheet = workbook.create_sheet(title)
    columns = headers or (list(records[0]) if records else ["status"])
    sheet.append(columns)
    for cell in sheet[1]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(wrap_text=True)
    if records:
        for record in records:
            sheet.append([_excel_value(record.get(column)) for column in columns])
    else:
        sheet.append(["No records"])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for index, column in enumerate(columns, start=1):
        width = 18
        if column in {
            "filename",
            "title",
            "notes",
            "source_text",
            "message",
            "value",
        }:
            width = 55
        sheet.column_dimensions[get_column_letter(index)].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def _sheet_records(workbook: Any, sheet_name: str) -> list[dict[str, Any]]:
    if sheet_name not in workbook.sheetnames:
        return []
    sheet = workbook[sheet_name]
    rows = sheet.iter_rows(values_only=True)
    headers = [str(value) for value in next(rows)]
    return [
        dict(zip(headers, row, strict=True))
        for row in rows
        if any(value is not None for value in row)
    ]


def _candidate_id(source_id: str, page_number: int) -> str:
    return f"CAND-{source_id.removeprefix('LIT-')}-P{page_number:03d}"


def _sample_id(candidate_id: str) -> str:
    return f"SAMPLE-{candidate_id.removeprefix('CAND-')}"


def _test_method_id(candidate_id: str, field: str) -> str:
    normalized_field = "".join(character for character in field.upper() if character.isalnum())
    return f"TM-{candidate_id.removeprefix('CAND-')}-{normalized_field}"


def _measurement_scope(field: str, source_kind: str | None = None) -> str:
    if field in {"reaction_time_h", "reaction_temperature_c"}:
        return "unscoped_process_observation"
    if source_kind == "table":
        return "unresolved_table_measurement"
    if source_kind == "process":
        return "candidate_process"
    return "sample_property"


def _convert_time_if_needed(target_field: str, source_field: str, value: Any) -> Any:
    if value is None:
        return None
    if target_field.endswith("_time_min") and source_field.endswith("_time_h"):
        return float(value) * 60
    return value


def _issue(
    experiment_id: str | None,
    severity: str,
    code: str,
    message: str,
    field: str | None,
) -> dict[str, Any]:
    return {
        "candidate_id": experiment_id,
        "severity": severity,
        "code": code,
        "field": field,
        "message": message,
        "review_status": "open",
    }


def _data_dictionary() -> list[dict[str, Any]]:
    records = []
    for sheet, fields in (
        ("Candidate_Experiments", EXPERIMENT_FIELDS),
        ("Samples", SAMPLE_FIELDS),
        ("Test_Methods", TEST_METHOD_FIELDS),
        ("Measurements", MEASUREMENT_FIELDS),
        ("Material_Mentions", COMPONENT_FIELDS),
        ("Process_Conditions", PROCESS_FIELDS),
        ("Provenance", PROVENANCE_FIELDS),
        ("Record_Lineage", LINEAGE_FIELDS),
    ):
        for field in fields:
            records.append(
                {
                    "sheet": sheet,
                    "field": field,
                    "required_for_import": field
                    in {"candidate_id", "sample_id", "record_type", "data_quality_status"},
                    "description": _field_description(field),
                }
            )
    return records


def _field_description(field: str) -> str:
    if field.endswith("_pct"):
        return "Percentage; confirm definition and basis."
    if field.endswith("_c"):
        return "Temperature in degrees Celsius."
    if field.endswith("_min"):
        return "Time in minutes."
    if field.endswith("_mpa"):
        return "Pressure or strength in MPa."
    if field.endswith("_mpas"):
        return "Dynamic viscosity in mPa·s."
    if field.endswith("_n_15mm"):
        return "Peel force normalized to N/15 mm only when conversion is valid."
    return "See AquaPU README data model; source review required."


def _excel_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        return value[:32767]
    return value


if __name__ == "__main__":
    main()
