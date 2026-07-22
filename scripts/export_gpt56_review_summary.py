"""Export GPT-5.6-reviewed heterogeneous literature data to one workbook."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

from backend.domain.extraction_schemas import (
    ExtractedField,
    LiteratureExperimentExtraction,
    LiteratureMetadataExtraction,
)
from backend.services.workbook_exporter import WorkbookExporter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HANDOFF = PROJECT_ROOT / "data/evaluation/gpt56_review_handoff.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/review/gpt56_heterogeneous_10_summary.xlsx"
SHEETS = (
    "Overview",
    "Documents",
    "Samples",
    "Measurements",
    "Formulation_Components",
    "Process_Conditions",
    "Test_Conditions",
    "Metadata_Fields",
    "Review_Decisions",
    "Provenance",
)
READY_FILL = "D9EAD3"
LIMITED_FILL = "FFF2CC"
REJECTED_FILL = "F4CCCC"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite workbook: {args.output}")
    rows = build_rows(args.handoff)
    write_workbook(args.output, rows)
    validate_workbook(args.output, expected_documents=len(rows["Documents"]))
    print(f"workbook={args.output}")
    print(f"documents={len(rows['Documents'])}")
    print(f"samples={len(rows['Samples'])}")
    print(f"measurements={len(rows['Measurements'])}")
    return 0


def build_rows(handoff_path: Path) -> dict[str, list[dict[str, Any]]]:
    handoff_rows = list(csv.DictReader(handoff_path.open(encoding="utf-8")))
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in SHEETS}
    for handoff in handoff_rows:
        document_id = handoff["document_id"]
        review_root = (
            PROJECT_ROOT
            / "data/review/heterogeneous_batch_1"
            / document_id
            / "gpt56"
        )
        metadata_path = review_root / "reviewed_metadata.json"
        experiments_path = review_root / "reviewed_experiments.json"
        report_path = review_root / "review_report.md"
        metadata = LiteratureMetadataExtraction.model_validate_json(
            metadata_path.read_text(encoding="utf-8")
        )
        experiments = [
            LiteratureExperimentExtraction.model_validate(item)
            for item in json.loads(experiments_path.read_text(encoding="utf-8"))
        ]
        report = report_path.read_text(encoding="utf-8")
        status_counts = _status_counts(metadata, experiments)
        rows["Documents"].append(
            _document_row(handoff, metadata, experiments, status_counts)
        )
        rows["Metadata_Fields"].extend(_metadata_rows(metadata))
        for experiment in experiments:
            rows["Samples"].append(_sample_row(experiment, handoff))
            rows["Measurements"].extend(_measurement_rows(experiment))
            rows["Formulation_Components"].extend(_component_rows(experiment))
            rows["Process_Conditions"].extend(
                _named_field_rows(experiment, "process_conditions")
            )
            rows["Test_Conditions"].extend(
                _named_field_rows(experiment, "test_conditions")
            )
        rows["Review_Decisions"].append(
            {
                "document_id": document_id,
                "gpt56_review_status": handoff["gpt56_review_status"],
                "reviewed_experiment_count": len(experiments),
                "review_report_path": str(report_path.relative_to(PROJECT_ROOT)),
                "review_report": report,
            }
        )
        rows["Provenance"].append(
            {
                "document_id": document_id,
                "source_pdf": handoff["source_pdf"],
                "machine_metadata": handoff["metadata_result"],
                "machine_experiments": handoff["experiment_result"],
                "machine_final_package": handoff["final_package"],
                "reviewed_metadata": str(metadata_path.relative_to(PROJECT_ROOT)),
                "reviewed_experiments": str(experiments_path.relative_to(PROJECT_ROOT)),
                "review_report": str(report_path.relative_to(PROJECT_ROOT)),
                "review_actor": "GPT-5.6",
                "review_actor_type": "llm",
                "machine_outputs_overwritten": False,
            }
        )
    rows["Overview"] = _overview_rows(rows)
    return rows


def _document_row(
    handoff: dict[str, str],
    metadata: LiteratureMetadataExtraction,
    experiments: list[LiteratureExperimentExtraction],
    status_counts: Counter[str],
) -> dict[str, Any]:
    return {
        "document_id": metadata.document_id,
        "title": _field_value(metadata.title),
        "authors": _field_value(metadata.authors),
        "year": _field_value(metadata.year),
        "language": _field_value(metadata.language),
        "document_type": _field_value(metadata.document_type),
        "journal_or_university": _field_value(metadata.journal_or_university),
        "doi": _field_value(metadata.doi),
        "polymer_system": _field_value(metadata.polymer_system),
        "substrate_types": _field_value(metadata.substrate_types),
        "target_properties": _field_value(metadata.target_properties),
        "reviewed_experiment_count": len(experiments),
        "extracted_field_count": status_counts["extracted"],
        "not_found_field_count": status_counts["not_found"],
        "needs_review_field_count": (
            status_counts["needs_review"]
            + status_counts["validation_error"]
            + status_counts["ambiguous"]
        ),
        "gpt56_review_status": handoff["gpt56_review_status"],
        "source_pdf": handoff["source_pdf"],
    }


def _metadata_rows(metadata: LiteratureMetadataExtraction) -> list[dict[str, Any]]:
    excluded = {
        "document_id",
        "doi_candidates",
        "source_url",
        "access_type",
        "license",
        "prompt_version",
        "schema_version",
        "model_name",
        "review_status",
        "warnings",
    }
    return [
        _field_row(metadata.document_id, None, name, field)
        for name, field in metadata.__dict__.items()
        if name not in excluded and isinstance(field, ExtractedField)
    ]


def _sample_row(
    experiment: LiteratureExperimentExtraction,
    handoff: dict[str, str],
) -> dict[str, Any]:
    return {
        "document_id": experiment.document_id,
        "sample_id": _field_value(experiment.source_experiment_id),
        "experiment_name": _field_value(experiment.experiment_name),
        "formulation_family": _field_value(experiment.formulation_family),
        "substrate_a": _field_value(experiment.substrate_a),
        "substrate_b": _field_value(experiment.substrate_b),
        "source_section_id": experiment.source_section_id,
        "component_count": len(experiment.components),
        "measurement_count": len(experiment.characterization_results),
        "process_condition_count": len(experiment.process_conditions),
        "test_condition_count": len(experiment.test_conditions),
        "overall_confidence": experiment.overall_confidence,
        "review_status": experiment.review_status.value,
        "gpt56_review_status": handoff["gpt56_review_status"],
        "warnings": experiment.extraction_warnings,
        "identity_page": experiment.source_experiment_id.page_number,
        "identity_quote": experiment.source_experiment_id.source_quote,
    }


def _measurement_rows(
    experiment: LiteratureExperimentExtraction,
) -> list[dict[str, Any]]:
    sample_id = _field_value(experiment.source_experiment_id)
    return [
        _field_row(experiment.document_id, sample_id, name, field)
        for name, field in experiment.characterization_results.items()
    ]


def _named_field_rows(
    experiment: LiteratureExperimentExtraction,
    attribute: str,
) -> list[dict[str, Any]]:
    sample_id = _field_value(experiment.source_experiment_id)
    fields: dict[str, ExtractedField] = getattr(experiment, attribute)
    return [
        _field_row(experiment.document_id, sample_id, name, field)
        for name, field in fields.items()
    ]


def _component_rows(
    experiment: LiteratureExperimentExtraction,
) -> list[dict[str, Any]]:
    sample_id = _field_value(experiment.source_experiment_id)
    rows: list[dict[str, Any]] = []
    for index, component in enumerate(experiment.components, start=1):
        quantities = {
            "mass": component.mass,
            "mass_fraction": component.mass_fraction,
            "molar_amount": component.molar_amount,
            "equivalent_weight": component.equivalent_weight,
        }
        present = [(name, value) for name, value in quantities.items() if value is not None]
        if not present:
            rows.append(
                {
                    "document_id": experiment.document_id,
                    "sample_id": sample_id,
                    "component_index": index,
                    "name_raw": component.name_raw,
                    "name_normalized": component.name_normalized,
                    "abbreviation": component.abbreviation,
                    "role": component.role.value,
                    "quantity_type": None,
                    "raw_value": None,
                    "raw_unit": None,
                    "normalized_value": None,
                    "normalized_unit": None,
                    "status": "identity_only",
                    "page_number": None,
                    "source_quote": None,
                    "warnings": component.warnings,
                }
            )
        for quantity_type, field in present:
            rows.append(
                {
                    "document_id": experiment.document_id,
                    "sample_id": sample_id,
                    "component_index": index,
                    "name_raw": component.name_raw,
                    "name_normalized": component.name_normalized,
                    "abbreviation": component.abbreviation,
                    "role": component.role.value,
                    "quantity_type": quantity_type,
                    **_field_values(field),
                }
            )
    return rows


def _field_row(
    document_id: str,
    sample_id: Any,
    field_name: str,
    field: ExtractedField,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "sample_id": sample_id,
        "field_name": field_name,
        **_field_values(field),
    }


def _field_values(field: ExtractedField) -> dict[str, Any]:
    return {
        "raw_value": field.raw_value,
        "raw_unit": field.raw_unit,
        "normalized_value": field.normalized_value,
        "normalized_unit": field.normalized_unit,
        "status": field.status.value,
        "confidence": field.confidence,
        "pdf_page_index": field.pdf_page_index,
        "printed_page_label": field.printed_page_label,
        "page_number": field.page_number,
        "table_id": field.table_id,
        "source_quote": field.source_quote,
        "extraction_method": field.extraction_method,
        "warnings": field.warnings,
    }


def _status_counts(
    metadata: LiteratureMetadataExtraction,
    experiments: list[LiteratureExperimentExtraction],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    for value in metadata.__dict__.values():
        if isinstance(value, ExtractedField):
            counts[value.status.value] += 1
    for experiment in experiments:
        for field in (
            experiment.source_experiment_id,
            experiment.experiment_name,
            experiment.formulation_family,
            experiment.substrate_a,
            experiment.substrate_b,
            *experiment.process_conditions.values(),
            *experiment.characterization_results.values(),
            *experiment.test_conditions.values(),
        ):
            counts[field.status.value] += 1
        for component in experiment.components:
            for component_field in (
                component.mass,
                component.mass_fraction,
                component.molar_amount,
                component.equivalent_weight,
            ):
                if component_field is not None:
                    counts[component_field.status.value] += 1
    return counts


def _overview_rows(
    rows: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    documents = rows["Documents"]
    statuses = Counter(item["gpt56_review_status"] for item in documents)
    extracted_measurements = sum(
        item["status"] == "extracted" for item in rows["Measurements"]
    )
    return [
        {
            "metric": "document_count",
            "value": len(documents),
            "note": "真实提取并完成 GPT-5.6 评阅",
        },
        {
            "metric": "reviewed_sample_count",
            "value": len(rows["Samples"]),
            "note": "包含分层限制记录",
        },
        {
            "metric": "measurement_row_count",
            "value": len(rows["Measurements"]),
            "note": "全部测量字段",
        },
        {
            "metric": "extracted_measurement_count",
            "value": extracted_measurements,
            "note": "status=extracted",
        },
        {
            "metric": "formulation_component_row_count",
            "value": len(rows["Formulation_Components"]),
            "note": "含 identity-only 组分",
        },
        {"metric": "process_condition_count", "value": len(rows["Process_Conditions"]), "note": ""},
        {"metric": "test_condition_count", "value": len(rows["Test_Conditions"]), "note": ""},
        {
            "metric": "review_status_distribution",
            "value": json.dumps(statuses, ensure_ascii=False),
            "note": "详见 Documents 与 Review_Decisions",
        },
        {
            "metric": "data_boundary",
            "value": "AI-reviewed; not human-approved",
            "note": "评阅者为 GPT-5.6，保留机器原始产物",
        },
    ]


def write_workbook(
    output_path: Path,
    rows: dict[str, list[dict[str, Any]]],
) -> None:
    workbook = Workbook()
    if workbook.active is not None:
        workbook.remove(workbook.active)
    exporter = WorkbookExporter()
    for name in SHEETS:
        sheet = workbook.create_sheet(name)
        records = rows[name]
        headers = _headers(records)
        if not headers:
            sheet.append(["message"])
            sheet.append(["No records"])
            exporter.style_sheet(sheet, ["message"])
            continue
        sheet.append(headers)
        for record in records:
            sheet.append([_excel_value(record.get(header)) for header in headers])
        exporter.style_sheet(sheet, headers)
        _add_path_hyperlinks(sheet, headers)
        if "gpt56_review_status" in headers:
            _style_readiness(sheet, headers.index("gpt56_review_status") + 1)
    overview = workbook["Overview"]
    overview["A1"].font = Font(bold=True, color="FFFFFF")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    temporary.replace(output_path)


def validate_workbook(path: Path, *, expected_documents: int) -> None:
    workbook = load_workbook(path, read_only=True, data_only=False)
    missing = sorted(set(SHEETS) - set(workbook.sheetnames))
    if missing:
        raise ValueError(f"Missing workbook sheets: {missing}")
    if workbook["Documents"].max_row - 1 != expected_documents:
        raise ValueError("Document row count does not match the handoff manifest.")
    if workbook["Overview"].max_row < 2:
        raise ValueError("Overview sheet is empty.")


def _headers(records: list[dict[str, Any]]) -> list[str]:
    headers: list[str] = []
    for record in records:
        for key in record:
            if key not in headers:
                headers.append(key)
    return headers


def _excel_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _field_value(field: ExtractedField) -> Any:
    return field.normalized_value if field.normalized_value is not None else field.raw_value


def _add_path_hyperlinks(sheet: Any, headers: list[str]) -> None:
    path_columns = {
        index
        for index, header in enumerate(headers, start=1)
        if header.endswith("_path")
        or header
        in {
            "source_pdf",
            "machine_metadata",
            "machine_experiments",
            "machine_final_package",
            "reviewed_metadata",
            "reviewed_experiments",
            "review_report",
        }
    }
    for column in path_columns:
        for row in range(2, sheet.max_row + 1):
            cell = sheet.cell(row, column)
            if not isinstance(cell.value, str) or not cell.value:
                continue
            target = PROJECT_ROOT / cell.value
            cell.hyperlink = target.as_uri()
            cell.style = "Hyperlink"


def _style_readiness(sheet: Any, status_column: int) -> None:
    for row in range(2, sheet.max_row + 1):
        cell = sheet.cell(row, status_column)
        value = str(cell.value or "")
        if "database_candidate" in value:
            color = READY_FILL
        elif value.startswith("rejected") or value.startswith("rag_only"):
            color = REJECTED_FILL
        else:
            color = LIMITED_FILL
        cell.fill = PatternFill("solid", fgColor=color)


if __name__ == "__main__":
    raise SystemExit(main())
