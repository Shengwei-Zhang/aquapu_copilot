"""Excel review workbook and evaluation reports for unified v1."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import Workbook

from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.workbook_exporter import WorkbookExporter

SHEETS = (
    "Documents",
    "Sections",
    "Experiment_Series",
    "Samples",
    "Materials",
    "Formulation_Components",
    "Procedures",
    "Procedure_Steps",
    "Test_Methods",
    "Measurements",
    "Figures",
    "Figure_Data_Points",
    "Characterization_Observations",
    "Provenance",
    "Validation_Issues",
    "Review_Decisions",
)
WORKBOOK_EXPORTER = WorkbookExporter()


def export_unified_review(
    packages: list[DocumentPackage],
    *,
    workbook_path: Path,
    report_json_path: Path,
    report_markdown_path: Path,
    force: bool = False,
) -> dict[str, Any]:
    if workbook_path.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite possible human review data: {workbook_path}"
        )
    workbook_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _workbook_rows(packages)
    workbook = Workbook()
    active_sheet = workbook.active
    if active_sheet is not None:
        workbook.remove(active_sheet)
    for sheet_name in SHEETS:
        sheet = workbook.create_sheet(sheet_name)
        records = rows[sheet_name]
        headers = _headers(records)
        if headers:
            sheet.append(headers)
            for record in records:
                sheet.append([_excel_value(record.get(header)) for header in headers])
            WORKBOOK_EXPORTER.style_sheet(sheet, headers)
    temporary = workbook_path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    temporary.replace(workbook_path)

    report = build_unified_report(packages)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_markdown_path.write_text(_markdown_report(report), encoding="utf-8")
    return report


def build_unified_report(packages: list[DocumentPackage]) -> dict[str, Any]:
    documents: dict[str, Any] = {}
    for package in packages:
        counts = {
            "sections": len(package.sections),
            "experiment_series": len(package.experiment_series),
            "samples": len(package.samples),
            "materials": len(package.materials),
            "formulation_components": len(package.formulation_components),
            "procedures": len(package.procedures),
            "procedure_steps": sum(len(item.steps) for item in package.procedures),
            "test_methods": len(package.test_methods),
            "measurements": len(package.measurements),
            "figures": len(package.figures),
            "figure_data_points": sum(len(item.data_points) for item in package.figures),
            "characterization_observations": len(
                package.characterization_observations
            ),
            "provenance": len(package.provenance),
            "validation_issues": len(package.validation_issues),
            "failed_deepseek_tasks": sum(
                not task.success for task in package.extraction_tasks
            ),
        }
        error_codes = Counter(issue.code for issue in package.validation_issues)
        documents[package.document.document_id] = {
            "filename": package.document.filename,
            "counts": counts,
            "error_codes": dict(error_codes),
            "missing_items": _missing_items(package),
            "manual_review_checklist": _review_checklist(package),
            "acceptance": _acceptance(package),
        }
    return {
        "schema_version": "unified-multimodal-v1",
        "documents": documents,
        "all_acceptance_checks_passed": all(
            all(item["acceptance"].values()) for item in documents.values()
        ),
    }


def _workbook_rows(
    packages: list[DocumentPackage],
) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {sheet: [] for sheet in SHEETS}
    for package in packages:
        rows["Documents"].append(package.document.model_dump(mode="json"))
        rows["Sections"].extend(item.model_dump(mode="json") for item in package.sections)
        rows["Experiment_Series"].extend(
            item.model_dump(mode="json") for item in package.experiment_series
        )
        rows["Samples"].extend(
            _flatten_evidence(item.model_dump(mode="json")) for item in package.samples
        )
        rows["Materials"].extend(
            _flatten_evidence(item.model_dump(mode="json")) for item in package.materials
        )
        rows["Formulation_Components"].extend(
            _flatten_evidence(item.model_dump(mode="json"))
            for item in package.formulation_components
        )
        for procedure in package.procedures:
            record = procedure.model_dump(mode="json", exclude={"steps"})
            rows["Procedures"].append(record)
            rows["Procedure_Steps"].extend(
                _flatten_evidence(item.model_dump(mode="json"))
                for item in procedure.steps
            )
        rows["Test_Methods"].extend(
            _flatten_evidence(item.model_dump(mode="json"))
            for item in package.test_methods
        )
        rows["Measurements"].extend(
            _flatten_evidence(item.model_dump(mode="json"))
            for item in package.measurements
        )
        for figure in package.figures:
            rows["Figures"].append(
                figure.model_dump(mode="json", exclude={"data_points"})
            )
            rows["Figure_Data_Points"].extend(
                _flatten_evidence(item.model_dump(mode="json"))
                for item in figure.data_points
            )
        rows["Characterization_Observations"].extend(
            _flatten_evidence(item.model_dump(mode="json"))
            for item in package.characterization_observations
        )
        rows["Provenance"].extend(
            _flatten_evidence(item.model_dump(mode="json"))
            for item in package.provenance
        )
        rows["Validation_Issues"].extend(
            item.model_dump(mode="json") for item in package.validation_issues
        )
        rows["Review_Decisions"].extend(
            item.model_dump(mode="json") for item in package.review_decisions
        )
    return rows


def _flatten_evidence(record: dict[str, Any]) -> dict[str, Any]:
    evidence = record.pop("evidence", None)
    if isinstance(evidence, dict):
        record.update({f"evidence_{key}": value for key, value in evidence.items()})
    elif isinstance(evidence, list):
        record["evidence"] = evidence
    return record


def _headers(records: list[dict[str, Any]]) -> list[str]:
    headers: list[str] = []
    for record in records:
        for key in record:
            if key not in headers:
                headers.append(key)
    return headers


def _excel_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        return "".join(character for character in value if ord(character) >= 32)
    return value


def _missing_items(package: DocumentPackage) -> list[str]:
    missing: list[str] = []
    if package.document.missing_supporting_references:
        missing.append("supporting_information_pdf")
    if not package.extraction_tasks:
        missing.append("deepseek_task_results")
    if any(not table.column_count_valid for table in package.tables):
        missing.append("valid_table_column_reconstruction")
    return missing


def _review_checklist(package: DocumentPackage) -> list[str]:
    checklist = [
        f"Review {len(package.samples)} sample identities and cross-table links.",
        f"Review {len(package.measurements)} measurements, units, and conditions.",
        f"Review {len(package.procedures)} synthesis procedure(s) against source figures.",
    ]
    if package.document.missing_supporting_references:
        checklist.append("Provide and review the referenced Supporting Information PDF.")
    if any(not task.success for task in package.extraction_tasks):
        checklist.append("Reprocess failed DeepSeek tasks; no mock output was substituted.")
    if any(point.estimated for figure in package.figures for point in figure.data_points):
        checklist.append("Approve or reject all chart-estimated values.")
    checklist.extend(
        f"Resolve {issue.code}: {issue.message}"
        for issue in package.validation_issues
        if issue.severity in {"error", "warning"}
    )
    return checklist


def _acceptance(package: DocumentPackage) -> dict[str, bool]:
    codes = {sample.sample_code for sample in package.samples}
    if package.document.document_id == "LIT-BF8CB545F1A3":
        expected = {
            *(f"WPU{index}" for index in range(6, 11)),
            *(f"WPU{index}" for index in range(21, 26)),
            *(f"WPU{index}" for index in range(36, 41)),
        }
        return {
            "only_expected_samples": codes == expected,
            "three_series_linked": len(package.experiment_series) == 3,
            "all_samples_cross_table_linked": all(
                len({evidence.table_id for evidence in sample.evidence}) >= 2
                for sample in package.samples
            ),
            "variable_formulations_linked": len(
                package.formulation_components
            ) == 15,
            "result_tables_extracted": len(package.measurements) == 90,
            "figure_2_2_is_procedure": any(
                "2.2" in figure.figure_label
                for procedure in package.procedures
                for figure_id in procedure.source_figure_ids
                for figure in package.figures
                if figure.figure_id == figure_id
            ),
            "test_methods_not_series": all(
                "method" not in series.name.casefold()
                for series in package.experiment_series
            ),
        }
    table3_ids = {
        table.table_id for table in package.tables if "TABLE-3" in table.table_id
    }
    table3_measurements = [
        item for item in package.measurements if item.evidence.table_id in table3_ids
    ]
    figure4 = [
        figure
        for figure in package.figures
        if figure.figure_label.casefold().startswith("figure 4")
    ]
    return {
        "only_psa1_to_psa4": codes == {"PSA1", "PSA2", "PSA3", "PSA4"},
        "table_1_formulation_linked": any(
            "TABLE-1" in (item.evidence.table_id or "")
            for item in package.formulation_components
        ),
        "figure_2_is_procedure": any(
            "Figure 2" in figure.figure_label
            for procedure in package.procedures
            for figure_id in procedure.source_figure_ids
            for figure in package.figures
            if figure.figure_id == figure_id
        ),
        "table_2_structure_linked": any(
            "TABLE-2" in (item.evidence.table_id or "")
            for item in package.measurements
        ),
        "table_3_has_24_measurements": len(table3_measurements) == 24,
        "figure_4_has_no_duplicate_values": bool(figure4)
        and all(figure.validation_only and not figure.data_points for figure in figure4),
        "temperatures_separated": {
            item.temperature_c for item in table3_measurements
        } == {25.0, 60.0},
        "supporting_information_recognized": bool(
            package.document.missing_supporting_references
        ),
        "peer_review_text_audited": any(
            issue.code in {
                "duplicate_text_layer_removed",
                "duplicate_text_audit_completed",
            }
            for issue in package.validation_issues
        ),
    }


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Unified Multimodal Literature Extraction Report",
        "",
        f"Schema: `{report['schema_version']}`",
        f"All acceptance checks passed: `{report['all_acceptance_checks_passed']}`",
    ]
    for document_id, item in report["documents"].items():
        lines.extend(["", f"## {document_id}", "", f"File: `{item['filename']}`", ""])
        lines.append("### Entity counts")
        lines.extend(
            f"- {name}: {count}" for name, count in item["counts"].items()
        )
        lines.extend(["", "### Acceptance"])
        lines.extend(
            f"- [{'x' if passed else ' '}] {name}"
            for name, passed in item["acceptance"].items()
        )
        lines.extend(["", "### Missing items"])
        lines.extend(
            [f"- {value}" for value in item["missing_items"]] or ["- None"]
        )
        lines.extend(["", "### Human review"])
        lines.extend(f"- {value}" for value in item["manual_review_checklist"])
    lines.append("")
    return "\n".join(lines)
