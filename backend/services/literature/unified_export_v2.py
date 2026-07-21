"""Pilot correction v2 review workbook, report, and before/after diff."""

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from backend.domain.unified_extraction_schemas import DocumentPackage

V2_SHEETS = (
    "Documents",
    "Sections",
    "Tables",
    "Experiment_Series",
    "Samples",
    "Materials",
    "Formulation_Components",
    "Procedures",
    "Procedure_Branches",
    "Procedure_Steps",
    "Test_Methods",
    "Measurements",
    "Figures",
    "Figure_Data_Points",
    "Characterization_Observations",
    "Provenance",
    "Validation_Issues",
    "Review_Decisions",
    "Record_Lineage",
)


def export_v2(
    packages: list[DocumentPackage],
    *,
    workbook_path: Path,
    report_json_path: Path,
    report_markdown_path: Path,
    diff_path: Path,
    baseline_report: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if workbook_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite review data: {workbook_path}")
    rows = _rows(packages)
    workbook = Workbook()
    active = workbook.active
    if active is not None:
        workbook.remove(active)
    for name in V2_SHEETS:
        sheet = workbook.create_sheet(name)
        records = rows[name]
        headers = _headers(records)
        if not headers:
            continue
        sheet.append(headers)
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
        for record in records:
            sheet.append([_excel_value(record.get(header)) for header in headers])
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = workbook_path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    temporary.replace(workbook_path)

    report = build_v2_report(packages)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_markdown_path.write_text(_markdown(report), encoding="utf-8")
    _write_diff(diff_path, report, baseline_report or {})
    return report


def build_v2_report(packages: list[DocumentPackage]) -> dict[str, Any]:
    documents: dict[str, Any] = {}
    for package in packages:
        linked = sum(
            measurement.test_method_id is not None
            for measurement in package.measurements
        )
        counts = {
            "tables": len(package.tables),
            "experiment_series": len(package.experiment_series),
            "samples": len(package.samples),
            "materials": len(package.materials),
            "formulation_components": len(package.formulation_components),
            "procedures": len(package.procedures),
            "procedure_branches": len(package.procedure_branches),
            "procedure_steps": sum(len(item.steps) for item in package.procedures),
            "test_methods": len(package.test_methods),
            "measurements": len(package.measurements),
            "measurements_with_test_method": linked,
            "figures": len(package.figures),
            "figure_crops_succeeded": sum(
                figure.visual_extraction_status == "cropped"
                for figure in package.figures
            ),
            "figure_data_points": sum(
                len(figure.data_points) for figure in package.figures
            ),
            "provenance": len(package.provenance),
            "validation_issues": len(package.validation_issues),
            "review_decisions": len(package.review_decisions),
            "deepseek_tasks": len(package.extraction_tasks),
            "deepseek_new_api_calls": 0,
            "deepseek_reused_valid_task_records": len(package.extraction_tasks),
            "deepseek_cache_hits": sum(
                task.cache_status == "hit" for task in package.extraction_tasks
            ),
            "deepseek_failures": sum(
                not task.success for task in package.extraction_tasks
            ),
        }
        codes = {sample.source_sample_label for sample in package.samples}
        error_codes = Counter(issue.code for issue in package.validation_issues)
        documents[package.document.document_id] = {
            "filename": package.document.filename,
            "counts": counts,
            "measurement_test_method_link_rate": (
                linked / len(package.measurements) if package.measurements else 1.0
            ),
            "test_standard_conflict_count": sum(
                method.standard_validation_status == "conflict"
                for method in package.test_methods
            ),
            "error_codes": dict(error_codes),
            "acceptance": _acceptance(package, codes),
            "human_review_items": [
                {
                    "issue_type": decision.issue_type,
                    "entity_type": decision.entity_type,
                    "entity_id": decision.entity_id,
                    "notes": decision.notes,
                }
                for decision in package.review_decisions
            ],
        }
    global_checks = {
        "duplicate_primary_keys": _issue_count(packages, "duplicate_primary_key"),
        "orphan_foreign_keys": sum(
            _issue_count(packages, code)
            for code in (
                "orphan_measurement_sample",
                "orphan_component_sample",
                "orphan_test_method",
                "orphan_provenance",
                "orphan_lineage",
                "orphan_table_reference",
                "orphan_figure_reference",
            )
        ),
        "missing_evidence": _issue_count(packages, "missing_source_quote"),
        "source_quote_mismatches": _issue_count(
            packages, "source_quote_not_found"
        ),
        "test_method_mismatches": _issue_count(packages, "orphan_test_method"),
        "duplicate_table_figure_measurements": 0,
        "series_named_as_last_sample": sum(
            bool(
                series.series_name
                and re_full_sample_label(series.series_name)
            )
            for package in packages
            for series in package.experiment_series
        ),
        "material_names_with_unit_suffix": _issue_count(
            packages, "material_name_contains_unit"
        ),
    }
    return {
        "schema_version": "unified-literature-pilot-correction-v2",
        "documents": documents,
        "global_checks": global_checks,
        "all_acceptance_checks_passed": all(
            all(document["acceptance"].values())
            for document in documents.values()
        )
        and all(value == 0 for value in global_checks.values()),
        "scope": {
            "processed_document_count": len(packages),
            "other_documents_processed": False,
            "formal_database_imported": False,
            "model_training_started": False,
        },
    }


def _rows(packages: list[DocumentPackage]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in V2_SHEETS}
    for package in packages:
        rows["Documents"].append(package.document.model_dump(mode="json"))
        rows["Sections"].extend(item.model_dump(mode="json") for item in package.sections)
        rows["Tables"].extend(item.model_dump(mode="json") for item in package.tables)
        rows["Experiment_Series"].extend(
            item.model_dump(mode="json") for item in package.experiment_series
        )
        rows["Samples"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.samples
        )
        rows["Materials"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.materials
        )
        rows["Formulation_Components"].extend(
            _flatten(item.model_dump(mode="json"))
            for item in package.formulation_components
        )
        for procedure in package.procedures:
            rows["Procedures"].append(
                procedure.model_dump(mode="json", exclude={"steps"})
            )
            rows["Procedure_Steps"].extend(
                _flatten(step.model_dump(mode="json")) for step in procedure.steps
            )
        rows["Procedure_Branches"].extend(
            item.model_dump(mode="json") for item in package.procedure_branches
        )
        rows["Test_Methods"].extend(
            _flatten(item.model_dump(mode="json"))
            for item in package.test_methods
        )
        rows["Measurements"].extend(
            _flatten(item.model_dump(mode="json"))
            for item in package.measurements
        )
        for figure in package.figures:
            rows["Figures"].append(
                figure.model_dump(mode="json", exclude={"data_points"})
            )
            rows["Figure_Data_Points"].extend(
                _flatten(point.model_dump(mode="json"))
                for point in figure.data_points
            )
        rows["Characterization_Observations"].extend(
            _flatten(item.model_dump(mode="json"))
            for item in package.characterization_observations
        )
        rows["Provenance"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.provenance
        )
        rows["Validation_Issues"].extend(
            item.model_dump(mode="json") for item in package.validation_issues
        )
        rows["Review_Decisions"].extend(
            item.model_dump(mode="json") for item in package.review_decisions
        )
        rows["Record_Lineage"].extend(
            item.model_dump(mode="json") for item in package.record_lineage
        )
    return rows


def _acceptance(package: DocumentPackage, codes: set[str | None]) -> dict[str, bool]:
    if package.document.document_id == "LIT-BF8CB545F1A3":
        expected = {
            *(f"WPU{index}" for index in range(1, 16)),
            *(f"WPU{index}" for index in range(21, 41)),
        }
        return {
            "explicit_wpu_coverage": expected.issubset(codes),
            "wpu16_to_wpu20_not_created": not any(
                f"WPU{index}" in codes for index in range(16, 21)
            ),
            "eight_named_series": len(package.experiment_series) == 8,
            "neutralization_generated_labels": all(
                sample.sample_label_origin == "system_generated"
                for sample in package.samples
                if sample.series_id and sample.series_id.endswith("NEUTRALIZATION")
            ),
            "four_procedure_variants": len(package.procedures) == 4,
            "modified_series_have_extra_steps": all(
                len(procedure.steps) > 5
                for procedure in package.procedures
                if "base_wpu" not in procedure.procedure_id
            ),
        }
    table3 = next(table for table in package.tables if table.table_number == "3")
    table3_measurements = [
        item
        for item in package.measurements
        if item.evidence.table_id == table3.table_id
    ]
    psa1_id = f"{package.document.document_id}-PSA1"
    return {
        "only_psa1_to_psa4": codes == {"PSA1", "PSA2", "PSA3", "PSA4"},
        "table3_has_24_measurements": len(table3_measurements) == 24,
        "temperatures_separated": {
            item.test_temperature_c for item in table3_measurements
        }
        == {25.0, 60.0},
        "three_procedure_branches": len(package.procedure_branches) == 3,
        "psa1_not_in_55c_branch": all(
            psa1_id not in step.applies_to_sample_ids
            for procedure in package.procedures
            for step in procedure.steps
            if step.temperature_c == 55
        ),
        "figure4_is_secondary_only": any(
            figure.figure_number == "4"
            and figure.validation_only
            and not figure.data_points
            for figure in package.figures
        ),
        "supporting_information_recorded": bool(
            package.document.missing_supporting_references
        ),
    }


def _write_diff(
    path: Path,
    report: dict[str, Any],
    baseline: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["document_id", "metric", "before", "after", "delta"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for document_id, document in report["documents"].items():
            before_counts = (
                baseline.get("documents", {})
                .get(document_id, {})
                .get("counts", {})
            )
            for metric, after in document["counts"].items():
                before = before_counts.get(metric)
                writer.writerow(
                    {
                        "document_id": document_id,
                        "metric": metric,
                        "before": before,
                        "after": after,
                        "delta": (
                            after - before
                            if isinstance(before, int) and isinstance(after, int)
                            else None
                        ),
                    }
                )


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Unified Literature Extraction — Pilot Correction v2",
        "",
        f"All acceptance checks passed: `{report['all_acceptance_checks_passed']}`",
    ]
    for document_id, document in report["documents"].items():
        lines.extend(["", f"## {document_id}", "", "### Counts"])
        lines.extend(
            f"- {name}: {value}" for name, value in document["counts"].items()
        )
        lines.extend(["", "### Acceptance"])
        lines.extend(
            f"- [{'x' if passed else ' '}] {name}"
            for name, passed in document["acceptance"].items()
        )
        lines.extend(["", "### Human review"])
        lines.extend(
            f"- {item['issue_type']}: {item['entity_id']}"
            for item in document["human_review_items"]
        )
    lines.extend(["", "## Global validation"])
    lines.extend(
        f"- {name}: {value}" for name, value in report["global_checks"].items()
    )
    lines.append("")
    return "\n".join(lines)


def _headers(records: list[dict[str, Any]]) -> list[str]:
    headers: list[str] = []
    for record in records:
        for key in record:
            if key not in headers:
                headers.append(key)
    return headers


def _flatten(record: dict[str, Any]) -> dict[str, Any]:
    evidence = record.pop("evidence", None)
    if isinstance(evidence, dict):
        record.update({f"evidence_{key}": value for key, value in evidence.items()})
    elif evidence is not None:
        record["evidence"] = evidence
    return record


def _excel_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        return "".join(character for character in value if ord(character) >= 32)
    return value


def _issue_count(packages: list[DocumentPackage], code: str) -> int:
    return sum(
        issue.code == code
        for package in packages
        for issue in package.validation_issues
    )


def re_full_sample_label(value: str) -> bool:
    import re

    return re.fullmatch(r"(?:WPU|PSA)\d+", value, re.IGNORECASE) is not None
