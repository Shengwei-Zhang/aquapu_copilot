"""Review workbook and semantic validation reports for pilot v3."""

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v2 import (
    _excel_value,
    _flatten,
    _headers,
)

V3_SHEETS = (
    "Documents",
    "Sections",
    "Tables",
    "Table_Cells",
    "Experiment_Series",
    "Samples",
    "Materials",
    "Formulation_Components",
    "Procedures",
    "Procedure_Branches",
    "Procedure_Steps",
    "Test_Methods",
    "Measurements",
    "Categorical_Measurements",
    "Figures",
    "Figure_Data_Points",
    "Characterization_Observations",
    "Provenance",
    "Validation_Issues",
    "Review_Decisions",
    "Record_Lineage",
    "Gold_Validation",
)


def export_v3(
    packages: list[DocumentPackage],
    *,
    workbook_path: Path,
    evaluation_dir: Path,
    cell_validation: list[dict[str, Any]],
    completeness: list[dict[str, Any]],
    baseline_report: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if workbook_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite review data: {workbook_path}")
    _write_workbook(workbook_path, _rows(packages))
    report = build_v3_report(packages, cell_validation, completeness)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    (evaluation_dir / "unified_extraction_v3_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (evaluation_dir / "unified_extraction_v3_report.md").write_text(
        _markdown(report),
        encoding="utf-8",
    )
    _write_csv(evaluation_dir / "table_cell_validation.csv", cell_validation)
    _write_csv(evaluation_dir / "table_completeness_report.csv", completeness)
    gold_rows = [
        item.model_dump(mode="json") for package in packages for item in package.gold_validation
    ]
    _write_csv(evaluation_dir / "gold_validation_report.csv", gold_rows)
    _write_diff(
        evaluation_dir / "unified_extraction_v3_diff.csv",
        report,
        baseline_report or {},
    )
    return report


def build_v3_report(
    packages: list[DocumentPackage],
    cell_validation: list[dict[str, Any]],
    completeness: list[dict[str, Any]],
) -> dict[str, Any]:
    documents: dict[str, Any] = {}
    for package in packages:
        document_id = package.document.document_id
        gold = package.gold_validation
        doc_cells = [row for row in cell_validation if row["document_id"] == document_id]
        doc_complete = [row for row in completeness if row["document_id"] == document_id]
        material_steps = [
            step
            for procedure in package.procedures
            for step in procedure.steps
            if _mentions_material(step.action, package)
        ]
        counts = {
            "tables": len(package.tables),
            "table_cells": len(package.table_cells),
            "experiment_series": len(package.experiment_series),
            "samples": len(package.samples),
            "materials": len(package.materials),
            "formulation_components": len(package.formulation_components),
            "procedure_steps": sum(len(procedure.steps) for procedure in package.procedures),
            "procedure_steps_with_material_mentions": len(material_steps),
            "procedure_steps_with_material_links": sum(
                bool(step.material_ids) for step in material_steps
            ),
            "test_methods": len(package.test_methods),
            "measurements": len(package.measurements),
            "categorical_measurements": len(package.categorical_measurements),
            "thermal_measurements": sum(
                measurement.property_name in {"T5_pct_c", "T10_pct_c", "T50_pct_c", "Tmax_c"}
                for measurement in package.measurements
            ),
            "characterization_observations": len(package.characterization_observations),
            "validation_issues": len(package.validation_issues),
            "gold_assertions": len(gold),
            "gold_assertions_passed": sum(item.passed for item in gold),
            "deepseek_new_api_calls": 0,
        }
        structural = _structural_acceptance(package)
        cell_passed = all(row["validation_status"] == "passed" for row in doc_cells)
        completeness_passed = all(row["row_status"] == "passed" for row in doc_complete)
        gold_passed = bool(gold) and all(item.passed for item in gold)
        semantic = (
            cell_passed
            and completeness_passed
            and not any(
                issue.severity == "error"
                and issue.code
                in {
                    "cell_sample_mismatch",
                    "cell_property_mismatch",
                    "cell_value_mismatch",
                    "measurement_missing_cell",
                    "caption_number_as_data",
                    "table_row_incomplete",
                    "unsupported_value",
                }
                for issue in package.validation_issues
            )
        )
        documents[document_id] = {
            "filename": package.document.filename,
            "counts": counts,
            "procedure_material_link_rate": (
                counts["procedure_steps_with_material_links"] / len(material_steps)
                if material_steps
                else 1.0
            ),
            "table_cell_alignment_passed": cell_passed,
            "table_row_completeness_passed": completeness_passed,
            "gold_pass_rate": (counts["gold_assertions_passed"] / len(gold) if gold else 0.0),
            "structural_acceptance": structural,
            "semantic_acceptance": semantic,
            "gold_acceptance": gold_passed,
            "human_review_acceptance": False,
            "pilot_machine_ready": structural and semantic and gold_passed,
            "pilot_human_approved": False,
            "overall_acceptance": False,
            "validation_issue_codes": dict(
                Counter(issue.code for issue in package.validation_issues)
            ),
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
    machine_ready = all(document["pilot_machine_ready"] for document in documents.values())
    return {
        "schema_version": "unified-literature-semantic-gold-v3",
        "documents": documents,
        "acceptance": {
            "structural_acceptance": all(
                document["structural_acceptance"] for document in documents.values()
            ),
            "semantic_acceptance": all(
                document["semantic_acceptance"] for document in documents.values()
            ),
            "gold_acceptance": all(document["gold_acceptance"] for document in documents.values()),
            "human_review_acceptance": False,
            "pilot_machine_ready": machine_ready,
            "pilot_human_approved": False,
            "overall_acceptance": False,
            "all_acceptance_checks_passed": False,
        },
        "scope": {
            "processed_document_ids": [package.document.document_id for package in packages],
            "processed_document_count": len(packages),
            "other_documents_processed": False,
            "formal_database_imported": False,
            "model_training_started": False,
            "real_deepseek_api_calls": 0,
        },
    }


def _rows(packages: list[DocumentPackage]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {sheet: [] for sheet in V3_SHEETS}
    for package in packages:
        rows["Documents"].append(package.document.model_dump(mode="json"))
        rows["Sections"].extend(item.model_dump(mode="json") for item in package.sections)
        rows["Tables"].extend(item.model_dump(mode="json") for item in package.tables)
        rows["Table_Cells"].extend(item.model_dump(mode="json") for item in package.table_cells)
        rows["Experiment_Series"].extend(
            item.model_dump(mode="json") for item in package.experiment_series
        )
        rows["Samples"].extend(_flatten(item.model_dump(mode="json")) for item in package.samples)
        rows["Materials"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.materials
        )
        rows["Formulation_Components"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.formulation_components
        )
        for procedure in package.procedures:
            rows["Procedures"].append(procedure.model_dump(mode="json", exclude={"steps"}))
            rows["Procedure_Steps"].extend(
                _flatten(step.model_dump(mode="json")) for step in procedure.steps
            )
        rows["Procedure_Branches"].extend(
            item.model_dump(mode="json") for item in package.procedure_branches
        )
        rows["Test_Methods"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.test_methods
        )
        rows["Measurements"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.measurements
        )
        rows["Categorical_Measurements"].extend(
            item.model_dump(mode="json") for item in package.categorical_measurements
        )
        for figure in package.figures:
            rows["Figures"].append(figure.model_dump(mode="json", exclude={"data_points"}))
            rows["Figure_Data_Points"].extend(
                _flatten(point.model_dump(mode="json")) for point in figure.data_points
            )
        rows["Characterization_Observations"].extend(
            _flatten(item.model_dump(mode="json")) for item in package.characterization_observations
        )
        rows["Provenance"].extend(item.model_dump(mode="json") for item in package.provenance)
        rows["Validation_Issues"].extend(
            item.model_dump(mode="json") for item in package.validation_issues
        )
        rows["Review_Decisions"].extend(
            item.model_dump(mode="json") for item in package.review_decisions
        )
        rows["Record_Lineage"].extend(
            item.model_dump(mode="json") for item in package.record_lineage
        )
        rows["Gold_Validation"].extend(
            item.model_dump(mode="json") for item in package.gold_validation
        )
    return rows


def _write_workbook(
    path: Path,
    rows: dict[str, list[dict[str, Any]]],
) -> None:
    workbook = Workbook()
    if workbook.active is not None:
        workbook.remove(workbook.active)
    for name in V3_SHEETS:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    temporary.replace(path)


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = _headers(records)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (dict, list))
                        else value
                    )
                    for key, value in record.items()
                }
            )


def _write_diff(
    path: Path,
    report: dict[str, Any],
    baseline: dict[str, Any],
) -> None:
    records: list[dict[str, Any]] = []
    for document_id, current in report["documents"].items():
        previous = baseline.get("documents", {}).get(document_id, {})
        previous_counts = previous.get("counts", {})
        for metric, after in current["counts"].items():
            before = previous_counts.get(metric, 0)
            records.append(
                {
                    "document_id": document_id,
                    "metric": metric,
                    "before_v2": before,
                    "after_v3": after,
                    "delta": after - before
                    if isinstance(after, (int, float)) and isinstance(before, (int, float))
                    else None,
                }
            )
    _write_csv(path, records)


def _structural_acceptance(package: DocumentPackage) -> bool:
    structural_codes = {
        "duplicate_primary_key",
        "orphan_measurement_sample",
        "orphan_component_sample",
        "orphan_test_method",
        "orphan_provenance",
        "orphan_lineage",
        "orphan_table_reference",
        "orphan_figure_reference",
    }
    return not any(
        issue.severity == "error" and issue.code in structural_codes
        for issue in package.validation_issues
    )


def _mentions_material(action: str, package: DocumentPackage) -> bool:
    normalized = action.casefold()
    return any(
        value and value.casefold() in normalized
        for material in package.materials
        for value in (
            material.canonical_name,
            material.abbreviation,
            material.name_raw,
        )
    )


def _markdown(report: dict[str, Any]) -> str:
    acceptance = report["acceptance"]
    lines = [
        "# Unified Literature Extraction — Semantic Correction v3",
        "",
        f"- structural_acceptance: `{acceptance['structural_acceptance']}`",
        f"- semantic_acceptance: `{acceptance['semantic_acceptance']}`",
        f"- gold_acceptance: `{acceptance['gold_acceptance']}`",
        f"- human_review_acceptance: `{acceptance['human_review_acceptance']}`",
        f"- pilot_machine_ready: `{acceptance['pilot_machine_ready']}`",
        f"- overall_acceptance: `{acceptance['overall_acceptance']}`",
        "",
    ]
    for document_id, document in report["documents"].items():
        lines.extend(
            [
                f"## {document_id}",
                "",
                *[f"- {key}: {value}" for key, value in document["counts"].items()],
                f"- gold_pass_rate: {document['gold_pass_rate']:.2%}",
                (f"- procedure_material_link_rate: {document['procedure_material_link_rate']:.2%}"),
                "",
            ]
        )
    lines.extend(
        [
            "## Scope",
            "",
            "- Exactly two pilot documents were processed.",
            "- No formal database import was performed.",
            "- No model training was performed.",
            "- No real DeepSeek API call was performed.",
        ]
    )
    return "\n".join(lines) + "\n"
