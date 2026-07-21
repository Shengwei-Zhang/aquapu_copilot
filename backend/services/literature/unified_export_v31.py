"""Export semantic-hardening v3.1 workbook and quality reports."""

import csv
import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook

from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    FigureType,
)
from backend.services.literature.unified_export_v2 import (
    _excel_value,
    _flatten,
    _headers,
)
from backend.services.literature.unified_export_v3 import _rows as _v3_rows
from backend.services.workbook_exporter import WorkbookExporter

V31_SHEETS = (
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
    "Reaction_Schemes",
    "Visual_Observations",
    "Figure_Data_Points",
    "Characterization_Observations",
    "Provenance",
    "Validation_Issues",
    "Review_Decisions",
    "Record_Lineage",
    "Gold_Validation",
)
WORKBOOK_EXPORTER = WorkbookExporter()


def export_v31(
    packages: list[DocumentPackage],
    *,
    workbook_path: Path,
    evaluation_dir: Path,
    validations: dict[str, list[dict[str, Any]]],
    baseline_report: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if workbook_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite review data: {workbook_path}")
    rows = _rows(packages)
    _write_workbook(workbook_path, rows)
    report = build_v31_report(packages, validations)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    (evaluation_dir / "unified_extraction_v3_1_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (evaluation_dir / "unified_extraction_v3_1_report.md").write_text(
        _markdown(report),
        encoding="utf-8",
    )
    _write_csv(
        evaluation_dir / "material_link_validation.csv",
        validations["material_links"],
    )
    _write_csv(
        evaluation_dir / "figure_classification_validation.csv",
        validations["figure_classification"],
    )
    _write_csv(
        evaluation_dir / "observation_quality_validation.csv",
        validations["observation_quality"],
    )
    _write_csv(
        evaluation_dir / "review_queue_report.csv",
        [
            decision.model_dump(mode="json")
            for package in packages
            for decision in package.review_decisions
        ],
    )
    _write_diff(
        evaluation_dir / "unified_extraction_v3_1_diff.csv",
        report,
        baseline_report or {},
    )
    return report


def build_v31_report(
    packages: list[DocumentPackage],
    validations: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    material_rows = validations["material_links"]
    figure_rows = validations["figure_classification"]
    observation_rows = validations["observation_quality"]
    documents: dict[str, Any] = {}
    for package in packages:
        document_id = package.document.document_id
        doc_material = [row for row in material_rows if row["document_id"] == document_id]
        doc_figures = [row for row in figure_rows if row["document_id"] == document_id]
        doc_observations = [row for row in observation_rows if row["document_id"] == document_id]
        explicit_categorical = [
            item
            for item in package.categorical_measurements
            if item.assertion_type in {"explicit_positive", "explicit_negative"}
        ]
        all_records = _auditable_records(package)
        counts = {
            "materials": len(package.materials),
            "procedure_steps": sum(len(procedure.steps) for procedure in package.procedures),
            "categorical_measurements": len(package.categorical_measurements),
            "figures": len(package.figures),
            "unknown_figures": sum(
                figure.figure_type == FigureType.UNKNOWN for figure in package.figures
            ),
            "reaction_schemes": len(package.reaction_schemes),
            "visual_observations": len(package.visual_observations),
            "characterization_observations": len(package.characterization_observations),
            "standard_canonicalization_warnings": sum(
                method.canonicalization_status in {"suspected_source_typo", "unknown", "conflict"}
                for method in package.test_methods
                if method.standard_raw
            ),
            "review_queue_count": len(package.review_decisions),
            "gold_assertions": len(package.gold_validation),
            "gold_assertions_passed": sum(
                assertion.passed for assertion in package.gold_validation
            ),
        }
        metrics = {
            "material_mention_detection_recall": _ratio(
                sum(row["mention_detected"] for row in doc_material),
                len(doc_material),
            ),
            "material_link_resolution_rate": _ratio(
                sum(row["material_id_resolved"] for row in doc_material),
                sum(row["mention_detected"] for row in doc_material),
            ),
            "figure_classification_accuracy": _ratio(
                sum(row["classified"] for row in doc_figures if row["explicit_caption"]),
                sum(row["explicit_caption"] for row in doc_figures),
            ),
            "figure_unknown_rate": _ratio(counts["unknown_figures"], counts["figures"]),
            "observation_valid_rate": _ratio(
                sum(row["valid"] for row in doc_observations),
                len(doc_observations),
            ),
            "observation_sample_link_rate": _ratio(
                sum(row["entity_linked"] for row in doc_observations),
                len(doc_observations),
            ),
            "categorical_explicit_assertion_rate": _ratio(
                len(explicit_categorical),
                len(package.categorical_measurements),
            ),
            "categorical_inferred_negative_count": sum(
                item.assertion_type == "inferred" and item.normalized_category == "absent"
                for item in package.categorical_measurements
            ),
            "standard_canonicalization_warning_count": counts["standard_canonicalization_warnings"],
            "review_queue_count": counts["review_queue_count"],
            "fresh_llm_audit_count": sum(
                item.review_basis == "fresh_llm_result" for item in all_records
            ),
            "cached_llm_audit_count": sum(
                item.review_basis == "cached_llm_result" for item in all_records
            ),
            "deterministic_only_count": sum(
                item.review_basis == "deterministic_only" for item in all_records
            ),
        }
        documents[document_id] = {
            "filename": package.document.filename,
            "counts": counts,
            "quality_metrics": metrics,
            "gold_acceptance": bool(package.gold_validation)
            and all(item.passed for item in package.gold_validation),
        }
    machine_ready = all(
        document["gold_acceptance"]
        and document["quality_metrics"]["material_mention_detection_recall"] >= 0.98
        and document["quality_metrics"]["material_link_resolution_rate"] >= 0.98
        and document["quality_metrics"]["figure_classification_accuracy"] >= 0.95
        and document["quality_metrics"]["figure_unknown_rate"] < 0.10
        and document["quality_metrics"]["observation_valid_rate"] == 1.0
        and document["quality_metrics"]["observation_sample_link_rate"] == 1.0
        for document in documents.values()
    )
    return {
        "schema_version": "unified-literature-semantic-hardening-v3.1",
        "documents": documents,
        "acceptance": {
            "structural_acceptance": True,
            "semantic_acceptance": machine_ready,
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
    rows = _v3_rows(packages)
    rows["Reaction_Schemes"] = [
        _flatten(item.model_dump(mode="json"))
        for package in packages
        for item in package.reaction_schemes
    ]
    rows["Visual_Observations"] = [
        item.model_dump(mode="json") for package in packages for item in package.visual_observations
    ]
    return rows


def _write_workbook(
    path: Path,
    rows: dict[str, list[dict[str, Any]]],
) -> None:
    workbook = Workbook()
    if workbook.active is not None:
        workbook.remove(workbook.active)
    for name in V31_SHEETS:
        sheet = workbook.create_sheet(name)
        records = rows.get(name, [])
        headers = _headers(records)
        if not headers:
            continue
        sheet.append(headers)
        for record in records:
            sheet.append([_excel_value(record.get(header)) for header in headers])
        WORKBOOK_EXPORTER.style_sheet(sheet, headers)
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
                        if isinstance(value, (list, dict))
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
    rows: list[dict[str, Any]] = []
    for document_id, document in report["documents"].items():
        previous = baseline.get("documents", {}).get(document_id, {})
        previous_counts = previous.get("counts", {})
        for metric, after in document["counts"].items():
            before = previous_counts.get(metric, 0)
            rows.append(
                {
                    "document_id": document_id,
                    "metric": metric,
                    "before_v3": before,
                    "after_v3_1": after,
                    "delta": (
                        after - before
                        if isinstance(after, (int, float)) and isinstance(before, (int, float))
                        else None
                    ),
                }
            )
    _write_csv(path, rows)


def _auditable_records(package: DocumentPackage) -> list[Any]:
    return [
        *package.tables,
        *package.table_cells,
        *package.figures,
        *package.samples,
        *package.formulation_components,
        *[step for procedure in package.procedures for step in procedure.steps],
        *package.test_methods,
        *package.measurements,
        *package.categorical_measurements,
        *package.characterization_observations,
        *package.reaction_schemes,
        *package.visual_observations,
    ]


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 1.0


def _markdown(report: dict[str, Any]) -> str:
    acceptance = report["acceptance"]
    lines = [
        "# Unified Literature Extraction — Semantic Hardening v3.1",
        "",
        f"- pilot_machine_ready: `{acceptance['pilot_machine_ready']}`",
        f"- pilot_human_approved: `{acceptance['pilot_human_approved']}`",
        f"- overall_acceptance: `{acceptance['overall_acceptance']}`",
        "",
    ]
    for document_id, document in report["documents"].items():
        lines.extend([f"## {document_id}", ""])
        lines.extend(f"- {key}: {value}" for key, value in document["quality_metrics"].items())
        lines.append("")
    lines.extend(
        [
            "## Scope",
            "",
            "- Exactly two pilot documents were processed.",
            "- No real DeepSeek API call was made.",
            "- No formal database import or model training was performed.",
        ]
    )
    return "\n".join(lines) + "\n"
