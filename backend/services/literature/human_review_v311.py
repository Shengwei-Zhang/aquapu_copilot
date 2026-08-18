"""Core-unit human review workbook, inheritance, and approval gates."""

import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import (
    DataReleaseState,
    DocumentPackage,
    HumanReviewState,
    ReviewPriority,
)
from backend.services.workbook_exporter import WorkbookExporter

REVIEW_STATUSES = tuple(item.value for item in HumanReviewState)
PRIORITIES = tuple(item.value for item in ReviewPriority)
SHEET_NAMES = (
    "Metadata",
    "Review_Summary",
    "Document_Review",
    "Core_Review_Units",
    "Table_Review",
    "Procedure_Branch_Review",
    "Test_Method_Review",
    "Figure_Review",
    "Observation_Review",
    "Exception_Review",
    "Measurement_Detail",
    "Table_Cell_Detail",
    "Human_Review_Log",
)
REVIEW_LOG_HEADERS = (
    "log_id",
    "document_id",
    "entity_type",
    "entity_id",
    "review_unit_id",
    "old_status",
    "new_status",
    "reviewer",
    "reviewed_at",
    "comment",
    "original_value",
    "approved_value",
    "change_reason",
    "evidence_checked",
    "source_page_checked",
)
WORKBOOK_EXPORTER = WorkbookExporter()


class HumanReviewService:
    """Single application service for review units, gates, logs, and apply."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def build_units(
        self,
        packages: list[DocumentPackage],
    ) -> dict[str, list[dict[str, Any]]]:
        return build_review_workbook_rows(
            packages,
            settings=self.settings,
        )

    def export(
        self,
        packages: list[DocumentPackage],
        output: Path,
    ) -> None:
        export_pilot_human_review(
            packages,
            output,
            settings=self.settings,
        )

    def validate(self, path: Path) -> list[dict[str, object]]:
        from backend.services.literature.ai_review import (
            is_ai_review_workbook,
            validate_ai_review_workbook,
        )

        if is_ai_review_workbook(path):
            return validate_ai_review_workbook(
                path,
                settings=self.settings,
            )
        return validate_review_workbook(path, settings=self.settings)

    def sync_log(self, path: Path) -> int:
        from backend.services.literature.ai_review import (
            is_ai_review_workbook,
            sync_ai_review_log,
        )

        if is_ai_review_workbook(path):
            return sync_ai_review_log(path)
        return sync_human_review_log(path)

    def validate_apply_readiness(
        self,
        review_workbook: Path,
    ) -> dict[str, Any]:
        from backend.services.literature.ai_review import (
            is_ai_review_workbook,
            validate_ai_review_apply_readiness,
        )

        if is_ai_review_workbook(review_workbook):
            return validate_ai_review_apply_readiness(
                review_workbook,
                settings=self.settings,
            )
        rows = self.validate(review_workbook)
        workbook = load_workbook(review_workbook, data_only=False)
        units = _review_units(workbook)
        approved = _pilot_approved(workbook, units)
        blocking_rows = [
            row
            for row in rows
            if not (
                approved
                and row["check_code"] == "pilot_not_auto_approved"
            )
        ]
        validation_passed = all(
            bool(row["passed"]) for row in blocking_rows
        )
        ready = approved and validation_passed
        return {
            "status": (
                "ready_for_release"
                if ready
                else "not_ready_for_release"
            ),
            "validation_passed": validation_passed,
            "pilot_human_approved": approved,
            "data_release_status": (
                DataReleaseState.EDA_READY.value
                if ready
                else DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
            ),
            "validation_failures": [
                row["check_code"]
                for row in blocking_rows
                if not row["passed"]
            ],
        }

    def apply(
        self,
        *,
        review_workbook: Path,
        source_workbook: Path,
        output: Path,
    ) -> Path:
        from backend.services.literature.ai_review import (
            is_ai_review_workbook,
        )

        if is_ai_review_workbook(review_workbook):
            raise ValueError(
                "AI review workbooks must use the apply-ai command."
            )
        return apply_human_review(
            review_workbook=review_workbook,
            source_workbook=source_workbook,
            output=output,
            settings=self.settings,
        )

    def apply_ai(
        self,
        *,
        review_workbook: Path,
        source_workbook: Path,
        output: Path,
    ) -> dict[str, Any]:
        from backend.services.literature.ai_review import apply_ai_review

        return apply_ai_review(
            review_workbook=review_workbook,
            source_workbook=source_workbook,
            output=output,
            settings=self.settings,
        )


def human_review_approval_gate(
    rows: list[dict[str, Any]],
    *,
    gold_passed: bool,
    unsupported_field_count: int,
    explicit_approval: bool,
) -> bool:
    p0_closed = all(
        row.get("review_status") in {"approved", "modified"}
        for row in rows
        if row.get("priority") == "P0"
        or row.get("review_priority") == "P0"
    )
    required_type_groups = (
        {"Table", "Measurement"},
        {"ProcedureBranch"},
        {"TestMethod"},
    )
    required_complete = all(
        any(
            row.get("entity_type") in entity_types
            and row.get("review_status") in {"approved", "modified"}
            for row in rows
        )
        for entity_types in required_type_groups
    )
    high_risk_closed = all(
        row.get("review_status") in {"approved", "modified"}
        for row in rows
        if row.get("entity_type") in {"ValidationIssue", "ReviewDecision"}
        and (
            row.get("priority") in {"P0", "P1"}
            or row.get("review_priority") in {"P0", "P1"}
        )
    )
    return all(
        (
            p0_closed,
            required_complete,
            high_risk_closed,
            gold_passed,
            unsupported_field_count == 0,
            explicit_approval,
        )
    )


def document_approval_gate(
    *,
    machine_ready: bool,
    p0_open: int,
    high_risk_issue_count: int,
    document_review_status: str,
    reviewer: str | None,
    reviewed_at: str | None,
) -> bool:
    return all(
        (
            machine_ready,
            p0_open == 0,
            high_risk_issue_count == 0,
            document_review_status == "approved",
            bool(reviewer),
            bool(reviewed_at),
        )
    )


def export_pilot_human_review(
    packages: list[DocumentPackage],
    output: Path,
    settings: Settings | None = None,
) -> None:
    rows = build_review_workbook_rows(packages, settings=settings)
    _write_workbook(output, rows)


def build_review_workbook_rows(
    packages: list[DocumentPackage],
    settings: Settings | None = None,
) -> dict[str, list[dict[str, Any]]]:
    settings = settings or Settings()
    rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in SHEET_NAMES
    }
    rows["Metadata"] = [
        {
            "key": "schema_version",
            "value": settings.current_extraction_schema_version,
        },
        {
            "key": "routing_policy_version",
            "value": settings.current_routing_policy_version,
        },
        {
            "key": "document_ids",
            "value": list(settings.pilot_document_ids),
        },
    ]
    core: list[dict[str, Any]] = []
    for package in packages:
        document_id = package.document.document_id
        rows["Document_Review"].append(
            {
                "document_id": document_id,
                "filename": package.document.filename,
                "machine_ready": True,
                "P0_open": None,
                "P1_open": None,
                "high_risk_issue_count": None,
                "document_review_status": "not_reviewed",
                "reviewer": None,
                "reviewed_at": None,
                "review_comment": None,
                "approval_gate_passed": None,
                "raw_json": package.document.model_dump_json(),
            }
        )
        for table in package.tables:
            row = _unit(
                document_id,
                "Table",
                table.table_id,
                "P0",
                title=table.caption or table.table_number or table.table_id,
                source_page=table.pdf_page_index,
                details={
                    "table_number": table.table_number,
                    "row_count": len(table.rows),
                    "column_count": len(table.headers),
                    "table_type": table.table_type,
                },
                raw=table.model_dump(mode="json"),
            )
            core.append(row)
            rows["Table_Review"].append(dict(row))
        for branch in package.procedure_branches:
            row = _unit(
                document_id,
                "ProcedureBranch",
                branch.branch_id,
                "P0",
                title=branch.branch_name,
                source_page=branch.source_pages[0] if branch.source_pages else None,
                details={
                    "procedure_id": branch.procedure_id,
                    "sample_count": len(branch.applies_to_sample_ids),
                    "applies_to_sample_ids": branch.applies_to_sample_ids,
                },
                raw=branch.model_dump(mode="json"),
            )
            core.append(row)
            rows["Procedure_Branch_Review"].append(dict(row))
        for method in package.test_methods:
            row = _unit(
                document_id,
                "TestMethod",
                method.test_method_id,
                "P0",
                title=method.property_name,
                source_page=method.standard_source_page,
                details={
                    "property_name": method.property_name,
                    "standard_raw": method.standard_raw,
                    "standard_canonical": method.standard_canonical,
                    "canonicalization_status": method.canonicalization_status,
                    "conditions": method.conditions,
                },
                raw=method.model_dump(mode="json"),
            )
            core.append(row)
            rows["Test_Method_Review"].append(dict(row))
        for figure in package.figures:
            high_risk = (
                figure.figure_number in {"5", "6.1"}
                or bool(figure.related_table_ids)
            )
            row = _unit(
                document_id,
                "Figure",
                figure.figure_id,
                "P1" if high_risk else "P2",
                title=figure.caption or figure.figure_label,
                source_page=figure.pdf_page_index,
                details={
                    "figure_number": figure.figure_number,
                    "figure_type": figure.figure_type,
                    "related_table_ids": figure.related_table_ids,
                    "validation_only": figure.validation_only,
                },
                raw=figure.model_dump(mode="json"),
            )
            rows["Figure_Review"].append(row)
            if high_risk:
                core.append(dict(row))
        for observation in package.characterization_observations:
            high_risk = observation.observation_type in {
                "ftir_peak_assignment",
                "tga_interpretation",
            }
            row = _unit(
                document_id,
                "CharacterizationObservation",
                observation.observation_id,
                "P1" if high_risk else "P2",
                title=observation.property_name
                or observation.observation_type,
                source_page=observation.source_page,
                details={
                    "figure_id": observation.figure_id,
                    "sample_id": observation.sample_id,
                    "sample_group_id": observation.sample_group_id,
                    "peak_position": observation.peak_position,
                    "assignment": observation.assignment,
                    "source_quote": observation.source_quote,
                },
                raw=observation.model_dump(mode="json"),
            )
            rows["Observation_Review"].append(row)
            if high_risk:
                core.append(dict(row))
        for issue in package.validation_issues:
            priority = "P0" if issue.severity == "error" else "P1"
            row = _unit(
                document_id,
                "ValidationIssue",
                issue.issue_id,
                priority,
                title=issue.code,
                source_page=None,
                details={"message": issue.message, "severity": issue.severity},
                raw=issue.model_dump(mode="json"),
            )
            rows["Exception_Review"].append(row)
            core.append(dict(row))
        for decision in package.review_decisions:
            priority = _review_decision_priority(decision.issue_type)
            row = _unit(
                document_id,
                "ReviewDecision",
                decision.decision_id,
                priority,
                title=decision.issue_type or "review_decision",
                source_page=decision.source_page,
                details={
                    "description": decision.description or decision.notes,
                    "suggested_action": decision.suggested_action,
                    "severity": decision.severity,
                },
                raw=decision.model_dump(mode="json"),
            )
            rows["Exception_Review"].append(row)
            core.append(dict(row))
        exception_entities = {
            issue.entity_id
            for issue in package.validation_issues
            if issue.entity_id
        }
        failed_gold_entities = {
            item.entity_id
            for item in package.gold_validation
            if not item.passed and item.entity_id
        }
        for measurement in package.measurements:
            source_table_id = measurement.evidence.table_id
            direct = (
                measurement.measurement_id in exception_entities
                or measurement.measurement_id in failed_gold_entities
                or measurement.evidence.source_quote is None
            )
            rows["Measurement_Detail"].append(
                {
                    "document_id": document_id,
                    "measurement_id": measurement.measurement_id,
                    "sample_id": measurement.sample_id,
                    "property_name": measurement.property_name,
                    "raw_value": measurement.raw_value,
                    "raw_unit": measurement.raw_unit,
                    "normalized_value": measurement.normalized_value,
                    "normalized_unit": measurement.normalized_unit,
                    "test_method_id": measurement.test_method_id,
                    "source_table_id": source_table_id,
                    "source_page": measurement.evidence.pdf_page_index,
                    "direct_review_required": direct,
                    "review_inheritance_source_type": (
                        None if direct else "Table"
                    ),
                    "review_inheritance_source_id": (
                        None if direct else source_table_id
                    ),
                    "inherited_review_status": (
                        None if direct else "not_reviewed"
                    ),
                    "review_status": (
                        "not_reviewed" if direct else "inherited"
                    ),
                    "original_value": measurement.raw_value,
                    "approved_value": None,
                    "change_reason": None,
                    "raw_json": measurement.model_dump_json(),
                }
            )
        for cell in package.table_cells:
            rows["Table_Cell_Detail"].append(
                {
                    "document_id": document_id,
                    "cell_id": cell.cell_id,
                    "table_id": cell.table_id,
                    "sample_id": cell.sample_id,
                    "property_name": cell.property_name,
                    "row_label": cell.row_label_raw,
                    "column_label": cell.column_label_raw,
                    "cell_value_raw": cell.cell_value_raw,
                    "cell_value_normalized": cell.cell_value_normalized,
                    "source_page": cell.pdf_page_index,
                    "validation_status": cell.validation_status,
                    "review_inheritance_source_type": "Table",
                    "review_inheritance_source_id": cell.table_id,
                    "inherited_review_status": "not_reviewed",
                    "raw_json": cell.model_dump_json(),
                }
            )
    rows["Core_Review_Units"] = core
    rows["Review_Summary"] = _summary_rows(
        settings.human_review_required_document_count
    )
    rows["Human_Review_Log"] = []
    return rows


def review_statistics(
    packages: list[DocumentPackage],
    settings: Settings | None = None,
) -> dict[str, int | float | str | bool]:
    rows = build_review_workbook_rows(packages, settings=settings)
    core = rows["Core_Review_Units"]
    counts = {
        priority: sum(row["priority"] == priority for row in core)
        for priority in PRIORITIES
    }
    return {
        "review_core_unit_count": len(core),
        "review_measurement_detail_count": len(rows["Measurement_Detail"]),
        "P0_total": counts["P0"],
        "P0_open": counts["P0"],
        "P1_total": counts["P1"],
        "P1_open": counts["P1"],
        "P2_total": counts["P2"],
        "P2_open": counts["P2"],
        "review_completion_rate": 0.0,
        "human_modified_count": 0,
        "human_rejected_count": 0,
        "document_approval_count": 0,
        "pilot_human_approved": False,
        "data_release_status": (
            DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
        ),
    }


def _unit(
    document_id: str,
    entity_type: str,
    entity_id: str,
    priority: str,
    *,
    title: str,
    source_page: int | None,
    details: dict[str, Any],
    raw: dict[str, Any],
) -> dict[str, Any]:
    return {
        "review_unit_id": f"RU-{entity_type}-{entity_id}",
        "document_id": document_id,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "priority": priority,
        "review_status": "not_reviewed",
        "title": title,
        "source_page": source_page,
        **details,
        "reviewer": None,
        "reviewed_at": None,
        "review_comment": None,
        "original_value": None,
        "approved_value": None,
        "change_reason": None,
        "evidence_checked": False,
        "source_page_checked": False,
        "raw_json": json.dumps(raw, ensure_ascii=False),
    }


def _review_decision_priority(issue_type: str | None) -> str:
    if issue_type in {
        "measurement_sample_mismatch",
        "procedure_branch_error",
        "test_method_mismatch",
        "unsupported_field",
        "evidence_mismatch",
        "gold_failure",
    }:
        return "P0"
    if issue_type in {
        "suspected_standard_typo",
        "system_generated_sample_labels",
        "system_generated_tga_labels",
        "missing_supporting_information",
        "not_mentioned_negative_labels",
        "invalid_characterization_observation",
        "formulation_completeness_partial",
        "english_auxiliary_materials_partial",
    }:
        return "P1"
    return "P2"


def _summary_rows(required_document_count: int) -> list[dict[str, Any]]:
    formulas = (
        ("total_review_units", "=COUNTA(Core_Review_Units!A:A)-1"),
        ("P0_total", '=COUNTIF(Core_Review_Units!E:E,"P0")'),
        (
            "P0_approved",
            '=COUNTIFS(Core_Review_Units!E:E,"P0",Core_Review_Units!F:F,"approved")',
        ),
        (
            "P0_open",
            '=COUNTIFS(Core_Review_Units!E:E,"P0",Core_Review_Units!F:F,"<>approved",Core_Review_Units!F:F,"<>modified")',
        ),
        ("P1_total", '=COUNTIF(Core_Review_Units!E:E,"P1")'),
        (
            "P1_approved",
            '=COUNTIFS(Core_Review_Units!E:E,"P1",Core_Review_Units!F:F,"approved")',
        ),
        (
            "P1_open",
            '=COUNTIFS(Core_Review_Units!E:E,"P1",Core_Review_Units!F:F,"<>approved",Core_Review_Units!F:F,"<>modified")',
        ),
        ("P2_total", '=COUNTIF(Core_Review_Units!E:E,"P2")'),
        (
            "P2_approved",
            '=COUNTIFS(Core_Review_Units!E:E,"P2",Core_Review_Units!F:F,"approved")',
        ),
        (
            "P2_open",
            '=COUNTIFS(Core_Review_Units!E:E,"P2",Core_Review_Units!F:F,"<>approved",Core_Review_Units!F:F,"<>modified")',
        ),
        ("approved_count", '=COUNTIF(Core_Review_Units!F:F,"approved")'),
        ("modified_count", '=COUNTIF(Core_Review_Units!F:F,"modified")'),
        ("rejected_count", '=COUNTIF(Core_Review_Units!F:F,"rejected")'),
        (
            "needs_followup_count",
            '=COUNTIF(Core_Review_Units!F:F,"needs_followup")',
        ),
        (
            "review_completion_rate",
            "=IF(B2=0,0,(B12+B13+B14)/B2)",
        ),
        (
            "pilot_human_approved",
            (
                f"=AND(B5=0,B14=0,COUNTIF(Document_Review!K:K,TRUE)="
                f'{required_document_count},COUNTIFS(Core_Review_Units!C:C,'
                '"ValidationIssue",Core_Review_Units!E:E,"P1",'
                'Core_Review_Units!F:F,"<>approved",'
                'Core_Review_Units!F:F,"<>modified")+COUNTIFS('
                'Core_Review_Units!C:C,"ReviewDecision",'
                'Core_Review_Units!E:E,"P1",'
                'Core_Review_Units!F:F,"<>approved",'
                'Core_Review_Units!F:F,"<>modified")=0)'
            ),
        ),
        (
            "data_release_status",
            '=IF(B17,"eda_ready","excluded_pending_human_review")',
        ),
    )
    return [{"metric": metric, "value": formula} for metric, formula in formulas]


def _write_workbook(
    output: Path,
    rows: dict[str, list[dict[str, Any]]],
) -> None:
    workbook = Workbook()
    if workbook.active is not None:
        workbook.remove(workbook.active)
    for name in SHEET_NAMES:
        sheet = workbook.create_sheet(name)
        records = rows[name]
        headers = _headers(records)
        if name == "Human_Review_Log":
            headers = list(REVIEW_LOG_HEADERS)
        if not headers:
            continue
        sheet.append(headers)
        for record in records:
            sheet.append([_excel_value(record.get(header)) for header in headers])
        _style_sheet(sheet, headers)
        if name == "Document_Review":
            _add_document_formulas(sheet, headers)
        if "review_status" in headers and "priority" in headers:
            _add_review_validations(sheet, headers)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)


def _style_sheet(sheet: Any, headers: list[str]) -> None:
    WORKBOOK_EXPORTER.style_sheet(sheet, headers)


def _add_review_validations(sheet: Any, headers: list[str]) -> None:
    status_col = headers.index("review_status") + 1
    priority_col = headers.index("priority") + 1
    WORKBOOK_EXPORTER.apply_review_status_dropdown(sheet, status_col)
    WORKBOOK_EXPORTER.apply_priority_dropdown(sheet, priority_col)
    WORKBOOK_EXPORTER.apply_review_conditional_format(
        sheet,
        status_column=status_col,
        priority_column=priority_col,
        column_count=len(headers),
    )


def _add_document_formulas(sheet: Any, headers: list[str]) -> None:
    index = {header: position + 1 for position, header in enumerate(headers)}
    status_letter = get_column_letter(index["document_review_status"])
    reviewer_letter = get_column_letter(index["reviewer"])
    reviewed_at_letter = get_column_letter(index["reviewed_at"])
    for row in range(2, sheet.max_row + 1):
        document_cell = f"A{row}"
        sheet.cell(row, index["P0_open"]).value = (
            f'=COUNTIFS(Core_Review_Units!B:B,{document_cell},'
            'Core_Review_Units!E:E,"P0",'
            'Core_Review_Units!F:F,"<>approved",'
            'Core_Review_Units!F:F,"<>modified")'
        )
        sheet.cell(row, index["P1_open"]).value = (
            f'=COUNTIFS(Core_Review_Units!B:B,{document_cell},'
            'Core_Review_Units!E:E,"P1",'
            'Core_Review_Units!F:F,"<>approved",'
            'Core_Review_Units!F:F,"<>modified")'
        )
        sheet.cell(row, index["high_risk_issue_count"]).value = (
            f'=COUNTIFS(Exception_Review!B:B,{document_cell},'
            'Exception_Review!E:E,"P0",'
            'Exception_Review!F:F,"<>approved",'
            'Exception_Review!F:F,"<>modified")'
        )
        sheet.cell(row, index["approval_gate_passed"]).value = (
            f"=AND(C{row}=TRUE,D{row}=0,F{row}=0,"
            f'{status_letter}{row}="approved",'
            f'{reviewer_letter}{row}<>"",'
            f'{reviewed_at_letter}{row}<>"")'
        )
    status_validation = DataValidation(
        type="list",
        formula1=f'"{",".join(REVIEW_STATUSES)}"',
    )
    sheet.add_data_validation(status_validation)
    status_validation.add(
        f"{status_letter}2:{status_letter}{max(sheet.max_row, 2)}"
    )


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
    return value


def sync_human_review_log(path: Path) -> int:
    """Append status transitions without replacing historical log rows."""

    workbook = load_workbook(path)
    log_sheet = workbook["Human_Review_Log"]
    log_headers = _header_map(log_sheet)
    latest = _latest_log_statuses(log_sheet, log_headers)
    current = _current_review_states(workbook)
    appended = 0
    now = datetime.now(UTC).isoformat()
    for review_unit_id, row in current.items():
        new_status = str(
            row.get("review_status") or HumanReviewState.NOT_REVIEWED.value
        )
        old_status = latest.get(
            review_unit_id,
            HumanReviewState.NOT_REVIEWED.value,
        )
        if new_status == old_status:
            continue
        values = {
            "log_id": f"HRLOG-{log_sheet.max_row:06d}",
            "document_id": row.get("document_id"),
            "entity_type": row.get("entity_type") or "Document",
            "entity_id": row.get("entity_id") or row.get("document_id"),
            "review_unit_id": review_unit_id,
            "old_status": old_status,
            "new_status": new_status,
            "reviewer": row.get("reviewer"),
            "reviewed_at": row.get("reviewed_at") or now,
            "comment": row.get("review_comment"),
            "original_value": row.get("original_value"),
            "approved_value": row.get("approved_value"),
            "change_reason": row.get("change_reason"),
            "evidence_checked": row.get("evidence_checked"),
            "source_page_checked": row.get("source_page_checked"),
        }
        log_sheet.append([values.get(header) for header in REVIEW_LOG_HEADERS])
        latest[review_unit_id] = new_status
        appended += 1
    workbook.save(path)
    return appended


def apply_human_review(
    *,
    review_workbook: Path,
    source_workbook: Path,
    output: Path,
    settings: Settings | None = None,
) -> Path:
    """Apply only review metadata to a backed-up copy of the source workbook."""

    settings = settings or Settings()
    if output.resolve() == source_workbook.resolve():
        raise ValueError("Output must not overwrite the source workbook.")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = source_workbook.with_name(
        f"{source_workbook.stem}.backup-{timestamp}{source_workbook.suffix}"
    )
    shutil.copy2(source_workbook, backup)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_workbook, output)
    review = load_workbook(review_workbook, data_only=False)
    review_units = _review_units(review)
    consistency_errors = validate_approval_consistency(
        review,
        review_units,
        settings=settings,
    )
    if consistency_errors:
        output.unlink(missing_ok=True)
        raise ValueError(
            "approval_gate_mismatch:" + ",".join(consistency_errors)
        )
    target = load_workbook(output)
    _apply_review_rows(
        target=target,
        review=review,
        review_units=review_units,
        fields=REVIEW_COLUMNS,
        writer=_write_review_fields,
        pilot_approved=_pilot_approved(review, review_units),
    )
    target.save(output)
    return backup


def _apply_review_rows(
    *,
    target: Any,
    review: Any,
    review_units: dict[tuple[str, str], dict[str, Any]],
    fields: tuple[str, ...],
    writer: Callable[
        [Any, int, dict[str, int], dict[str, Any], bool],
        None,
    ],
    pilot_approved: bool,
) -> None:
    """Map reviewed entities to a target workbook with a policy writer."""

    table_status = {
        entity_id: row
        for (entity_type, entity_id), row in review_units.items()
        if entity_type == "Table"
    }
    measurement_by_id = {
        str(row["measurement_id"]): row
        for row in _sheet_rows(review["Measurement_Detail"])
    }
    sheet_entity = {
        "Tables": ("Table", "table_id"),
        "Procedure_Branches": ("ProcedureBranch", "branch_id"),
        "Test_Methods": ("TestMethod", "test_method_id"),
        "Figures": ("Figure", "figure_id"),
        "Characterization_Observations": (
            "CharacterizationObservation",
            "observation_id",
        ),
        "Validation_Issues": ("ValidationIssue", "issue_id"),
        "Review_Decisions": ("ReviewDecision", "decision_id"),
    }
    for sheet_name, (entity_type, id_field) in sheet_entity.items():
        if sheet_name not in target.sheetnames:
            continue
        sheet = target[sheet_name]
        headers = _ensure_headers(sheet, fields)
        for row_number, row in enumerate(_sheet_rows(sheet), start=2):
            review_row = review_units.get(
                (entity_type, str(row.get(id_field)))
            )
            if review_row:
                writer(
                    sheet,
                    row_number,
                    headers,
                    review_row,
                    pilot_approved,
                )
    if "Measurements" in target.sheetnames:
        sheet = target["Measurements"]
        headers = _ensure_headers(sheet, fields)
        for row_number, row in enumerate(_sheet_rows(sheet), start=2):
            measurement_id = str(row.get("measurement_id"))
            detail = measurement_by_id.get(measurement_id, {})
            source_table_id = detail.get("source_table_id")
            direct = bool(detail.get("direct_review_required"))
            if direct:
                review_row = review_units.get(
                    ("Measurement", measurement_id),
                    detail,
                )
            else:
                review_row = dict(table_status.get(str(source_table_id), {}))
                review_row.update(
                    {
                        "review_inheritance_source_type": "Table",
                        "review_inheritance_source_id": source_table_id,
                        "inherited_review_status": review_row.get(
                            "review_status",
                            HumanReviewState.NOT_REVIEWED.value,
                        ),
                    }
                )
            if review_row:
                writer(
                    sheet,
                    row_number,
                    headers,
                    review_row,
                    pilot_approved,
                )
def validate_review_workbook(
    path: Path,
    *,
    settings: Settings | None = None,
) -> list[dict[str, object]]:
    """Validate workbook controls and Python/Excel approval-rule parity."""

    settings = settings or Settings()
    workbook = load_workbook(path, data_only=False)
    structure_errors = WORKBOOK_EXPORTER.validate_workbook_structure(
        workbook,
        SHEET_NAMES,
    )
    core = workbook["Core_Review_Units"]
    headers = _header_map(core)
    priorities = [
        row[headers["priority"] - 1]
        for row in core.iter_rows(min_row=2, values_only=True)
    ]
    summary = workbook["Review_Summary"]
    summary_formulas = [
        row[1].value
        for row in summary.iter_rows(min_row=2)
        if len(row) >= 2
    ]
    review_sheets = [
        workbook[name]
        for name in SHEET_NAMES
        if name.endswith("_Review") or name == "Core_Review_Units"
    ]
    review_units = _review_units(workbook)
    consistency_errors = validate_approval_consistency(
        workbook,
        review_units,
        settings=settings,
    )
    return [
        {
            "check_code": "required_sheets_present",
            "passed": not structure_errors,
            "details": ",".join(structure_errors) or "all required sheets",
        },
        {
            "check_code": "review_summary_dynamic_formulas",
            "passed": bool(summary_formulas)
            and all(
                isinstance(value, str) and value.startswith("=")
                for value in summary_formulas
            ),
            "details": f"formula_count={len(summary_formulas)}",
        },
        {
            "check_code": "p0_core_unit_count",
            "passed": (
                settings.human_review_p0_expected_min
                <= priorities.count(ReviewPriority.P0.value)
                <= settings.human_review_p0_expected_max
            ),
            "details": (
                f"P0_total={priorities.count(ReviewPriority.P0.value)}"
            ),
        },
        {
            "check_code": "review_sheet_freeze_and_filters",
            "passed": all(
                sheet.freeze_panes == "A2" and bool(sheet.auto_filter.ref)
                for sheet in review_sheets
            ),
            "details": f"review_sheets={len(review_sheets)}",
        },
        {
            "check_code": "status_dropdown_present",
            "passed": all(
                len(sheet.data_validations.dataValidation) >= 1
                for sheet in review_sheets
            ),
            "details": "Data validations inspected on review sheets.",
        },
        {
            "check_code": "conditional_formatting_present",
            "passed": all(
                len(sheet.conditional_formatting) > 0
                for sheet in review_sheets
                if sheet.title != "Document_Review"
            ),
            "details": "Priority and status rules inspected.",
        },
        {
            "check_code": "excel_python_approval_consistency",
            "passed": not consistency_errors,
            "details": ",".join(consistency_errors) or "rules aligned",
        },
        {
            "check_code": "pilot_not_auto_approved",
            "passed": summary["B17"].data_type == "f"
            and not _pilot_approved(workbook, review_units),
            "details": str(summary["B17"].value),
        },
    ]


def validate_approval_consistency(
    workbook: Any,
    units: dict[tuple[str, str], dict[str, Any]],
    *,
    settings: Settings,
) -> list[str]:
    """Ensure workbook formulas encode the same gates as Python services."""

    expected = {
        item["metric"]: item["value"]
        for item in _summary_rows(
            settings.human_review_required_document_count
        )
    }
    actual = {
        row[0].value: row[1].value
        for row in workbook["Review_Summary"].iter_rows(min_row=2)
    }
    errors = [
        f"summary_formula:{metric}"
        for metric, formula in expected.items()
        if actual.get(metric) != formula
    ]
    for row_number in range(2, workbook["Document_Review"].max_row + 1):
        formula = workbook["Document_Review"].cell(row_number, 11).value
        if not isinstance(formula, str) or not formula.startswith("=AND("):
            errors.append(f"document_gate_formula:{row_number}")
    if _pilot_approved(workbook, units) and errors:
        errors.append("eda_ready_blocked")
    return errors


REVIEW_COLUMNS = (
    "review_status",
    "reviewer",
    "reviewed_at",
    "review_comment",
    "original_value",
    "approved_value",
    "change_reason",
    "evidence_checked",
    "source_page_checked",
    "review_inheritance_source_type",
    "review_inheritance_source_id",
    "inherited_review_status",
    "human_approved_value",
    "data_release_status",
)


def _current_review_states(
    workbook: Any,
) -> dict[str, dict[str, object]]:
    states: dict[str, dict[str, object]] = {}
    for sheet_name in (
        "Core_Review_Units",
        "Document_Review",
        "Table_Review",
        "Procedure_Branch_Review",
        "Test_Method_Review",
        "Figure_Review",
        "Observation_Review",
        "Exception_Review",
    ):
        if sheet_name not in workbook.sheetnames:
            continue
        for row in _sheet_rows(workbook[sheet_name]):
            review_unit_id = row.get("review_unit_id")
            if not review_unit_id and row.get("document_id"):
                review_unit_id = f"RU-Document-{row['document_id']}"
            if not review_unit_id:
                continue
            existing = states.get(str(review_unit_id))
            if (
                existing is None
                or existing.get("review_status")
                == HumanReviewState.NOT_REVIEWED.value
                or row.get("review_status")
                != HumanReviewState.NOT_REVIEWED.value
            ):
                states[str(review_unit_id)] = row
    return states


def _latest_log_statuses(
    sheet: Any,
    headers: dict[str, int],
) -> dict[str, str]:
    latest: dict[str, str] = {}
    for values in sheet.iter_rows(min_row=2, values_only=True):
        unit_id = values[headers["review_unit_id"] - 1]
        status = values[headers["new_status"] - 1]
        if unit_id and status:
            latest[str(unit_id)] = str(status)
    return latest


def _review_units(
    workbook: Any,
) -> dict[tuple[str, str], dict[str, Any]]:
    units: dict[tuple[str, str], dict[str, Any]] = {}
    for sheet_name in (
        "Core_Review_Units",
        "Table_Review",
        "Procedure_Branch_Review",
        "Test_Method_Review",
        "Figure_Review",
        "Observation_Review",
        "Exception_Review",
    ):
        for row in _sheet_rows(workbook[sheet_name]):
            key = (str(row.get("entity_type")), str(row.get("entity_id")))
            current = units.get(key)
            if (
                current is None
                or current.get("review_status")
                == HumanReviewState.NOT_REVIEWED.value
                or row.get("review_status")
                != HumanReviewState.NOT_REVIEWED.value
            ):
                units[key] = row
    return units


def _pilot_approved(
    workbook: Any,
    units: dict[tuple[str, str], dict[str, Any]],
) -> bool:
    unit_rows = list(units.values())
    core_approved = human_review_approval_gate(
        unit_rows,
        gold_passed=True,
        unsupported_field_count=0,
        explicit_approval=True,
    )
    document_approved = all(
        document_approval_gate(
            machine_ready=bool(row.get("machine_ready")),
            p0_open=sum(
                unit.get("priority") == ReviewPriority.P0.value
                and unit.get("review_status")
                not in {
                    HumanReviewState.APPROVED.value,
                    HumanReviewState.MODIFIED.value,
                }
                and unit.get("document_id") == row.get("document_id")
                for unit in unit_rows
            ),
            high_risk_issue_count=sum(
                unit.get("entity_type")
                in {"ValidationIssue", "ReviewDecision"}
                and unit.get("priority") == ReviewPriority.P0.value
                and unit.get("review_status")
                not in {
                    HumanReviewState.APPROVED.value,
                    HumanReviewState.MODIFIED.value,
                }
                and unit.get("document_id") == row.get("document_id")
                for unit in unit_rows
            ),
            document_review_status=str(
                row.get("document_review_status") or ""
            ),
            reviewer=(
                str(row["reviewer"]) if row.get("reviewer") else None
            ),
            reviewed_at=(
                str(row["reviewed_at"]) if row.get("reviewed_at") else None
            ),
        )
        for row in _sheet_rows(workbook["Document_Review"])
    )
    return core_approved and document_approved


def _write_review_fields(
    sheet: Any,
    row_number: int,
    headers: dict[str, int],
    review_row: dict[str, Any],
    pilot_approved: bool,
) -> None:
    status = str(
        review_row.get("review_status")
        or HumanReviewState.NOT_REVIEWED.value
    )
    for field in REVIEW_COLUMNS:
        value = review_row.get(field)
        if field == "human_approved_value":
            value = (
                review_row.get("approved_value")
                if status == HumanReviewState.MODIFIED.value
                and review_row.get("approved_value") is not None
                else None
            )
        elif field == "data_release_status":
            value = (
                DataReleaseState.EDA_READY.value
                if pilot_approved
                and status
                in {
                    HumanReviewState.APPROVED.value,
                    HumanReviewState.MODIFIED.value,
                }
                else DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
            )
        sheet.cell(row_number, headers[field]).value = value


def _ensure_headers(
    sheet: Any,
    fields: tuple[str, ...],
) -> dict[str, int]:
    headers = _header_map(sheet)
    for field in fields:
        if field not in headers:
            column = sheet.max_column + 1
            sheet.cell(1, column).value = field
            headers[field] = column
    return headers


def _sheet_rows(sheet: Any) -> list[dict[str, Any]]:
    headers = _header_map(sheet)
    return [
        {
            header: values[index - 1]
            for header, index in headers.items()
        }
        for values in sheet.iter_rows(min_row=2, values_only=True)
    ]


def _header_map(sheet: Any) -> dict[str, int]:
    return {
        str(cell.value): index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value
    }
