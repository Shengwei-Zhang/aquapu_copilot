"""Stage 4A review workbook export and read-only structural validation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS,
    ENTITY_SHEET_COLUMNS_WITH_LLM,
    LITERATURE_V2_CALCULATION_VERSION,
    LITERATURE_V2_STAGE4A_SCHEMA_VERSION,
    LLM_SUGGESTION_COLUMNS,
    MISSING_FACT_COLUMNS,
    MISSING_FACT_DISPOSITIONS,
    MISSING_FACT_ENTITY_TYPES,
    REVIEW_DECISIONS,
    WORKBOOK_SHEETS,
    WorkbookManifest,
)
from backend.domain.literature_v2 import (
    LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
    LITERATURE_V2_LOCATOR_VERSION,
    LITERATURE_V2_NORMALIZATION_VERSION,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.stage4a_rows import (
    IMMUTABLE_COLUMNS,
    REVIEWER_COLUMNS,
    build_derived_rows,
    build_document_rows,
    build_evidence_index_rows,
    build_field_dictionary_rows,
    build_formulation_rows,
    build_measurement_rows,
    build_procedure_rows,
    build_sample_rows,
    build_summary_rows,
    build_test_method_rows,
    build_unresolved_quarantined_rows,
    collect_summary_counts,
    immutable_payload,
)
from backend.services.literature.stage4a_safety import escape_excel_text
from backend.services.workbook_exporter import WorkbookExporter

_EXPORTER = WorkbookExporter()
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
LOCKED_FILL = PatternFill("solid", fgColor="F5F5F5")
INPUT_FILL = PatternFill("solid", fgColor="FFF8E7")
STATUS_COLORS = {
    "pending": "FFF2CC",
    "accept": "D9EAD3",
    "correct": "CFE2F3",
    "reject": "F4CCCC",
    "defer": "FCE5CD",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_rows(
    sheet: Any,
    headers: list[str],
    rows: list[dict[str, Any]],
    *,
    lock_immutable: bool = False,
    decision_column: str | None = None,
) -> None:
    sheet.append(headers)
    for row in rows:
        sheet.append([escape_excel_text(row.get(header, "")) for header in headers])
    _EXPORTER.apply_header_style(sheet)
    _EXPORTER.freeze_review_sheet(sheet)
    # Keep the workbook structure valid even when an entity sheet only has
    # headers. The validator requires every review sheet to expose a filter.
    sheet.auto_filter.ref = sheet.dimensions
    for index, header in enumerate(headers, start=1):
        width = 18
        if header in {
            "review_row_id",
            "entity_id",
            "evidence_ids",
            "replacement_evidence_ids",
            "source_quote",
            "reviewer_comment",
            "header_path",
            "issue_codes",
        }:
            width = 42
        elif header in {"canonical_field_code", "relative_source_path"}:
            width = 36
        sheet.column_dimensions[get_column_letter(index)].width = width
    for row_cells in sheet.iter_rows(min_row=2, max_row=max(sheet.max_row, 2)):
        sheet.row_dimensions[row_cells[0].row].height = 36
        for cell in row_cells:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            header = headers[cell.column - 1]
            if lock_immutable and header in IMMUTABLE_COLUMNS:
                cell.protection = Protection(locked=True)
                cell.fill = LOCKED_FILL
            elif header in REVIEWER_COLUMNS:
                cell.protection = Protection(locked=False)
                cell.fill = INPUT_FILL
            elif header in LLM_SUGGESTION_COLUMNS:
                cell.protection = Protection(locked=True)
                # advisory suggestions remain visible but not human-edit targets

    if decision_column and decision_column in headers:
        col = headers.index(decision_column) + 1
        validation = DataValidation(
            type="list",
            formula1=f'"{",".join(REVIEW_DECISIONS)}"',
            allow_blank=False,
            showErrorMessage=True,
            errorTitle="Invalid decision",
            error="review_decision must be pending/accept/correct/reject/defer",
        )
        sheet.add_data_validation(validation)
        letter = get_column_letter(col)
        validation.add(f"{letter}2:{letter}1048576")
        status_letter = letter
        for value, color in STATUS_COLORS.items():
            sheet.conditional_formatting.add(
                f"{status_letter}2:{status_letter}{max(sheet.max_row, 2)}",
                FormulaRule(  # type: ignore[no-untyped-call]
                    formula=[f'${status_letter}2="{value}"'],
                    fill=PatternFill("solid", fgColor=color),
                ),
            )


def relative_source_locator(source_path: str, *, corpus_root: Path | None = None) -> str:
    """Return a non-absolute source locator safe for workbook export."""

    path = Path(source_path)
    if corpus_root is not None:
        try:
            return path.resolve().relative_to(corpus_root.resolve()).as_posix()
        except ValueError:
            pass
    if path.is_absolute():
        return path.name
    return path.as_posix()


def build_workbook_payload(
    package: DocumentPackage,
    *,
    stage3c_dir: Path,
    slash_dispositions: list[dict[str, Any]],
    unresolved_resolutions: list[dict[str, Any]],
    stage3c_report: dict[str, Any],
    corpus_root: Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], WorkbookManifest, dict[str, str]]:
    document_id = package.document.document_id
    source_hash = str(stage3c_report.get("source_hash") or package.document.sha256)
    relative_source = relative_source_locator(
        package.document.source_path,
        corpus_root=corpus_root,
    )
    versions = {
        "schema_version": LITERATURE_V2_STAGE4A_SCHEMA_VERSION,
        "field_dictionary_version": str(
            stage3c_report.get("field_dictionary_version") or PU_FIELD_DICTIONARY_VERSION
        ),
        "locator_version": str(
            stage3c_report.get("locator_version") or LITERATURE_V2_LOCATOR_VERSION
        ),
        "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
        "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
        "calculation_version": LITERATURE_V2_CALCULATION_VERSION,
        "stage3c_artifact_version": str(
            stage3c_report.get("artifact_version") or ""
        ),
        "patent_inheritance_status": str(
            stage3c_report.get("patent_inheritance_status")
            or "patent_inheritance_real_pilot_pending"
        ),
    }
    summary = collect_summary_counts(
        package,
        slash_dispositions=slash_dispositions,
        unresolved_resolutions=unresolved_resolutions,
        patent_inheritance_status=str(versions["patent_inheritance_status"]),
    )
    sheets: dict[str, list[dict[str, Any]]] = {
        "Review_Summary": build_summary_rows(summary),
        "Document": build_document_rows(
            package,
            relative_source_path=relative_source,
            source_hash=source_hash,
            versions=versions,
        ),
        "Samples": build_sample_rows(package),
        "Formulation": build_formulation_rows(package),
        "Procedures": build_procedure_rows(package),
        "Test_Methods": build_test_method_rows(package),
        "Measurements": build_measurement_rows(package),
        "Derived_Features": build_derived_rows(package),
        "Unresolved_Quarantined": build_unresolved_quarantined_rows(
            document_id=document_id,
            slash_dispositions=slash_dispositions,
            unresolved_resolutions=unresolved_resolutions,
            anchors={
                evidence_id: anchor
                for anchor in package.evidence_anchors
                if (evidence_id := anchor.evidence_id)
            },
        ),
        # Empty registration rows for facts present in source but not extracted.
        "Missing_Facts": [
            {key: "" for key in MISSING_FACT_COLUMNS} for _ in range(20)
        ],
        "Evidence_Index": build_evidence_index_rows(package),
        "Field_Dictionary": build_field_dictionary_rows(),
    }
    immutable_rows: list[dict[str, str]] = []
    for sheet_name in (
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
        "Unresolved_Quarantined",
    ):
        for row in sheets[sheet_name]:
            immutable_rows.append(immutable_payload(row))
    immutable_fingerprint = _sha256_text(
        json.dumps(immutable_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    artifact_hashes = {
        path.name: _sha256_file(path)
        for path in sorted(stage3c_dir.iterdir())
        if path.is_file() and path.suffix in {".json", ".jsonl"}
    }
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    provisional = WorkbookManifest(
        document_id=document_id,
        source_hash=source_hash,
        stage3c_artifact_hashes=artifact_hashes,
        generated_at=generated_at,
        workbook_content_fingerprint="pending",
        immutable_row_fingerprint=immutable_fingerprint,
        entity_counts={
            "samples": len(sheets["Samples"]),
            "formulation_facts": len(sheets["Formulation"]),
            "procedure_steps": len(sheets["Procedures"]),
            "test_methods": len(sheets["Test_Methods"]),
            "measurements": len(sheets["Measurements"]),
            "derived_features": len(sheets["Derived_Features"]),
            "unresolved_quarantined": len(sheets["Unresolved_Quarantined"]),
            "evidence_anchors": len(sheets["Evidence_Index"]),
        },
        summary_counts=summary,
        relative_source_path=relative_source,
        patent_inheritance_status=str(versions["patent_inheritance_status"]),
        provider_calls=0,
    )
    return sheets, provisional, artifact_hashes


def write_review_workbook(
    output: Path,
    sheets: dict[str, list[dict[str, Any]]],
    manifest: WorkbookManifest,
) -> WorkbookManifest:
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    default = workbook.active
    if default is not None:
        workbook.remove(default)

    entity_sheets = {
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
        "Unresolved_Quarantined",
    }
    for sheet_name in WORKBOOK_SHEETS:
        if sheet_name == "__Manifest":
            continue
        sheet = workbook.create_sheet(sheet_name)
        rows = sheets.get(sheet_name, [])
        if sheet_name in entity_sheets:
            _write_rows(
                sheet,
                list(ENTITY_SHEET_COLUMNS_WITH_LLM),
                rows,
                lock_immutable=True,
                decision_column="review_decision",
            )
        elif sheet_name == "Review_Summary":
            _write_rows(sheet, ["metric", "value"], rows)
        elif sheet_name == "Document":
            headers = list(rows[0].keys()) if rows else ["document_id"]
            _write_rows(sheet, headers, rows)
        elif sheet_name == "Missing_Facts":
            _write_missing_facts_sheet(sheet, rows)
        elif sheet_name == "Evidence_Index":
            headers = [
                "evidence_id",
                "document_id",
                "page",
                "table_id",
                "cell_ref",
                "header_path",
                "source_quote",
                "locator_type",
                "parse_method",
            ]
            _write_rows(sheet, headers, rows)
        elif sheet_name == "Field_Dictionary":
            headers = [
                "canonical_field_code",
                "storage_category",
                "value_type",
                "label_en",
                "label_zh",
            ]
            _write_rows(sheet, headers, rows)

    # Content fingerprint excludes mutable reviewer columns and generated_at.
    fingerprint_payload = {
        "sheets": {
            name: [
                {
                    key: row.get(key, "")
                    for key in row
                    if key not in REVIEWER_COLUMNS and key not in LLM_SUGGESTION_COLUMNS
                }
                for row in sheets.get(name, [])
            ]
            for name in WORKBOOK_SHEETS
            if name != "__Manifest"
        },
        "manifest_core": {
            "document_id": manifest.document_id,
            "source_hash": manifest.source_hash,
            "stage3c_artifact_hashes": manifest.stage3c_artifact_hashes,
            "schema_version": manifest.schema_version,
            "review_export_version": manifest.review_export_version,
            "immutable_row_fingerprint": manifest.immutable_row_fingerprint,
            "entity_counts": manifest.entity_counts,
            "summary_counts": manifest.summary_counts,
        },
    }
    content_fingerprint = _sha256_text(
        json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    final_manifest = manifest.model_copy(
        update={"workbook_content_fingerprint": content_fingerprint}
    )

    manifest_sheet = workbook.create_sheet("__Manifest")
    manifest_sheet.append(["key", "value"])
    for key, value in final_manifest.model_dump(mode="json").items():
        rendered = (
            json.dumps(value, ensure_ascii=False, sort_keys=True)
            if isinstance(value, (dict, list))
            else value
        )
        manifest_sheet.append([key, escape_excel_text(rendered)])
    _EXPORTER.apply_header_style(manifest_sheet)
    manifest_sheet.column_dimensions["A"].width = 36
    manifest_sheet.column_dimensions["B"].width = 80
    manifest_sheet.sheet_state = "hidden"

    # Sheet protection is advisory; importer re-validates immutable cells.
    for sheet_name in entity_sheets:
        workbook[sheet_name].protection.sheet = True
        workbook[sheet_name].protection.enable()

    workbook.save(output)
    return final_manifest


def _write_missing_facts_sheet(
    sheet: Any,
    rows: list[dict[str, Any]],
) -> None:
    headers = list(MISSING_FACT_COLUMNS)
    sheet.append(headers)
    for row in rows:
        sheet.append([escape_excel_text(row.get(header, "")) for header in headers])
    # Ensure template capacity even if caller passed fewer rows.
    while sheet.max_row < 21:
        sheet.append([""] * len(headers))
    _EXPORTER.apply_header_style(sheet)
    _EXPORTER.freeze_review_sheet(sheet)
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{sheet.max_row}"
    for index, header in enumerate(headers, start=1):
        width = 18
        if header in {
            "missing_fact_id",
            "evidence_ids",
            "source_quote",
            "reviewer_comment",
            "header_path",
            "canonical_field_code",
        }:
            width = 36
        sheet.column_dimensions[get_column_letter(index)].width = width
    for row_cells in sheet.iter_rows(min_row=2, max_row=sheet.max_row):
        sheet.row_dimensions[row_cells[0].row].height = 36
        for cell in row_cells:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.protection = Protection(locked=False)
            cell.fill = INPUT_FILL
    # Disposition dropdown.
    disposition_col = headers.index("disposition") + 1
    disposition_dv = DataValidation(
        type="list",
        formula1=f'"{",".join(MISSING_FACT_DISPOSITIONS)}"',
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="Invalid disposition",
        error="disposition must be report_missing/add_candidate/defer",
    )
    sheet.add_data_validation(disposition_dv)
    letter = get_column_letter(disposition_col)
    disposition_dv.add(f"{letter}2:{letter}1048576")
    # Entity-type dropdown (source facts only; DerivedFeature forbidden).
    entity_col = headers.index("entity_type") + 1
    entity_dv = DataValidation(
        type="list",
        formula1=f'"{",".join(MISSING_FACT_ENTITY_TYPES)}"',
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="Invalid entity_type",
        error="entity_type must be a source fact type (not DerivedFeature)",
    )
    sheet.add_data_validation(entity_dv)
    entity_letter = get_column_letter(entity_col)
    entity_dv.add(f"{entity_letter}2:{entity_letter}1048576")


def read_manifest(workbook_path: Path) -> WorkbookManifest:
    workbook = load_workbook(workbook_path, data_only=False)
    if "__Manifest" not in workbook.sheetnames:
        raise ValueError("missing_manifest_sheet")
    sheet = workbook["__Manifest"]
    payload: dict[str, Any] = {}
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if not row or row[0] is None:
            continue
        key = str(row[0])
        value = row[1]
        if key in {
            "stage3c_artifact_hashes",
            "entity_counts",
            "summary_counts",
        }:
            payload[key] = json.loads(str(value)) if value not in (None, "") else {}
        else:
            payload[key] = value
    return WorkbookManifest.model_validate(payload)


def validate_workbook_structure(workbook_path: Path) -> list[str]:
    workbook = load_workbook(workbook_path, data_only=False)
    issues = _EXPORTER.validate_workbook_structure(workbook, WORKBOOK_SHEETS)
    for sheet_name in (
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
    ):
        sheet = workbook[sheet_name]
        headers = [cell.value for cell in sheet[1]]
        missing = [name for name in ENTITY_SHEET_COLUMNS if name not in headers]
        if missing:
            issues.append(f"missing_columns:{sheet_name}:{','.join(missing)}")
        if sheet.freeze_panes != "A2":
            issues.append(f"missing_freeze_panes:{sheet_name}")
        if sheet.auto_filter.ref is None and not sheet.tables and sheet.max_row >= 2:
            issues.append(f"missing_auto_filter:{sheet_name}")
        decision_idx = (
            headers.index("review_decision") + 1
            if "review_decision" in headers
            else None
        )
        if decision_idx is None:
            issues.append(f"missing_decision_column:{sheet_name}")
        else:
            letters = {dv.sqref for dv in sheet.data_validations.dataValidation}
            expected = get_column_letter(decision_idx)
            if not any(expected in str(item) for item in letters):
                issues.append(f"missing_decision_dropdown:{sheet_name}")
    if "Missing_Facts" not in workbook.sheetnames:
        issues.append("missing_sheet:Missing_Facts")
    else:
        missing_sheet = workbook["Missing_Facts"]
        missing_headers = [cell.value for cell in missing_sheet[1]]
        missing_cols = [name for name in MISSING_FACT_COLUMNS if name not in missing_headers]
        if missing_cols:
            issues.append(f"missing_columns:Missing_Facts:{','.join(missing_cols)}")
        if missing_sheet.freeze_panes != "A2":
            issues.append("missing_freeze_panes:Missing_Facts")
        if missing_sheet.auto_filter.ref is None and not missing_sheet.tables:
            issues.append("missing_auto_filter:Missing_Facts")
        if "disposition" in missing_headers:
            disp_idx = missing_headers.index("disposition") + 1
            letters = {dv.sqref for dv in missing_sheet.data_validations.dataValidation}
            expected = get_column_letter(disp_idx)
            if not any(expected in str(item) for item in letters):
                issues.append("missing_disposition_dropdown:Missing_Facts")
    if "__Manifest" not in workbook.sheetnames:
        issues.append("missing_manifest_sheet")
    else:
        if workbook["__Manifest"].sheet_state != "hidden":
            issues.append("manifest_not_hidden")
    return issues


def sheet_row_counts(workbook_path: Path) -> dict[str, int]:
    workbook = load_workbook(workbook_path, data_only=False)
    counts: dict[str, int] = {}
    for name in workbook.sheetnames:
        sheet = workbook[name]
        counts[name] = max(sheet.max_row - 1, 0)
    return counts
