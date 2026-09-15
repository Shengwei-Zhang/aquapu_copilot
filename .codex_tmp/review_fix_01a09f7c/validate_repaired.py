from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import load_workbook

from backend.domain.literature_stage4a import ENTITY_SHEET_COLUMNS
from backend.services.literature.review_roundtrip import (
    _formula_error_issues,
    _workbook_change_issues,
)
from backend.services.literature.stage4a_import import (
    ENTITY_SHEETS,
    validate_review_decisions,
)
from backend.services.literature.stage4a_missing import read_and_validate_missing_facts
from backend.services.literature.stage4a_workbook import (
    read_manifest,
    validate_workbook_structure,
)


REFERENCE = Path("/Users/zhangsw/Downloads/LIT-F565FED81802_review (5).xlsx")
SUBMITTED = Path(
    "/Users/zhangsw/code/LLM-Material/outputs/"
    "01a09f7c-1215-7543-ab29-98e799bb8036/"
    "LIT-F565FED81802_reviewed_upload_ready.xlsx"
)


reference_wb = load_workbook(REFERENCE, data_only=False)
submitted_wb = load_workbook(SUBMITTED, data_only=False)
manifest = read_manifest(REFERENCE)
rowsets: dict[str, list[dict]] = {}
expected_rows: dict[str, str] = {}

for sheet_name in ENTITY_SHEETS:
    sheet = reference_wb[sheet_name]
    headers = {
        cell.value: index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value is not None
    }
    rows = []
    for row_index in range(2, sheet.max_row + 1):
        review_row_id = sheet.cell(row_index, headers["review_row_id"]).value
        if not review_row_id:
            continue
        row = {
            name: sheet.cell(row_index, headers[name]).value
            for name in ENTITY_SHEET_COLUMNS
        }
        rows.append(row)
        expected_rows[str(review_row_id).strip()] = str(row["entity_id"]).strip()
    rowsets[sheet_name] = rows

evidence_sheet = reference_wb["Evidence_Index"]
evidence_headers = {
    cell.value: index for index, cell in enumerate(evidence_sheet[1], start=1)
}
evidence_anchors = [
    SimpleNamespace(
        evidence_id=evidence_sheet.cell(
            row_index, evidence_headers["evidence_id"]
        ).value
    )
    for row_index in range(2, evidence_sheet.max_row + 1)
    if evidence_sheet.cell(row_index, evidence_headers["evidence_id"]).value
]
package = SimpleNamespace(
    document=SimpleNamespace(document_id=manifest.document_id),
    evidence_anchors=evidence_anchors,
    samples=[
        SimpleNamespace(sample_id=str(row["entity_id"]).strip())
        for row in rowsets["Samples"]
    ],
    formulation_facts=[],
    procedures=[],
    test_methods=[],
    measurements=[],
    derived_features=[],
)
expected_manifest = {
    key: getattr(manifest, key)
    for key in (
        "source_hash",
        "field_dictionary_version",
        "locator_version",
        "artifact_contract_version",
        "normalization_version",
        "calculation_version",
        "review_export_version",
    )
}

structure = validate_workbook_structure(SUBMITTED)
changes = _workbook_change_issues(REFERENCE, SUBMITTED)
formulas = _formula_error_issues(SUBMITTED)
patches = {
    "backend.services.literature.stage4a_import.expected_entity_index": lambda _: expected_rows,
    "backend.services.literature.stage4a_import.procedure_steps": lambda _: [],
    "backend.services.literature.stage4a_rows.build_sample_rows": lambda _: rowsets["Samples"],
    "backend.services.literature.stage4a_rows.build_formulation_rows": lambda _: rowsets["Formulation"],
    "backend.services.literature.stage4a_rows.build_procedure_rows": lambda _: rowsets["Procedures"],
    "backend.services.literature.stage4a_rows.build_test_method_rows": lambda _: rowsets["Test_Methods"],
    "backend.services.literature.stage4a_rows.build_measurement_rows": lambda _: rowsets["Measurements"],
    "backend.services.literature.stage4a_rows.build_derived_rows": lambda _: rowsets["Derived_Features"],
}
with ExitStack() as stack:
    for target, replacement in patches.items():
        stack.enter_context(patch(target, replacement))
    decisions, decision_issues = validate_review_decisions(
        workbook_path=SUBMITTED,
        package=package,
        expected_manifest=expected_manifest,
        stage3c_artifact_hashes=manifest.stage3c_artifact_hashes,
    )

missing_records, missing_issues = read_and_validate_missing_facts(
    workbook_path=SUBMITTED,
    package=package,
)
decision_counts = Counter(item.review_decision.value for item in decisions)
for value in ("accept", "correct", "reject", "defer", "pending"):
    decision_counts.setdefault(value, 0)

feature_summary = {}
for sheet_name in reference_wb.sheetnames:
    left = reference_wb[sheet_name]
    right = submitted_wb[sheet_name]
    feature_summary[sheet_name] = {
        "freeze_equal": left.freeze_panes == right.freeze_panes,
        "filter_equal": left.auto_filter.ref == right.auto_filter.ref,
        "protection_equal": left.protection.sheet == right.protection.sheet,
    }

result = {
    "valid": not (structure or changes or formulas or decision_issues or missing_issues),
    "sha256": hashlib.sha256(SUBMITTED.read_bytes()).hexdigest(),
    "issue_counts": dict(
        Counter(
            ["workbook_structure"] * len(structure)
            + [item["issue_code"] for item in changes]
            + [item["issue_code"] for item in formulas]
            + [item.issue_code for item in decision_issues]
            + [item.issue_code for item in missing_issues]
        )
    ),
    "component_counts": {
        "structure": len(structure),
        "changes": len(changes),
        "formulas": len(formulas),
        "decisions": len(decision_issues),
        "missing_facts": len(missing_issues),
    },
    "decision_counts": dict(decision_counts),
    "missing_fact_record_count": len(missing_records),
    "manifest_hidden": submitted_wb["__Manifest"].sheet_state == "hidden",
    "feature_mismatches": {
        name: values
        for name, values in feature_summary.items()
        if not all(values.values())
    },
}
print(json.dumps(result, ensure_ascii=False, indent=2))
