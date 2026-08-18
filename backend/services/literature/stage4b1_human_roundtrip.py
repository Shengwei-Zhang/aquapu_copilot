"""Deterministic Stage 4B-1 human-review workbook round-trip.

This module is intentionally document-scoped and provider-free.  It validates a
human-edited Stage 4B-1 workbook against the frozen Stage 3C and Stage 4B-1
artifacts, imports only explicit human decisions, reconciles referential
integrity, and emits a write-once reviewed revision.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.domain.literature_stage4a import (
    LLM_SUGGESTION_COLUMNS,
    REVIEWER_COLUMNS,
    ReviewDecisionRecord,
    ReviewDecisionValue,
)
from backend.domain.pu_literature_fields import PU_FIELD_REGISTRY
from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3c_derived import compute_all_derived_features
from backend.services.literature.stage4a_import import (
    ENTITY_SHEETS,
    build_reviewed_package,
    read_review_rows,
    validate_review_decisions,
)
from backend.services.literature.stage4a_rows import procedure_steps
from backend.services.literature.stage4a_workbook import read_manifest

DOCUMENT_ID = "THS-EF260825E03E"
REVISION = "stage4b1-human-roundtrip-r1"
VERSION = "stage4b1-human-roundtrip-v1"

REPO_ROOT = Path(__file__).resolve().parents[3]
DOCUMENT_ROOT = (
    REPO_ROOT
    / "data/real_data/literature/10_stage4b1/documents/real"
    / DOCUMENT_ID
)
STAGE3B_DIR = (
    REPO_ROOT
    / "data/real_data/literature/05_stage3b/documents/real"
    / DOCUMENT_ID
    / "revisions/stage3b-run-r4/active_artifacts_revision2"
)
STAGE3C_DIR = (
    REPO_ROOT
    / "data/real_data/literature/07_stage3c/documents/real"
    / DOCUMENT_ID
    / "revisions/stage3c-deterministic-r1"
)
STAGE4B_DIR = DOCUMENT_ROOT / "revisions/stage4b1-targeted-review-r2"
OUTPUT_DIR = DOCUMENT_ROOT / "revisions" / REVISION
REFERENCE_WORKBOOK = STAGE4B_DIR / "review_workbook_llm_suggestions.xlsx"
LEDGER_PATH = DOCUMENT_ROOT / "billable_budget_ledger.json"

HUMAN_COLUMNS = set(REVIEWER_COLUMNS)
LLM_COLUMNS = set(LLM_SUGGESTION_COLUMNS)
AUXILIARY_HUMAN_COLUMNS: dict[str, set[str]] = {
    "Human_Review_Priority": {"human_accepted"},
    "LLM_Targeted_Review": {"human_accepted"},
    "Unresolved_Quarantined": HUMAN_COLUMNS,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write(path, _canonical_bytes(payload))


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    chunks: list[bytes] = []
    for row in rows:
        payload = row.model_dump(mode="json") if hasattr(row, "model_dump") else row
        chunks.append(_canonical_bytes(payload))
    _atomic_write(path, b"".join(chunks))


def _load_package() -> DocumentPackage:
    payload = json.loads(
        (STAGE3C_DIR / "normalized_document_package.json").read_text(encoding="utf-8")
    )
    return document_package_from_canonical_payload(payload)


def _header_map(sheet: Any) -> dict[str, int]:
    return {
        str(cell.value): index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value is not None
    }


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _split_ids(value: Any) -> list[str]:
    text = _text(value)
    if not text:
        return []
    return [item.strip() for item in text.replace(",", ";").split(";") if item.strip()]


def _workbook_cell_differences(
    workbook_path: Path,
    reference_path: Path,
) -> list[dict[str, Any]]:
    """Compare workbook values, allowing only human-review columns to differ."""

    # Normal worksheets expose reliable dimensions even when the workbook's
    # cached dimension metadata is absent; this remains a read-only operation.
    current = load_workbook(workbook_path, read_only=False, data_only=False)
    reference = load_workbook(reference_path, read_only=False, data_only=False)
    differences: list[dict[str, Any]] = []
    if current.sheetnames != reference.sheetnames:
        return [
            {
                "issue_code": "sheet_set_modified",
                "current": current.sheetnames,
                "reference": reference.sheetnames,
            }
        ]

    for sheet_name in reference.sheetnames:
        current_sheet = current[sheet_name]
        reference_sheet = reference[sheet_name]
        if (
            current_sheet.max_row != reference_sheet.max_row
            or current_sheet.max_column != reference_sheet.max_column
        ):
            differences.append(
                {
                    "issue_code": "sheet_dimensions_modified",
                    "sheet": sheet_name,
                    "current": [current_sheet.max_row, current_sheet.max_column],
                    "reference": [reference_sheet.max_row, reference_sheet.max_column],
                }
            )
            continue
        headers = _header_map(reference_sheet)
        reviewer_columns = (
            HUMAN_COLUMNS
            if sheet_name in ENTITY_SHEETS
            else AUXILIARY_HUMAN_COLUMNS.get(sheet_name, set())
        )
        for row_index in range(1, reference_sheet.max_row + 1):
            for column_index in range(1, reference_sheet.max_column + 1):
                header = next(
                    (
                        name
                        for name, index in headers.items()
                        if index == column_index
                    ),
                    "",
                )
                if row_index > 1 and header in reviewer_columns:
                    continue
                current_value = current_sheet.cell(row_index, column_index).value
                reference_value = reference_sheet.cell(row_index, column_index).value
                if current_value != reference_value:
                    differences.append(
                        {
                            "issue_code": "non_human_cell_modified",
                            "sheet": sheet_name,
                            "cell": current_sheet.cell(row_index, column_index).coordinate,
                            "column": header,
                        }
                    )
    return differences


def _evidence_index(workbook_path: Path) -> dict[str, dict[str, Any]]:
    workbook = load_workbook(workbook_path, read_only=False, data_only=True)
    sheet = workbook["Evidence_Index"]
    headers = _header_map(sheet)
    index: dict[str, dict[str, Any]] = {}
    for row_index in range(2, sheet.max_row + 1):
        row = {
            name: sheet.cell(row_index, column_index).value
            for name, column_index in headers.items()
        }
        evidence_id = _text(row.get("evidence_id"))
        if evidence_id:
            index[evidence_id] = row
    return index


def _evidence_row_parseable(row: dict[str, Any]) -> bool:
    if not _text(row.get("source_quote")):
        return False
    return bool(
        _text(row.get("page"))
        or _text(row.get("table_id"))
        or _text(row.get("cell_ref"))
        or _text(row.get("header_path"))
    )


def _decision_counts(
    decisions: list[ReviewDecisionRecord],
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    totals: Counter[str] = Counter()
    by_sheet: dict[str, Counter[str]] = defaultdict(Counter)
    entity_sheet = {
        "sample": "Samples",
        "formulation_fact": "Formulation",
        "procedure_step": "Procedures",
        "test_method": "Test_Methods",
        "measurement": "Measurements",
        "derived_feature": "Derived_Features",
    }
    for decision in decisions:
        value = decision.review_decision.value
        totals[value] += 1
        by_sheet[entity_sheet[decision.entity_type]][value] += 1
    for key in ("accept", "correct", "reject", "defer", "pending"):
        totals.setdefault(key, 0)
        for counts in by_sheet.values():
            counts.setdefault(key, 0)
    return dict(totals), {name: dict(counts) for name, counts in sorted(by_sheet.items())}


def _llm_human_agreement(workbook_path: Path) -> dict[str, Any]:
    rows = read_review_rows(workbook_path)
    workbook = load_workbook(workbook_path, read_only=False, data_only=True)
    targeted_sheet = workbook["LLM_Targeted_Review"]
    targeted_headers = _header_map(targeted_sheet)
    suggestion_by_review_row_id: dict[str, str] = {}
    for row_index in range(2, targeted_sheet.max_row + 1):
        review_row_id = _text(
            targeted_sheet.cell(
                row_index, targeted_headers["review_row_id"]
            ).value
        )
        suggestion = _text(
            targeted_sheet.cell(
                row_index, targeted_headers["llm_suggested_decision"]
            ).value
        ).lower()
        if review_row_id and suggestion:
            suggestion_by_review_row_id[review_row_id] = suggestion

    counts: Counter[str] = Counter()
    by_sheet: dict[str, Counter[str]] = defaultdict(Counter)
    disagreements: list[dict[str, str]] = []
    for row in rows:
        human = _text(row.get("review_decision")).lower() or "pending"
        llm = (
            _text(row.get("llm_suggested_decision")).lower()
            or suggestion_by_review_row_id.get(_text(row["review_row_id"]), "")
        )
        if human == "pending":
            category = "human_pending"
        elif not llm:
            category = "no_llm_suggestion"
        elif human == llm:
            category = "decision_agree"
        else:
            category = "decision_disagree"
            disagreements.append(
                {
                    "sheet": row["_sheet"],
                    "review_row_id": _text(row["review_row_id"]),
                    "entity_id": _text(row["entity_id"]),
                    "human_decision": human,
                    "llm_suggested_decision": llm,
                }
            )
        counts[category] += 1
        by_sheet[row["_sheet"]][category] += 1
    explicit = (
        counts["decision_agree"]
        + counts["decision_disagree"]
        + counts["no_llm_suggestion"]
    )
    return {
        "counts": dict(counts),
        "by_sheet": {name: dict(value) for name, value in sorted(by_sheet.items())},
        "explicit_human_decisions_compared": explicit,
        "agreement_rate_when_llm_present": (
            counts["decision_agree"]
            / (counts["decision_agree"] + counts["decision_disagree"])
            if counts["decision_agree"] + counts["decision_disagree"]
            else None
        ),
        "disagreements": disagreements,
    }


def _auxiliary_human_review(workbook_path: Path) -> dict[str, Any]:
    workbook = load_workbook(workbook_path, read_only=False, data_only=False)
    issues: list[dict[str, Any]] = []

    acknowledgement_by_sheet: dict[str, dict[str, bool]] = {}
    for sheet_name in ("Human_Review_Priority", "LLM_Targeted_Review"):
        sheet = workbook[sheet_name]
        headers = _header_map(sheet)
        rows: dict[str, bool] = {}
        for row_index in range(2, sheet.max_row + 1):
            target_id = _text(
                sheet.cell(row_index, headers["review_target_id"]).value
            )
            if not target_id:
                continue
            accepted_cell = sheet.cell(row_index, headers["human_accepted"])
            if isinstance(accepted_cell.value, str) and accepted_cell.value.startswith("="):
                issues.append(
                    {
                        "issue_code": "formula_in_auxiliary_human_column",
                        "sheet": sheet_name,
                        "cell": accepted_cell.coordinate,
                    }
                )
                continue
            if accepted_cell.value not in {True, False, None}:
                issues.append(
                    {
                        "issue_code": "invalid_human_accepted_value",
                        "sheet": sheet_name,
                        "cell": accepted_cell.coordinate,
                        "value": accepted_cell.value,
                    }
                )
                continue
            rows[target_id] = bool(accepted_cell.value)
        acknowledgement_by_sheet[sheet_name] = rows

    priority = acknowledgement_by_sheet["Human_Review_Priority"]
    targeted = acknowledgement_by_sheet["LLM_Targeted_Review"]
    shared = set(priority) & set(targeted)
    mismatches = sorted(
        target_id for target_id in shared if priority[target_id] != targeted[target_id]
    )
    if mismatches:
        issues.append(
            {
                "issue_code": "human_acknowledgement_sheet_mismatch",
                "review_target_ids": mismatches,
            }
        )

    unresolved_sheet = workbook["Unresolved_Quarantined"]
    unresolved_headers = _header_map(unresolved_sheet)
    unresolved_counts: Counter[str] = Counter()
    unresolved_rows: list[dict[str, Any]] = []
    for row_index in range(2, unresolved_sheet.max_row + 1):
        row = {
            name: unresolved_sheet.cell(row_index, column_index).value
            for name, column_index in unresolved_headers.items()
        }
        decision = _text(row.get("review_decision")).lower() or "pending"
        if decision not in {"pending", "accept", "correct", "reject", "defer"}:
            issues.append(
                {
                    "issue_code": "invalid_unresolved_decision",
                    "review_row_id": _text(row.get("review_row_id")),
                    "decision": decision,
                }
            )
        for column in HUMAN_COLUMNS:
            value = row.get(column)
            if isinstance(value, str) and value.startswith("="):
                issues.append(
                    {
                        "issue_code": "formula_in_unresolved_human_column",
                        "review_row_id": _text(row.get("review_row_id")),
                        "column": column,
                    }
                )
        unresolved_counts[decision] += 1
        unresolved_rows.append(
            {
                "review_row_id": _text(row.get("review_row_id")),
                "entity_id": _text(row.get("entity_id")),
                "entity_type": _text(row.get("entity_type")),
                "review_decision": decision,
                "reviewer_comment": _text(row.get("reviewer_comment")) or None,
                "evidence_ids": _split_ids(row.get("evidence_ids")),
                "disposition": "preserved_unresolved",
                "formal_package_included": False,
            }
        )
    return {
        "valid": not issues,
        "issues": issues,
        "human_acknowledgements": {
            "unique_target_count": len(set(priority) | set(targeted)),
            "accepted_unique_target_count": sum(
                1
                for target_id in set(priority) | set(targeted)
                if priority.get(target_id, targeted.get(target_id, False))
            ),
            "priority_sheet_true_count": sum(priority.values()),
            "targeted_review_sheet_true_count": sum(targeted.values()),
            "duplicate_sheet_mismatch_count": len(mismatches),
            "used_as_formal_human_entity_decision": False,
        },
        "unresolved_quarantined": {
            "counts": dict(unresolved_counts),
            "rows": unresolved_rows,
            "promoted_to_formal_package": 0,
        },
    }


def validate_workbook(workbook_path: Path) -> tuple[list[ReviewDecisionRecord], dict[str, Any]]:
    package = _load_package()
    current_manifest = read_manifest(workbook_path)
    reference_manifest = read_manifest(REFERENCE_WORKBOOK)
    manifest_payload = reference_manifest.model_dump(mode="json")
    stage3c_hashes = dict(reference_manifest.stage3c_artifact_hashes)
    decisions, core_issues = validate_review_decisions(
        workbook_path=workbook_path,
        package=package,
        expected_manifest=manifest_payload,
        stage3c_artifact_hashes=stage3c_hashes,
    )

    issues: list[dict[str, Any]] = [
        issue.model_dump(mode="json") for issue in core_issues
    ]
    differences = _workbook_cell_differences(workbook_path, REFERENCE_WORKBOOK)
    issues.extend(differences)

    current_manifest_payload = current_manifest.model_dump(mode="json")
    reference_manifest_payload = reference_manifest.model_dump(mode="json")
    if current_manifest_payload != reference_manifest_payload:
        issues.append(
            {
                "issue_code": "workbook_manifest_modified",
                "message": "Human workbook manifest differs from frozen Stage 4B-1 workbook.",
            }
        )

    evidence_index = _evidence_index(workbook_path)
    evidence_ids = list(evidence_index)
    evidence_duplicates = [
        evidence_id
        for evidence_id, count in Counter(evidence_ids).items()
        if count > 1
    ]
    if len(evidence_index) != 750:
        issues.append(
            {
                "issue_code": "evidence_index_count_mismatch",
                "actual": len(evidence_index),
                "expected": 750,
            }
        )
    if evidence_duplicates:
        issues.append(
            {
                "issue_code": "duplicate_evidence_index_id",
                "evidence_ids": evidence_duplicates,
            }
        )

    illegal_units: list[dict[str, str]] = []
    unparseable_replacement_evidence: list[dict[str, str]] = []
    missing_replacement_evidence: list[dict[str, str]] = []
    invalid_samples: list[dict[str, str]] = []
    invalid_fields: list[dict[str, str]] = []
    sample_ids = {item.sample_id for item in package.samples}
    for decision in decisions:
        if decision.corrected_sample_id and decision.corrected_sample_id not in sample_ids:
            invalid_samples.append(
                {
                    "entity_id": decision.entity_id,
                    "corrected_sample_id": decision.corrected_sample_id,
                }
            )
        if (
            decision.corrected_field_code
            and decision.corrected_field_code not in PU_FIELD_REGISTRY
        ):
            invalid_fields.append(
                {
                    "entity_id": decision.entity_id,
                    "corrected_field_code": decision.corrected_field_code,
                }
            )
        if decision.corrected_unit:
            field_code = decision.corrected_field_code
            definition = PU_FIELD_REGISTRY.get(field_code or "")
            if definition is not None and definition.canonical_unit:
                allowed = {definition.canonical_unit}
                if decision.corrected_unit not in allowed:
                    illegal_units.append(
                        {
                            "entity_id": decision.entity_id,
                            "corrected_unit": decision.corrected_unit,
                            "canonical_unit": definition.canonical_unit,
                        }
                    )
        for evidence_id in decision.replacement_evidence_ids:
            row = evidence_index.get(evidence_id)
            if row is None:
                missing_replacement_evidence.append(
                    {"entity_id": decision.entity_id, "evidence_id": evidence_id}
                )
            elif not _evidence_row_parseable(row):
                unparseable_replacement_evidence.append(
                    {"entity_id": decision.entity_id, "evidence_id": evidence_id}
                )

    for code, rows in (
        ("illegal_corrected_unit", illegal_units),
        ("invalid_corrected_sample", invalid_samples),
        ("invalid_corrected_field", invalid_fields),
        ("missing_replacement_evidence", missing_replacement_evidence),
        ("unparseable_replacement_evidence", unparseable_replacement_evidence),
    ):
        if rows:
            issues.append({"issue_code": code, "rows": rows})

    totals, by_sheet = _decision_counts(decisions)
    agreement = _llm_human_agreement(workbook_path)
    auxiliary = _auxiliary_human_review(workbook_path)
    issues.extend(auxiliary["issues"])
    error_issues = [
        issue
        for issue in issues
        if issue.get("severity", "error") == "error"
    ]
    report = {
        "version": f"{VERSION}-preflight",
        "document_id": DOCUMENT_ID,
        "status": "valid" if not error_issues else "invalid",
        "valid": not error_issues,
        "workbook_path": str(workbook_path.resolve()),
        "workbook_sha256": _sha256_file(workbook_path),
        "reference_workbook_sha256": _sha256_file(REFERENCE_WORKBOOK),
        "stage3c_package_sha256": _sha256_file(
            STAGE3C_DIR / "normalized_document_package.json"
        ),
        "stage3c_checkpoint_sha256": _sha256_file(
            STAGE3C_DIR / "stage3c_checkpoint.json"
        ),
        "stage3c_report_sha256": _sha256_file(STAGE3C_DIR / "stage3c_report.json"),
        "stage4b1_suggestions_sha256": _sha256_file(
            STAGE4B_DIR / "llm_review_suggestions.jsonl"
        ),
        "stage4b1_reference_workbook_sha256": _sha256_file(REFERENCE_WORKBOOK),
        "manifest_equal_to_reference": current_manifest_payload
        == reference_manifest_payload,
        "non_human_cell_differences": differences,
        "llm_columns_unchanged": not any(
            item.get("column") in LLM_COLUMNS for item in differences
        ),
        "evidence_index": {
            "actual_count": len(evidence_index),
            "expected_count": 750,
            "unique_count": len(set(evidence_index)),
            "replacement_evidence_missing": missing_replacement_evidence,
            "replacement_evidence_unparseable": unparseable_replacement_evidence,
        },
        "decision_counts": totals,
        "decision_counts_by_sheet": by_sheet,
        "invalid_decisions": [
            item for item in issues if item.get("issue_code") == "illegal_decision"
        ],
        "invalid_sample_corrections": invalid_samples,
        "invalid_field_corrections": invalid_fields,
        "invalid_unit_corrections": illegal_units,
        "llm_human_agreement": agreement,
        "auxiliary_human_review": auxiliary,
        "pending_preserved": totals.get("pending", 0),
        "issues": issues,
    }
    return decisions, report


def _quarantine_row(
    *,
    entity_type: str,
    entity: Any,
    reason: str,
    decision: str | None = None,
) -> dict[str, Any]:
    payload = entity.model_dump(mode="json") if hasattr(entity, "model_dump") else entity
    return {
        "entity_type": entity_type,
        "entity_id": next(
            (
                str(payload[key])
                for key in (
                    "measurement_id",
                    "fact_id",
                    "step_id",
                    "test_method_id",
                    "sample_id",
                )
                if payload.get(key)
            ),
            "",
        ),
        "disposition": "quarantined_post_human_review",
        "reason": reason,
        "human_decision": decision,
        "payload": payload,
    }


def _reconcile(
    package: DocumentPackage,
    decisions: list[ReviewDecisionRecord],
    *,
    workbook_path: Path,
) -> tuple[
    DocumentPackage,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    reviewed, initial_stale_ids = build_reviewed_package(package, decisions)
    decision_by_id = {item.entity_id: item for item in decisions}
    evidence_ids = {
        anchor.evidence_id for anchor in package.evidence_anchors if anchor.evidence_id
    }
    quarantined: list[dict[str, Any]] = []

    sample_ids = {item.sample_id for item in reviewed.samples}
    retained_facts = []
    for fact in reviewed.formulation_facts:
        if fact.sample_id not in sample_ids:
            quarantined.append(
                _quarantine_row(
                    entity_type="formulation_fact",
                    entity=fact,
                    reason="sample_not_accepted_after_human_review",
                    decision=decision_by_id[fact.fact_id].review_decision.value,
                )
            )
        elif not fact.evidence_ids or not set(fact.evidence_ids) <= evidence_ids:
            quarantined.append(
                _quarantine_row(
                    entity_type="formulation_fact",
                    entity=fact,
                    reason="invalid_or_missing_evidence_after_human_review",
                    decision=decision_by_id[fact.fact_id].review_decision.value,
                )
            )
        else:
            retained_facts.append(fact)
    reviewed.formulation_facts = retained_facts

    retained_methods = []
    for method in reviewed.test_methods:
        if not method.evidence_ids or not set(method.evidence_ids) <= evidence_ids:
            quarantined.append(
                _quarantine_row(
                    entity_type="test_method",
                    entity=method,
                    reason="invalid_or_missing_evidence_after_human_review",
                    decision=decision_by_id[method.test_method_id].review_decision.value,
                )
            )
        else:
            retained_methods.append(method)
    reviewed.test_methods = retained_methods
    method_ids = {item.test_method_id for item in reviewed.test_methods}

    retained_measurements = []
    for measurement in reviewed.measurements:
        reasons: list[str] = []
        if measurement.sample_id not in sample_ids:
            reasons.append("sample_not_accepted")
        if not measurement.test_method_id or measurement.test_method_id not in method_ids:
            method_decision = decision_by_id.get(measurement.test_method_id or "")
            if method_decision and method_decision.review_decision == ReviewDecisionValue.REJECT:
                reasons.append("references_human_rejected_test_method")
            else:
                reasons.append("test_method_not_accepted")
        if (
            not measurement.evidence_ids
            or not set(measurement.evidence_ids) <= evidence_ids
        ):
            reasons.append("invalid_or_missing_measurement_evidence")
        if reasons:
            quarantined.append(
                _quarantine_row(
                    entity_type="measurement",
                    entity=measurement,
                    reason=";".join(reasons),
                    decision=decision_by_id[
                        measurement.measurement_id
                    ].review_decision.value,
                )
            )
        else:
            retained_measurements.append(measurement)
    reviewed.measurements = retained_measurements

    retained_steps = []
    accepted_step_ids = {
        step.step_id for step in procedure_steps(reviewed)
    }
    for procedure in reviewed.procedures:
        procedure.sample_ids = [
            sample_id for sample_id in procedure.sample_ids if sample_id in sample_ids
        ]
        updated_steps = []
        for step in procedure.steps:
            original_ids = list(step.applies_to_sample_ids or [])
            step.applies_to_sample_ids = [
                sample_id for sample_id in original_ids if sample_id in sample_ids
            ]
            if original_ids and not step.applies_to_sample_ids:
                quarantined.append(
                    _quarantine_row(
                        entity_type="procedure_step",
                        entity=step,
                        reason="all_explicit_sample_dependencies_not_accepted",
                        decision=decision_by_id[step.step_id].review_decision.value,
                    )
                )
                continue
            updated_steps.append(step)
            retained_steps.append(step)
        procedure.steps = updated_steps
    reviewed.procedures = [item for item in reviewed.procedures if item.steps]

    retained_series = []
    for series in reviewed.experiment_series:
        clone = copy.deepcopy(series)
        clone.sample_ids = [
            sample_id for sample_id in clone.sample_ids if sample_id in sample_ids
        ]
        if clone.sample_ids:
            retained_series.append(clone)
    reviewed.experiment_series = retained_series

    changed_inputs = {
        decision.entity_id
        for decision in decisions
        if decision.review_decision
        in {ReviewDecisionValue.CORRECT, ReviewDecisionValue.REJECT}
        and decision.entity_type in {"formulation_fact", "procedure_step", "sample"}
    }
    stale_rows: list[dict[str, Any]] = []
    for feature in package.derived_features:
        input_ids = set(feature.input_fact_ids) | set(feature.input_procedure_step_ids)
        reason_codes: list[str] = []
        feature_decision = decision_by_id[feature.feature_id].review_decision.value
        if feature.sample_id not in sample_ids:
            reason_codes.append("sample_not_accepted")
        if input_ids & changed_inputs:
            reason_codes.append("human_corrected_or_rejected_input")
        if feature_decision in {"pending", "defer", "reject"}:
            reason_codes.append(f"derived_human_decision_{feature_decision}")
        stale_rows.append(
            {
                **feature.model_dump(mode="json"),
                "isolation_status": (
                    "isolated_stale" if reason_codes else "withheld_pending_human_review"
                ),
                "isolation_reasons": sorted(set(reason_codes)),
            }
        )

    recomputed = compute_all_derived_features(
        document_id=package.document.document_id,
        samples=reviewed.samples,
        facts=reviewed.formulation_facts,
        steps=retained_steps,
        unresolved_procedure_candidate_ids=set(),
    )
    recomputed_rows: list[dict[str, Any]] = []
    for feature in recomputed:
        recomputed_rows.append(
            {
                **feature.model_dump(mode="json"),
                "disposition": "recomputed_pending_review",
                "formal_package_included": False,
                "reason": "Derived_Features human decision remains pending; no auto-promotion.",
            }
        )
    reviewed.derived_features = []

    frozen_dependency_ids: set[str] = set()
    workbook = load_workbook(workbook_path, read_only=False, data_only=True)
    quarantine_sheet = workbook["Quarantined_Measurements"]
    headers = _header_map(quarantine_sheet)
    for row_index in range(2, quarantine_sheet.max_row + 1):
        recovery_class = _text(
            quarantine_sheet.cell(row_index, headers["recovery_class"]).value
        )
        if recovery_class == "not_recoverable_under_frozen_dependencies":
            frozen_dependency_ids.add(
                _text(quarantine_sheet.cell(row_index, headers["candidate_id"]).value)
            )

    formal_measurement_ids = {
        measurement.measurement_id for measurement in reviewed.measurements
    }
    resurrection_overlap = sorted(frozen_dependency_ids & formal_measurement_ids)
    orphan_measurements = [
        measurement.measurement_id
        for measurement in reviewed.measurements
        if measurement.sample_id not in sample_ids
        or not measurement.test_method_id
        or measurement.test_method_id not in method_ids
        or not measurement.evidence_ids
        or not set(measurement.evidence_ids) <= evidence_ids
    ]

    reviewed.package_id = stable_id(
        "PKG", DOCUMENT_ID, REVISION, _sha256_file(workbook_path)
    )
    stats = {
        "initial_stale_derived_feature_ids": initial_stale_ids,
        "accepted_step_ids_before_dependency_filter": sorted(accepted_step_ids),
        "formal_counts": {
            "samples": len(reviewed.samples),
            "formulation_facts": len(reviewed.formulation_facts),
            "procedure_steps": len(procedure_steps(reviewed)),
            "test_methods": len(reviewed.test_methods),
            "measurements": len(reviewed.measurements),
            "derived_features": len(reviewed.derived_features),
            "experiment_series": len(reviewed.experiment_series),
        },
        "formal_measurement_orphan_count": len(orphan_measurements),
        "formal_measurement_orphan_ids": orphan_measurements,
        "frozen_dependency_measurement_count": len(frozen_dependency_ids),
        "frozen_dependency_resurrected_count": len(resurrection_overlap),
        "frozen_dependency_resurrected_ids": resurrection_overlap,
        "post_review_quarantine_count": len(quarantined),
        "recomputed_derived_feature_count": len(recomputed_rows),
        "formal_pending_or_defer_entity_count": 0,
    }
    return reviewed, quarantined, stale_rows, recomputed_rows, stats


def _artifact_hashes(directory: Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    excluded = exclude or set()
    return {
        path.name: _sha256_file(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name not in excluded
    }


def validate_artifact_set(directory: Path) -> dict[str, Any]:
    manifest_path = directory / "artifact_manifest.json"
    issues: list[dict[str, Any]] = []
    if not manifest_path.is_file():
        return {"valid": False, "status": "invalid", "issues": ["manifest_missing"]}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("artifact_hashes", {})
    actual = _artifact_hashes(
        directory,
        exclude={"artifact_manifest.json", "artifact_validation.json", "resume_proof.json"},
    )
    if expected != actual:
        issues.append(
            {
                "issue_code": "artifact_hash_mismatch",
                "expected": expected,
                "actual": actual,
            }
        )
    package_path = directory / "reviewed_document_package.json"
    try:
        reviewed = document_package_from_canonical_payload(
            json.loads(package_path.read_text(encoding="utf-8"))
        )
    except Exception as exc:  # noqa: BLE001
        issues.append({"issue_code": "reviewed_package_invalid", "message": str(exc)})
        reviewed = None
    if reviewed is not None:
        sample_ids = {item.sample_id for item in reviewed.samples}
        method_ids = {item.test_method_id for item in reviewed.test_methods}
        evidence_ids = {
            item.evidence_id for item in reviewed.evidence_anchors if item.evidence_id
        }
        orphans = [
            item.measurement_id
            for item in reviewed.measurements
            if item.sample_id not in sample_ids
            or not item.test_method_id
            or item.test_method_id not in method_ids
            or not item.evidence_ids
            or not set(item.evidence_ids) <= evidence_ids
        ]
        if orphans:
            issues.append(
                {"issue_code": "formal_measurement_orphan", "measurement_ids": orphans}
            )
    for path, expected_sha in manifest.get("upstream_hashes", {}).items():
        absolute = REPO_ROOT / path
        if not absolute.is_file() or _sha256_file(absolute) != expected_sha:
            issues.append(
                {
                    "issue_code": "upstream_hash_changed",
                    "path": path,
                    "expected_sha256": expected_sha,
                }
            )
    return {
        "version": f"{VERSION}-artifact-validation",
        "document_id": DOCUMENT_ID,
        "status": "valid" if not issues else "invalid",
        "valid": not issues,
        "issues": issues,
        "artifact_count": len(actual),
        "formal_measurement_orphan_count": 0 if reviewed is not None and not issues else None,
    }


def run(workbook_path: Path) -> dict[str, Any]:
    workbook_path = workbook_path.resolve()
    decisions, preflight = validate_workbook(workbook_path)
    if not preflight["valid"]:
        return {
            "status": "validation_failed",
            "provider_calls": 0,
            "preflight": preflight,
        }

    ledger_sha_before = _sha256_file(LEDGER_PATH)
    stage3b_revision_dir = STAGE3B_DIR.parent
    stage3b_report = (
        stage3b_revision_dir
        / "stage3b_r4_consolidated_reconciliation_report_revision2.json"
    )
    upstream_paths = [
        stage3b_report,
        stage3b_revision_dir / "stage3b_r4_final_checkpoint_revision2.json",
        STAGE3C_DIR / "normalized_document_package.json",
        STAGE3C_DIR / "stage3c_checkpoint.json",
        STAGE3C_DIR / "stage3c_report.json",
        STAGE4B_DIR / "llm_review_suggestions.jsonl",
        REFERENCE_WORKBOOK,
    ]
    upstream_hashes = {
        str(path.relative_to(REPO_ROOT)): _sha256_file(path)
        for path in upstream_paths
        if path.is_file()
    }
    source = _load_package()
    reviewed, quarantined, stale_rows, recomputed_rows, reconciliation_stats = (
        _reconcile(source, decisions, workbook_path=workbook_path)
    )

    decision_rows = [item.model_dump(mode="json") for item in decisions]
    explicit_rows = [
        row
        for row in decision_rows
        if row["review_decision"] != ReviewDecisionValue.PENDING.value
    ]
    applied_rows = [
        row
        for row in decision_rows
        if row["review_decision"]
        in {
            ReviewDecisionValue.ACCEPT.value,
            ReviewDecisionValue.CORRECT.value,
            ReviewDecisionValue.REJECT.value,
        }
    ]
    totals, by_sheet = _decision_counts(decisions)
    reason_counts = Counter(item["reason"] for item in quarantined)
    decision_report = {
        "version": f"{VERSION}-decision-report",
        "document_id": DOCUMENT_ID,
        "workbook_sha256": _sha256_file(workbook_path),
        "decision_counts": totals,
        "decision_counts_by_sheet": by_sheet,
        "explicit_non_pending_count": len(explicit_rows),
        "applied_accept_correct_reject_count": len(applied_rows),
        "defer_preserved_unresolved_count": totals["defer"],
        "pending_preserved_unresolved_count": totals["pending"],
        "llm_human_agreement": preflight["llm_human_agreement"],
        "llm_suggestions_used_as_human_decisions": False,
    }
    reconciliation_report = {
        "version": f"{VERSION}-reconciliation-report",
        "document_id": DOCUMENT_ID,
        "status": "reconciled",
        **reconciliation_stats,
        "post_review_quarantine_reason_counts": dict(reason_counts),
        "source_facts_overwritten_by_derived": False,
        "pending_or_defer_promoted": False,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    coverage_report = {
        "version": f"{VERSION}-coverage-report",
        "document_id": DOCUMENT_ID,
        "total_review_rows": len(decisions),
        "explicit_non_pending_rows": len(explicit_rows),
        "applied_rows": len(applied_rows),
        "pending_rows": totals["pending"],
        "defer_rows": totals["defer"],
        "coverage_rate_non_pending": len(explicit_rows) / len(decisions),
        "evidence_index_coverage": "750/750",
        "human_columns_only_changed": True,
        "unresolved_rows_preserved": totals["pending"] + totals["defer"],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUTPUT_DIR / "workbook_import_preflight_report.json", preflight)
    _write_jsonl(OUTPUT_DIR / "review_decisions.jsonl", decision_rows)
    _write_jsonl(OUTPUT_DIR / "explicit_human_decisions.jsonl", explicit_rows)
    _write_json(
        OUTPUT_DIR / "auxiliary_human_review.json",
        preflight["auxiliary_human_review"],
    )
    _write_json(
        OUTPUT_DIR / "reviewed_document_package.json",
        canonical_document_package_payload(reviewed),
    )
    _write_json(OUTPUT_DIR / "decision_report.json", decision_report)
    _write_json(OUTPUT_DIR / "reconciliation_report.json", reconciliation_report)
    _write_json(OUTPUT_DIR / "review_coverage_report.json", coverage_report)
    _write_jsonl(OUTPUT_DIR / "post_review_quarantine.jsonl", quarantined)
    _write_jsonl(OUTPUT_DIR / "stale_derived_features.jsonl", stale_rows)
    _write_jsonl(OUTPUT_DIR / "recomputed_derived_features.jsonl", recomputed_rows)

    ledger_sha_after = _sha256_file(LEDGER_PATH)
    if ledger_sha_after != ledger_sha_before:
        raise RuntimeError("Provider ledger changed during deterministic round-trip")
    manifest = {
        "version": f"{VERSION}-artifact-manifest",
        "document_id": DOCUMENT_ID,
        "revision": REVISION,
        "status": "active",
        "provider_calls": 0,
        "workbook_path": str(workbook_path),
        "workbook_sha256": _sha256_file(workbook_path),
        "ledger_sha256": ledger_sha_after,
        "upstream_hashes": upstream_hashes,
        "artifact_hashes": _artifact_hashes(
            OUTPUT_DIR,
            exclude={
                "artifact_manifest.json",
                "artifact_validation.json",
                "resume_proof.json",
            },
        ),
    }
    _write_json(OUTPUT_DIR / "artifact_manifest.json", manifest)
    validation = validate_artifact_set(OUTPUT_DIR)
    _write_json(OUTPUT_DIR / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise RuntimeError(f"Human round-trip artifact validation failed: {validation}")
    return {
        "status": "completed",
        "provider_calls": 0,
        "preflight": preflight,
        "decision_report": decision_report,
        "reconciliation_report": reconciliation_report,
        "review_coverage_report": coverage_report,
        "artifact_validation": validation,
        "output_dir": str(OUTPUT_DIR),
    }


def resume(workbook_path: Path) -> dict[str, Any]:
    if not (OUTPUT_DIR / "artifact_manifest.json").is_file():
        raise RuntimeError("Cannot resume: completed human round-trip manifest is absent")
    ledger_before = _sha256_file(LEDGER_PATH)
    manifest_before = _sha256_file(OUTPUT_DIR / "artifact_manifest.json")
    artifact_hashes_before = _artifact_hashes(OUTPUT_DIR)
    _, preflight = validate_workbook(workbook_path.resolve())
    validation = validate_artifact_set(OUTPUT_DIR)
    ledger_after = _sha256_file(LEDGER_PATH)
    manifest_after = _sha256_file(OUTPUT_DIR / "artifact_manifest.json")
    artifact_hashes_after = _artifact_hashes(OUTPUT_DIR)
    proof = {
        "version": f"{VERSION}-resume-proof",
        "document_id": DOCUMENT_ID,
        "resumed": preflight["valid"] and validation["valid"],
        "provider_calls_added": 0,
        "ledger_sha_unchanged": ledger_before == ledger_after,
        "artifact_manifest_sha_unchanged": manifest_before == manifest_after,
        "artifact_hashes_unchanged": artifact_hashes_before == artifact_hashes_after,
        "upstream_stage3b_stage3c_unchanged": validation["valid"],
        "preflight_valid": preflight["valid"],
        "artifact_validation_valid": validation["valid"],
    }
    _write_json(OUTPUT_DIR / "resume_proof.json", proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = resume(args.workbook) if args.resume else run(args.workbook)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result.get("status") == "validation_failed" or result.get("resumed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
