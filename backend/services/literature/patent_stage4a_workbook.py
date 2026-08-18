"""Patent-specific Stage 4A workbook preparation and validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.domain.literature_stage4a import Stage4AReport
from backend.domain.unified_extraction_schemas import (
    document_package_from_canonical_payload,
)
from backend.services.literature.patent_stage3c_deterministic import (
    DOCUMENT_ID,
    validate_patent_stage3c,
)
from backend.services.literature.patent_stage3c_deterministic import (
    REVISION_NAME as STAGE3C_REVISION,
)
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts
from backend.services.literature.stage3b_zero_call_planner import _evidence_index

REVISION_NAME = "patent-stage4a-review-r1"
WORKBOOK_NAME = f"{DOCUMENT_ID}_stage4a_review.xlsx"
EXPECTED_SHEETS = [
    "Patent_Overview",
    "Samples",
    "Formulation",
    "Inheritance_Relations",
    "Procedure_Assignment",
    "Test_Methods",
    "Quarantined_Measurements",
    "Missing_Table_Evidence",
    "Evidence_Review_Issues",
    "Derived_Feature_Assessment",
    "Evidence_Index",
    "Provenance",
    "Read_Me",
]
HUMAN_COLUMNS = {
    "review_decision",
    "corrected_sample_id",
    "corrected_value",
    "corrected_unit",
    "corrected_field_code",
    "replacement_evidence_ids",
    "reviewer_comment",
}


class PatentStage4AError(RuntimeError):
    """Fail-closed patent Stage 4A error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _paths() -> dict[str, Path]:
    root = _root()
    stage3b_root = root / "data/real_data/literature/05_stage3b/documents/real" / DOCUMENT_ID
    stage3b = stage3b_root / "revisions/patent-stage3b-execution-r1/active_artifacts"
    stage3c_root = root / "data/real_data/literature/07_stage3c/documents/real" / DOCUMENT_ID
    stage3c = stage3c_root / "revisions" / STAGE3C_REVISION
    stage3a = (
        root
        / "data/real_data/literature/04_stage3a/documents/real"
        / DOCUMENT_ID
        / "revisions/patent-stage3a-recovery-execution-r1"
    )
    stage4a_root = root / "data/real_data/literature/08_stage4a/documents/real" / DOCUMENT_ID
    output = stage4a_root / "revisions" / REVISION_NAME
    return {
        "root": root,
        "stage2": root / "data/real_data/literature/03_stage2/documents/real" / DOCUMENT_ID,
        "stage3a": stage3a,
        "stage3b": stage3b,
        "stage3b_pointer": stage3b_root / "stage3b_active_revision.json",
        "stage3c": stage3c,
        "stage3c_pointer": stage3c_root / "stage3c_active_revision.json",
        "ledger": root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / DOCUMENT_ID
        / "billable_budget_ledger.json",
        "routing": stage3b_root / "revisions/routing_usage.csv",
        "output": output,
        "pointer": stage4a_root / "stage4a_active_revision.json",
    }


def _join(values: Any) -> str:
    if not values:
        return ""
    return ";".join(str(value) for value in values)


def _anchor_fields(anchor: Any | None) -> dict[str, Any]:
    if anchor is None:
        return {
            "source_quote": "",
            "pdf_page": "",
            "locator_type": "",
            "block_id": "",
            "table_id": "",
            "cell_ids": "",
            "header_path": "",
        }
    locator = anchor.canonical_locator
    return {
        "source_quote": anchor.source_quote or "",
        "pdf_page": anchor.pdf_page_index,
        "locator_type": locator.locator_type.value if locator else "",
        "block_id": locator.source_block_id if locator else "",
        "table_id": locator.source_table_id if locator else "",
        "cell_ids": _join(locator.source_cell_ids if locator else []),
        "header_path": _join(locator.table_header_path if locator else []),
    }


def _primary_anchor(evidence_ids: list[str], anchors: dict[str, Any]) -> Any | None:
    return next(
        (anchors.get(evidence_id) for evidence_id in evidence_ids if evidence_id in anchors),
        None,
    )


def _review_blanks() -> dict[str, str]:
    return {
        "review_decision": "",
        "corrected_sample_id": "",
        "corrected_value": "",
        "corrected_unit": "",
        "corrected_field_code": "",
        "replacement_evidence_ids": "",
        "reviewer_comment": "",
    }


def _stage2_anchor_fields(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return _anchor_fields(None)
    locator = row.get("canonical_locator") or {}
    source_cell_id = locator.get("source_cell_id")
    cell_ids = locator.get("source_cell_ids") or ([source_cell_id] if source_cell_id else [])
    return {
        "source_quote": row.get("exact_source_quote") or "",
        "pdf_page": locator.get("pdf_page_index") or "",
        "locator_type": locator.get("locator_type") or "",
        "block_id": locator.get("source_block_id") or "",
        "table_id": locator.get("source_table_id") or row.get("table_id") or "",
        "cell_ids": _join(cell_ids),
        "header_path": _join(locator.get("table_header_path") or []),
    }


def _freeze(paths: dict[str, Path]) -> tuple[Any, dict[str, Any]]:
    validation = validate_patent_stage3c(paths["stage3c"])
    if not validation["valid"]:
        raise PatentStage4AError(f"Stage 3C invalid: {validation}")
    stage3b_pointer = json.loads(paths["stage3b_pointer"].read_text(encoding="utf-8"))
    stage3c_pointer = json.loads(paths["stage3c_pointer"].read_text(encoding="utf-8"))
    if stage3b_pointer.get("revision") != "patent-stage3b-execution-r1":
        raise PatentStage4AError("Stage 3B pointer mismatch")
    if stage3c_pointer.get("revision") != STAGE3C_REVISION:
        raise PatentStage4AError("Stage 3C pointer mismatch")
    package = document_package_from_canonical_payload(
        json.loads(
            (paths["stage3c"] / "normalized_document_package.json").read_text(encoding="utf-8")
        )
    )
    manifest = {
        "version": "patent-stage4a-input-snapshot-v1",
        "document_id": DOCUMENT_ID,
        "stage3b_revision": stage3b_pointer["revision"],
        "stage3b_report_sha256": _sha(paths["stage3b"] / "stage3b_report.json"),
        "stage3b_pointer_sha256": _sha(paths["stage3b_pointer"]),
        "stage3c_revision": stage3c_pointer["revision"],
        "stage3c_report_sha256": _sha(paths["stage3c"] / "stage3c_report.json"),
        "stage3c_checkpoint_sha256": _sha(paths["stage3c"] / "stage3c_checkpoint.json"),
        "stage3c_scale_readiness_sha256": _sha(paths["stage3c"] / "scale_readiness_report.json"),
        "stage3c_pointer_sha256": _sha(paths["stage3c_pointer"]),
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_log_sha256": _sha(paths["routing"]),
        "source_hash": package.document.sha256,
    }
    manifest["input_snapshot_sha256"] = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    return package, manifest


def _build_payload(paths: dict[str, Path], package: Any, binding: dict[str, Any]) -> dict[str, Any]:
    stage3a_candidates = {
        row["candidate_id"]: row
        for row in _read_jsonl(paths["stage3a"] / "extraction_candidates.jsonl")
    }
    resolutions = _read_jsonl(paths["stage3b"] / "candidate_resolution.jsonl")
    evidence_dispositions = _read_jsonl(
        paths["stage3a"] / "patent_stage3a_evidence_dispositions.jsonl"
    )
    anchors = {
        anchor.evidence_id: anchor for anchor in package.evidence_anchors if anchor.evidence_id
    }
    stage2_evidence = _evidence_index(
        artifacts=_load_stage2_artifacts(paths["stage2"]),
        document_id=DOCUMENT_ID,
    )
    samples = [
        {
            "sample_id": sample.sample_id,
            "sample_code": sample.sample_code,
            "sample_role": sample.sample_role.value,
            "series_id": sample.series_id or "",
            "identity_evidence_ids": _join(sample.identity_evidence_ids),
            **_anchor_fields(_primary_anchor(sample.identity_evidence_ids, anchors)),
            **_review_blanks(),
        }
        for sample in package.samples
    ]
    formulation = [
        {
            "fact_id": fact.fact_id,
            "fact_kind": "inherited" if fact.fact_id.startswith("INH-") else "source",
            "sample_id": fact.sample_id,
            "canonical_field_code": fact.canonical_field_code,
            "material_name_raw": fact.material_name_raw or "",
            "raw_value": fact.raw_value,
            "raw_unit": fact.raw_unit or "",
            "value_basis": fact.value_basis.value,
            "normalized_value": fact.normalized_value,
            "normalized_unit": fact.normalized_unit or "",
            "evidence_ids": _join(fact.evidence_ids),
            **_anchor_fields(_primary_anchor(fact.evidence_ids, anchors)),
            **_review_blanks(),
        }
        for fact in package.formulation_facts
    ]
    inherited = [fact for fact in package.formulation_facts if fact.fact_id.startswith("INH-")]
    inheritance_rows = [
        {
            "relation_row_id": "INHERIT-COMP2-FROM-EX1",
            "row_type": "inherits_from_example",
            "source_sample_id": "SMP-B3AB2E10516FBF2B",
            "target_sample_id": "SMP-E5F98F16FFE62B05",
            "source_entity_id": "",
            "target_entity_id": "",
            "relation_or_override": "inherits_from_example",
            "status": "materialized_with_override_unresolved",
            "evidence_ids": "EVD-8A6EF611E8FD2DDBA6B9",
            **_anchor_fields(anchors.get("EVD-8A6EF611E8FD2DDBA6B9")),
            **_review_blanks(),
        },
        *[
            {
                "relation_row_id": f"INHERITED-{fact.fact_id}",
                "row_type": "inherited_formulation_fact",
                "source_sample_id": "SMP-B3AB2E10516FBF2B",
                "target_sample_id": fact.sample_id,
                "source_entity_id": "",
                "target_entity_id": fact.fact_id,
                "relation_or_override": fact.material_name_raw or fact.canonical_field_code,
                "status": "materialized",
                "evidence_ids": _join(fact.evidence_ids),
                **_anchor_fields(_primary_anchor(fact.evidence_ids, anchors)),
                **_review_blanks(),
            }
            for fact in inherited
        ],
        {
            "relation_row_id": "S7-OVERRIDE-CROSSLINKER-BDO",
            "row_type": "unresolved_override",
            "source_sample_id": "SMP-B3AB2E10516FBF2B",
            "target_sample_id": "SMP-E5F98F16FFE62B05",
            "source_entity_id": "CAND-SAMP-AF5604F2B50F3891",
            "target_entity_id": "",
            "relation_or_override": "硅烷封端动态交联剂 → 1,4-丁二醇",
            "status": "unresolved_for_review",
            "evidence_ids": "EVD-8A6EF611E8FD2DDBA6B9",
            **_anchor_fields(anchors.get("EVD-8A6EF611E8FD2DDBA6B9")),
            **_review_blanks(),
        },
    ]
    sample_options = _join(f"{sample.sample_id}:{sample.sample_code}" for sample in package.samples)
    procedure_rows: list[dict[str, Any]] = []
    for resolution in resolutions:
        if resolution["candidate_type"] != "procedure_step" or resolution["status"] != "unresolved":
            continue
        candidate = stage3a_candidates[resolution["candidate_id"]]
        evidence_ids = list(resolution["evidence_ids"])
        raw = candidate.get("raw_payload") or {}
        primary = _primary_anchor(evidence_ids, anchors)
        procedure_rows.append(
            {
                "procedure_candidate_id": candidate["candidate_id"],
                "action_raw": raw.get("action_raw") or "",
                "sequence": candidate.get("sequence") or "",
                "exact_source_quote": (
                    primary.source_quote if primary else raw.get("reason") or ""
                ),
                **_anchor_fields(primary),
                "current_context_pack": candidate.get("context_pack_id") or "",
                "current_section_or_example": raw.get("local_sample_ref")
                or raw.get("reason")
                or "",
                "allowed_sample_ids_and_codes": sample_options,
                "suggested_sample_id": resolution.get("sample_id") or "",
                "evidence_ids": _join(evidence_ids),
                **_review_blanks(),
            }
        )
    method_rows = [
        {
            "test_method_id": method.test_method_id,
            "canonical_property_code": method.canonical_property_code,
            "property_name": method.property_name or "",
            "conditioning_state": method.conditioning_state.value,
            "conditioning_medium": method.conditioning_medium or "",
            "substrate_pair": _join(method.substrate_pair),
            "test_rate": method.test_rate or "",
            "peel_angle": method.peel_angle or "",
            "standard": method.standard or "",
            "evidence_ids": _join(method.evidence_ids),
            **_anchor_fields(_primary_anchor(method.evidence_ids, anchors)),
            **_review_blanks(),
        }
        for method in package.test_methods
    ]
    measurement_rows: list[dict[str, Any]] = []
    for resolution in resolutions:
        if (
            resolution["candidate_type"] != "measurement"
            or resolution["disposition"] != "unresolved_table_cell"
        ):
            continue
        candidate = stage3a_candidates[resolution["candidate_id"]]
        raw = candidate.get("raw_payload") or {}
        evidence_ids = list(resolution["evidence_ids"])
        measurement_rows.append(
            {
                "measurement_candidate_id": candidate["candidate_id"],
                "local_sample_ref": raw.get("local_sample_ref") or "",
                "local_test_method_ref": raw.get("local_test_method_ref") or "",
                "canonical_property_code": raw.get("canonical_property_code") or "",
                "raw_value": raw.get("raw_value") if raw.get("raw_value") is not None else "",
                "raw_unit": raw.get("raw_unit") or "",
                "missing_reason": raw.get("missing_reason") or "",
                "table_id": raw.get("table_id") or "",
                "cell_evidence_ids": _join(raw.get("cell_evidence_ids") or []),
                "evidence_ids": _join(evidence_ids),
                **_anchor_fields(_primary_anchor(evidence_ids, anchors)),
                **_review_blanks(),
            }
        )
    missing_table = [
        row
        for row in evidence_dispositions
        if row.get("disposition") == "unresolved_source_table_cells_missing"
    ]
    missing_rows = [
        {
            "evidence_issue_id": f"MISSING-{row['evidence_id']}",
            "evidence_id": row["evidence_id"],
            "final_disposition": row.get("final_disposition") or row["disposition"],
            "candidate_ids": _join(row.get("candidate_ids") or []),
            "chunk_ids": _join(row.get("chunk_ids") or []),
            "reason": row.get("rule") or "",
            **(
                _anchor_fields(anchors[row["evidence_id"]])
                if row["evidence_id"] in anchors
                else _stage2_anchor_fields(stage2_evidence.get(row["evidence_id"]))
            ),
            **_review_blanks(),
        }
        for row in missing_table
    ]
    inheritance_issues = [
        row
        for row in evidence_dispositions
        if row.get("final_disposition") == "unresolved_inheritance"
    ]
    evidence_issue_rows = [
        {
            "issue_id": f"INHERITANCE-{row['evidence_id']}",
            "evidence_id": row["evidence_id"],
            "issue_type": "unresolved_inheritance",
            "current_disposition": row["final_disposition"],
            "reason": (row.get("llm_decision") or {}).get("reason") or row.get("rule") or "",
            **(
                _anchor_fields(anchors[row["evidence_id"]])
                if row["evidence_id"] in anchors
                else _stage2_anchor_fields(stage2_evidence.get(row["evidence_id"]))
            ),
            **_review_blanks(),
        }
        for row in inheritance_issues
    ]
    assessments = _read_jsonl(paths["stage3c"] / "derived_feature_assessment.jsonl")
    referenced_evidence: set[str] = set()
    for rows in (
        samples,
        formulation,
        inheritance_rows,
        procedure_rows,
        method_rows,
        measurement_rows,
        missing_rows,
        evidence_issue_rows,
    ):
        for row in rows:
            raw_ids = str(row.get("evidence_ids") or row.get("evidence_id") or "")
            referenced_evidence.update(item for item in raw_ids.split(";") if item)
    evidence_rows: list[dict[str, Any]] = []
    for evidence_id in sorted(referenced_evidence):
        if evidence_id in anchors:
            evidence_rows.append(
                {
                    "evidence_id": evidence_id,
                    "document_id": DOCUMENT_ID,
                    "source_category": anchors[evidence_id].evidence_source.value,
                    **_anchor_fields(anchors[evidence_id]),
                }
            )
        elif evidence_id in stage2_evidence:
            evidence_rows.append(
                {
                    "evidence_id": evidence_id,
                    "document_id": DOCUMENT_ID,
                    "source_category": "stage2_review_only",
                    **_stage2_anchor_fields(stage2_evidence[evidence_id]),
                }
            )
    missing_refs = sorted(referenced_evidence - set(anchors) - set(stage2_evidence))
    if missing_refs:
        raise PatentStage4AError(f"unresolvable Evidence_Index references: {missing_refs}")
    overview: list[dict[str, Any]] = [
        {"metric": "document_id", "value": DOCUMENT_ID},
        {"metric": "document_type", "value": "patent"},
        {"metric": "canonical_samples", "value": 18},
        {"metric": "formulation_facts", "value": 8},
        {"metric": "unresolved_procedure_assignments", "value": 26},
        {"metric": "quarantined_measurements_shown", "value": 9},
        {"metric": "missing_table_evidence", "value": 20},
        {"metric": "computed_derived_features", "value": 0},
        {"metric": "provider_calls_for_export", "value": 0},
    ]
    provenance: list[dict[str, Any]] = [
        {"binding": key, "sha256": value, "status": "frozen"}
        for key, value in binding.items()
        if key.endswith("sha256")
    ]
    read_me: list[dict[str, Any]] = [
        {
            "topic": "Scope",
            "instruction": (
                "Review only explicit patent facts and unresolved dependencies shown here."
            ),
        },
        {
            "topic": "Human columns",
            "instruction": "Yellow columns are blank. No decision has been prefilled.",
        },
        {
            "topic": "Procedure_Assignment",
            "instruction": (
                "Use assign_sample, assign_series, keep_unresolved, reject_step, or defer."
            ),
        },
        {
            "topic": "Missing table evidence",
            "instruction": (
                "No EvidenceAnchor was fabricated; use add_manual_evidence only "
                "with a real locator."
            ),
        },
        {
            "topic": "Claims/background",
            "instruction": "Claims and background are excluded from acceptable source facts.",
        },
    ]
    sheets: dict[str, list[dict[str, Any]]] = {
        "Patent_Overview": overview,
        "Samples": samples,
        "Formulation": formulation,
        "Inheritance_Relations": inheritance_rows,
        "Procedure_Assignment": procedure_rows,
        "Test_Methods": method_rows,
        "Quarantined_Measurements": measurement_rows,
        "Missing_Table_Evidence": missing_rows,
        "Evidence_Review_Issues": evidence_issue_rows,
        "Derived_Feature_Assessment": assessments,
        "Evidence_Index": evidence_rows,
        "Provenance": provenance,
        "Read_Me": read_me,
    }
    headers = {
        name: list(rows[0].keys()) if rows else ["record_id"] for name, rows in sheets.items()
    }
    human_review_count = sum(
        len(sheets[name])
        for name in (
            "Samples",
            "Formulation",
            "Inheritance_Relations",
            "Procedure_Assignment",
            "Test_Methods",
            "Quarantined_Measurements",
            "Missing_Table_Evidence",
            "Evidence_Review_Issues",
        )
    )
    payload = {
        "version": "patent-stage4a-workbook-payload-v1",
        "sheets": sheets,
        "headers": headers,
        "entity_sheets": [
            "Samples",
            "Formulation",
            "Inheritance_Relations",
            "Procedure_Assignment",
            "Test_Methods",
            "Quarantined_Measurements",
            "Missing_Table_Evidence",
            "Evidence_Review_Issues",
        ],
        "read_only_sheets": [
            "Patent_Overview",
            "Derived_Feature_Assessment",
            "Evidence_Index",
            "Provenance",
            "Read_Me",
        ],
        "human_columns": sorted(HUMAN_COLUMNS),
        "validation_lists": {
            "Samples": {"review_decision": ["accept", "correct", "reject", "defer"]},
            "Formulation": {"review_decision": ["accept", "correct", "reject", "defer"]},
            "Test_Methods": {"review_decision": ["accept", "correct", "reject", "defer"]},
            "Quarantined_Measurements": {
                "review_decision": ["keep_unresolved", "reject_candidate", "defer"]
            },
            "Evidence_Review_Issues": {
                "review_decision": ["keep_unresolved", "reject_candidate", "defer"]
            },
            "Procedure_Assignment": {
                "review_decision": [
                    "assign_sample",
                    "assign_series",
                    "keep_unresolved",
                    "reject_step",
                    "defer",
                ]
            },
            "Inheritance_Relations": {
                "review_decision": [
                    "confirm_override",
                    "keep_unresolved",
                    "reject_override",
                    "defer",
                ]
            },
            "Missing_Table_Evidence": {
                "review_decision": [
                    "add_manual_evidence",
                    "report_missing",
                    "reject_candidate",
                    "defer",
                ]
            },
        },
        "manifest": {
            "workbook_profile": "patent-stage4a-review-v1",
            "document_id": DOCUMENT_ID,
            "revision": REVISION_NAME,
            **binding,
            "evidence_index_coverage": f"{len(referenced_evidence)}/{len(referenced_evidence)}",
            "human_review_row_count": human_review_count,
            "provider_calls": 0,
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
        },
    }
    payload["payload_sha256"] = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    return payload


def prepare() -> dict[str, Any]:
    paths = _paths()
    package, binding = _freeze(paths)
    output = paths["output"]
    payload_path = output / "stage4a_workbook_payload.json"
    if output.exists() and any(output.iterdir()):
        raise PatentStage4AError("write-once Stage 4A revision already exists")
    output.mkdir(parents=True, exist_ok=True)
    payload = _build_payload(paths, package, binding)
    _atomic_json(payload_path, payload)
    return {
        "status": "prepared",
        "provider_calls": 0,
        "payload_path": str(payload_path),
        "payload_sha256": _sha(payload_path),
        "revision_dir": str(output),
    }


def validate_patent_stage4a(output: Path) -> dict[str, Any]:
    issues: list[str] = []
    workbook_path = output / "review_workbook.xlsx"
    report_path = output / "stage4a_report.json"
    export_manifest = output / "export_manifest.json"
    for path in (workbook_path, report_path, export_manifest):
        if not path.is_file():
            issues.append(f"missing:{path.name}")
    if issues:
        return {"valid": False, "status": "corrupt", "issues": issues}
    workbook = load_workbook(workbook_path, data_only=False, read_only=False)
    expected = [*EXPECTED_SHEETS, "__Manifest"]
    if workbook.sheetnames != expected:
        issues.append(f"sheet_order:{workbook.sheetnames}")
    evidence_ids: list[str] = []
    if "Evidence_Index" in workbook.sheetnames:
        sheet = workbook["Evidence_Index"]
        headers = [cell.value for cell in sheet[1]]
        if "evidence_id" not in headers:
            issues.append("Evidence_Index missing evidence_id")
        else:
            column = headers.index("evidence_id") + 1
            evidence_ids = [
                str(sheet.cell(row=row, column=column).value)
                for row in range(2, sheet.max_row + 1)
                if sheet.cell(row=row, column=column).value
            ]
            if len(evidence_ids) != len(set(evidence_ids)):
                issues.append("Evidence_Index IDs are not unique")
    for name in EXPECTED_SHEETS:
        sheet = workbook[name]
        headers = [cell.value for cell in sheet[1]]
        for column_name in HUMAN_COLUMNS & set(headers):
            column = headers.index(column_name) + 1
            for row in range(2, sheet.max_row + 1):
                value = sheet.cell(row=row, column=column).value
                if value not in (None, ""):
                    issues.append(f"prefilled_human_column:{name}:{row}:{column_name}")
    if (
        "Procedure_Assignment" in workbook.sheetnames
        and workbook["Procedure_Assignment"].max_row - 1 != 26
    ):
        issues.append("Procedure_Assignment does not contain 26 rows")
    if (
        "Quarantined_Measurements" in workbook.sheetnames
        and workbook["Quarantined_Measurements"].max_row - 1 != 9
    ):
        issues.append("Quarantined_Measurements does not contain 9 rows")
    if (
        "Missing_Table_Evidence" in workbook.sheetnames
        and workbook["Missing_Table_Evidence"].max_row - 1 != 20
    ):
        issues.append("Missing_Table_Evidence does not contain 20 rows")
    manifest_sheet = workbook["__Manifest"]
    manifest = {
        str(manifest_sheet.cell(row=row, column=1).value): manifest_sheet.cell(
            row=row, column=2
        ).value
        for row in range(2, manifest_sheet.max_row + 1)
    }
    if manifest.get("workbook_profile") != "patent-stage4a-review-v1":
        issues.append("workbook profile mismatch")
    if manifest.get("stage3c_revision") != STAGE3C_REVISION:
        issues.append("Stage 3C fingerprint mismatch")
    if manifest.get("stage3b_revision") != "patent-stage3b-execution-r1":
        issues.append("Stage 3B fingerprint mismatch")
    if str(manifest.get("evidence_index_coverage")) != f"{len(evidence_ids)}/{len(evidence_ids)}":
        issues.append("Evidence_Index coverage mismatch")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("workbook_profile") != "patent-stage4a-review-v1":
        issues.append("report workbook profile mismatch")
    if int(report.get("provider_calls", -1)) != 0:
        issues.append("provider_calls_nonzero")
    return {"valid": not issues, "status": "valid" if not issues else "corrupt", "issues": issues}


def finalize(workbook_source: Path) -> dict[str, Any]:
    paths = _paths()
    package, binding = _freeze(paths)
    del package
    output = paths["output"]
    payload_path = output / "stage4a_workbook_payload.json"
    if not payload_path.is_file():
        raise PatentStage4AError("workbook payload is missing")
    workbook_target = output / "review_workbook.xlsx"
    _atomic_bytes(workbook_target, workbook_source.read_bytes())
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    counts = {name: len(rows) for name, rows in payload["sheets"].items()}
    report = Stage4AReport(
        document_id=DOCUMENT_ID,
        status="validated",
        source_hash=binding["source_hash"],
        stage3c_package_hash=_sha(paths["stage3c"] / "normalized_document_package.json"),
        workbook_path=str(workbook_target),
        workbook_content_fingerprint=_sha(workbook_target),
        sheet_row_counts=counts,
        summary_counts={
            "human_review_rows": payload["manifest"]["human_review_row_count"],
            "procedure_assignment_rows": 26,
            "quarantined_measurement_rows": 9,
            "missing_table_evidence_rows": 20,
            "evidence_index_rows": len(payload["sheets"]["Evidence_Index"]),
        },
        provider_calls=0,
        database_writes=0,
        patent_inheritance_status="materialized_with_override_unresolved",
        journal_relation_path_validated=False,
        stage4b_recommended=False,
        warnings=["Workbook was exported only; no human decisions were imported."],
    ).model_dump(mode="json")
    report["workbook_profile"] = "patent-stage4a-review-v1"
    report["stage3b_report_sha256"] = binding["stage3b_report_sha256"]
    report["stage3c_report_sha256"] = binding["stage3c_report_sha256"]
    report["stage3c_checkpoint_sha256"] = binding["stage3c_checkpoint_sha256"]
    report["stage3c_scale_readiness_sha256"] = binding["stage3c_scale_readiness_sha256"]
    _atomic_json(output / "stage4a_report.json", report)
    export_manifest = {
        "version": "patent-stage4a-export-manifest-v1",
        "document_id": DOCUMENT_ID,
        "revision": REVISION_NAME,
        "workbook_sha256": _sha(workbook_target),
        "payload_sha256": _sha(payload_path),
        "sheet_row_counts": counts,
        "input_bindings": binding,
        "provider_calls": 0,
    }
    _atomic_json(output / "export_manifest.json", export_manifest)
    validation = validate_patent_stage4a(output)
    if not validation["valid"]:
        raise PatentStage4AError(f"workbook validation failed: {validation}")
    pointer = {
        "version": "stage4a-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "revision": REVISION_NAME,
        "relative_path": f"revisions/{REVISION_NAME}",
        "workbook_sha256": _sha(workbook_target),
        "stage4a_report_sha256": _sha(output / "stage4a_report.json"),
        "export_manifest_sha256": _sha(output / "export_manifest.json"),
        "stage3c_checkpoint_sha256": binding["stage3c_checkpoint_sha256"],
        "legacy_root_status": "inactive_stale",
    }
    if paths["pointer"].exists():
        existing = json.loads(paths["pointer"].read_text(encoding="utf-8"))
        if existing != pointer:
            raise PatentStage4AError("write-once Stage 4A pointer differs")
    else:
        _atomic_json(paths["pointer"], pointer)
    return {
        "status": "valid",
        "resumed": False,
        "provider_calls": 0,
        "workbook_path": str(workbook_target),
        "workbook_sha256": _sha(workbook_target),
        "sheet_row_counts": counts,
        "human_review_rows": payload["manifest"]["human_review_row_count"],
        "evidence_index_coverage": payload["manifest"]["evidence_index_coverage"],
        "validation": validation,
    }


def resume() -> dict[str, Any]:
    paths = _paths()
    _package, binding = _freeze(paths)
    output = paths["output"]
    manifest = json.loads((output / "export_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("input_bindings") != binding:
        raise PatentStage4AError("resume input binding mismatch")
    if manifest["workbook_sha256"] != _sha(output / "review_workbook.xlsx"):
        raise PatentStage4AError("resume workbook SHA mismatch")
    validation = validate_patent_stage4a(output)
    if not validation["valid"]:
        raise PatentStage4AError(f"resume validation failed: {validation}")
    return {
        "status": "valid",
        "resumed": True,
        "provider_calls": 0,
        "workbook_sha256": manifest["workbook_sha256"],
        "stage4a_report_sha256": _sha(output / "stage4a_report.json"),
        "export_manifest_sha256": _sha(output / "export_manifest.json"),
        "validation": validation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--finalize", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if sum(bool(value) for value in (args.prepare, args.finalize, args.resume)) != 1:
        raise PatentStage4AError("choose exactly one of --prepare/--finalize/--resume")
    result = prepare() if args.prepare else finalize(args.finalize) if args.finalize else resume()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
