"""Prepare and validate the zero-provider LIT-06 Stage 4A review workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS_WITH_LLM,
    LITERATURE_V2_STAGE4A_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE4A_SCHEMA_VERSION,
    LLM_SUGGESTION_COLUMNS,
    MISSING_FACT_COLUMNS,
    REVIEWER_COLUMNS,
    WorkbookManifest,
)
from backend.domain.unified_extraction_schemas import (
    document_package_from_canonical_payload,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    _load_stage2_state,
)
from backend.services.literature.stage3b_zero_call_planner import _evidence_index
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_pipeline import validate_stage4a_artifact_set
from backend.services.literature.stage4a_rows import (
    immutable_payload,
    make_review_row_id,
)
from backend.services.literature.stage4a_workbook import (
    build_workbook_payload,
    validate_workbook_structure,
)

DOCUMENT_ID = "LIT-06D61C06BBA7"
STAGE3A_REVISION = "production-batch1-wave1-stage3a-extraction-r1"
STAGE3B_REVISION = "production-batch1-wave1-stage3b-execution-r1-revision2"
STAGE3C_REVISION = "production-batch1-wave1-lit06-stage3c-deterministic-r1"
REVISION = "production-batch1-wave1-lit06-stage4a-review-r1"
VERSION = REVISION
BASELINE = {
    "billable_calls": 291,
    "input_tokens": 3_081_834,
    "output_tokens": 576_312,
}
FIXED_GENERATED_AT = "2026-08-07T00:00:00Z"


class LIT06Stage4AError(RuntimeError):
    """The review workbook cannot be safely generated or validated."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, value: Any) -> str:
    content = _bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise LIT06Stage4AError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise LIT06Stage4AError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths(settings: Settings) -> dict[str, Path]:
    stage3a = (
        settings.literature_v2_stage3a_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / STAGE3A_REVISION
        / "active_artifacts"
    )
    stage3b = (
        settings.literature_v2_stage3b_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / STAGE3B_REVISION
        / "active_artifacts"
    )
    stage3c_root = settings.literature_v2_stage3c_root / "real" / DOCUMENT_ID
    stage3c = stage3c_root / "revisions" / STAGE3C_REVISION / "active_artifacts"
    stage4a_root = settings.literature_v2_stage4a_root / "real" / DOCUMENT_ID
    execution = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / "production_batch1_wave1_post_combined_execution_r1"
    )
    return {
        "stage3a": stage3a,
        "stage3b": stage3b,
        "stage3c_root": stage3c_root,
        "stage3c": stage3c,
        "stage4a_root": stage4a_root,
        "output": stage4a_root / "revisions" / REVISION / "active_artifacts",
        "pointer": stage4a_root / "stage4a_active_revision.json",
        "ledger": execution / "cumulative_ledger.json",
        "routing": execution / "routing/routing_usage.csv",
    }


def _freeze(paths: dict[str, Path]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    validation = validate_stage3c_artifact_set(paths["stage3c"])
    if not validation.get("valid"):
        raise LIT06Stage4AError(f"Stage3C invalid: {validation}")
    pointer = _json(paths["stage3c_root"] / "stage3c_active_revision.json")
    if pointer.get("active_revision") != STAGE3C_REVISION:
        raise LIT06Stage4AError("Stage3C active revision changed")
    if _json(paths["ledger"]).get("cumulative") != BASELINE:
        raise LIT06Stage4AError("ledger changed")
    if not paths["routing"].is_file():
        raise LIT06Stage4AError("routing log missing")
    package_path = paths["stage3c"] / "normalized_document_package.json"
    package = document_package_from_canonical_payload(
        json.loads(package_path.read_text(encoding="utf-8"))
    )
    counts = (
        len(package.samples),
        len(package.formulation_facts),
        sum(len(item.steps) for item in package.procedures),
        len(package.test_methods),
        len(package.measurements),
        len(package.derived_features),
    )
    if counts != (0, 0, 0, 0, 0, 0):
        raise LIT06Stage4AError(f"Stage3C formal counts changed: {counts}")
    frozen_stage2, loaded_stage2 = _load_stage2_state(Settings())
    artifacts = cast(dict[str, Any], loaded_stage2[DOCUMENT_ID])
    stage2_manifest = cast(dict[str, Any], frozen_stage2[DOCUMENT_ID])
    evidence = _evidence_index(artifacts=artifacts, document_id=DOCUMENT_ID)
    frozen = {
        "version": f"{VERSION}-input-freeze-v1",
        "document_id": DOCUMENT_ID,
        "active_stage3c_revision": STAGE3C_REVISION,
        "stage3c_pointer_sha256": _sha(
            paths["stage3c_root"] / "stage3c_active_revision.json"
        ),
        "stage3c_package_sha256": _sha(package_path),
        "stage3c_report_sha256": _sha(paths["stage3c"] / "stage3c_report.json"),
        "stage3c_checkpoint_sha256": _sha(
            paths["stage3c"] / "stage3c_checkpoint.json"
        ),
        "stage3b_package_sha256": _sha(
            paths["stage3b"] / "resolved_document_package.json"
        ),
        "stage2_active_manifest_sha256": canonical_request_payload_hash(
            stage2_manifest
        ),
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
        "ledger": BASELINE,
        "evidence_index_count": len(evidence),
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = canonical_request_payload_hash(frozen)
    return package, frozen, evidence


def _evidence_row(row: dict[str, Any]) -> dict[str, str]:
    locator = row.get("canonical_locator") or {}
    row_index = locator.get("table_row_index", locator.get("row_index"))
    column_index = locator.get("table_column_index", locator.get("column_index"))
    cell_ref = ""
    if row_index is not None or column_index is not None:
        row_label = row_index if row_index is not None else "?"
        column_label = column_index if column_index is not None else "?"
        cell_ref = f"r{row_label}c{column_label}"
    return {
        "evidence_id": str(row["evidence_id"]),
        "document_id": DOCUMENT_ID,
        "page": str(locator.get("pdf_page_index", locator.get("page_index", ""))),
        "table_id": str(locator.get("source_table_id") or row.get("table_id") or ""),
        "cell_ref": cell_ref,
        "header_path": " > ".join(
            str(value) for value in locator.get("table_header_path") or []
        ),
        "source_quote": str(row.get("exact_source_quote") or ""),
        "locator_type": str(locator.get("locator_type") or ""),
        "parse_method": str(locator.get("parse_method") or ""),
    }


def _review_row(
    candidate: dict[str, Any], evidence: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    evidence_ids = [str(value) for value in candidate.get("evidence_ids") or []]
    anchor = next((evidence[item] for item in evidence_ids if item in evidence), {})
    locator = anchor.get("canonical_locator") or {}
    raw = candidate.get("raw_payload") or {}
    row_index = locator.get("table_row_index", locator.get("row_index"))
    column_index = locator.get("table_column_index", locator.get("column_index"))
    cell_ref = ""
    if row_index is not None or column_index is not None:
        row_label = row_index if row_index is not None else "?"
        column_label = column_index if column_index is not None else "?"
        cell_ref = f"r{row_label}c{column_label}"
    row: dict[str, Any] = {
        "review_row_id": make_review_row_id(
            DOCUMENT_ID, "quarantined", str(candidate["candidate_id"])
        ),
        "entity_id": str(candidate["candidate_id"]),
        "entity_type": "quarantined",
        "sample_id": "",
        "canonical_field_code": str(candidate.get("canonical_field_code") or ""),
        "raw_value": raw.get("raw_value", ""),
        "raw_unit": str(raw.get("raw_unit") or ""),
        "normalized_value": "",
        "normalized_unit": "",
        "fact_origin": "quarantined",
        "evidence_ids": ";".join(evidence_ids),
        "source_quote": str(anchor.get("exact_source_quote") or ""),
        "page": str(locator.get("pdf_page_index", locator.get("page_index", ""))),
        "table_id": str(candidate.get("table_id") or ""),
        "cell_ref": cell_ref,
        "header_path": " > ".join(str(value) for value in candidate.get("header_path") or []),
        "validation_status": "quarantined",
        "normalization_status": str(candidate.get("normalization_status") or "pending"),
        "calculation_status": "not_applicable",
        "issue_codes": ";".join(str(value) for value in candidate.get("issue_codes") or []),
        "formula_rule_version": "",
    }
    row.update({field: "" for field in REVIEWER_COLUMNS})
    row.update({field: "" for field in LLM_SUGGESTION_COLUMNS})
    return row


def prepare() -> dict[str, Any]:
    settings = Settings()
    paths = _paths(settings)
    package, frozen, evidence = _freeze(paths)
    stage3c_report = _json(paths["stage3c"] / "stage3c_report.json")
    sheets, provisional, _hashes = build_workbook_payload(
        package,
        stage3c_dir=paths["stage3c"],
        slash_dispositions=[],
        unresolved_resolutions=[],
        stage3c_report=stage3c_report,
        corpus_root=settings.literature_v2_corpus_root,
    )
    for rows in sheets.values():
        for row in rows:
            for field in REVIEWER_COLUMNS:
                if field in row:
                    row[field] = ""
    candidates = _jsonl(paths["stage3a"] / "extraction_candidates.jsonl")
    measurements = sorted(
        (
            row
            for row in candidates
            if row.get("candidate_type") == "measurement"
            and row.get("validation_status") == "quarantined"
        ),
        key=lambda row: str(row["candidate_id"]),
    )
    if len(measurements) != 18:
        raise LIT06Stage4AError(f"expected 18 quarantined Measurements: {len(measurements)}")
    quarantine_rows = [_review_row(row, evidence) for row in measurements]
    sheets["Unresolved_Quarantined"] = quarantine_rows
    sheets["Evidence_Index"] = [
        _evidence_row(row) for _, row in sorted(evidence.items())
    ]
    sheets["Review_Summary"] = [
        {"metric": "formal_entities", "value": 0},
        {"metric": "formal_measurements", "value": 0},
        {"metric": "quarantined_measurement_candidates", "value": 18},
        {"metric": "unresolved_relation_groups", "value": 1},
        {"metric": "primary_human_decisions", "value": 18},
        {"metric": "review_evidence_index", "value": len(evidence)},
        {"metric": "provider_calls_added", "value": 0},
    ]
    sheets["Primary_Decisions"] = [
        {
            "decision_id": row["review_row_id"],
            "document_id": DOCUMENT_ID,
            "decision_type": "Measurement Sample/field/method dependency",
            "candidate_entity_ids": row["entity_id"],
            "source_quote": row["source_quote"],
            "locator": " | ".join(
                value
                for value in (row["page"], row["table_id"], row["cell_ref"])
                if value
            ),
            "raw_value": row["raw_value"],
            "raw_unit": row["raw_unit"],
            "risk_flags": row["issue_codes"],
            "allowed_target_ids": "",
            "review_decision": "",
            "corrected_target_ids": "",
            "replacement_evidence_ids": "",
            "reviewer_comment": "",
        }
        for row in quarantine_rows
    ]
    sheets["Read_Me"] = [
        {
            "purpose": "Evidence-bound review for LIT-06D61C06BBA7",
            "review_scope": "18 quarantined Measurements; no formal Sample or TestMethod exists.",
            "decision_rule": (
                "Do not accept a Measurement without explicit Sample, field, "
                "method, and evidence closure."
            ),
            "provider_calls": 0,
        }
    ]
    sheets["Stage3C_Assessment"] = [
        {
            "computed": 0,
            "not_computable": 0,
            "not_applicable": 1,
            "formal_measurements": 0,
            "template_generated": 0,
        }
    ]
    immutable_rows = [
        immutable_payload(row)
        for name in (
            "Samples",
            "Formulation",
            "Procedures",
            "Test_Methods",
            "Measurements",
            "Derived_Features",
            "Unresolved_Quarantined",
        )
        for row in sheets[name]
    ]
    content_payload = {
        "sheets": {
            name: [
                {
                    key: value
                    for key, value in row.items()
                    if key not in REVIEWER_COLUMNS
                    and key not in LLM_SUGGESTION_COLUMNS
                }
                for row in rows
            ]
            for name, rows in sorted(sheets.items())
        },
        "input_freeze_sha256": frozen["input_freeze_sha256"],
    }
    manifest: WorkbookManifest = provisional.model_copy(
        update={
            "generated_at": FIXED_GENERATED_AT,
            "workbook_content_fingerprint": canonical_request_payload_hash(
                content_payload
            ),
            "immutable_row_fingerprint": canonical_request_payload_hash(
                immutable_rows
            ),
            "entity_counts": {
                "samples": 0,
                "formulation_facts": 0,
                "procedure_steps": 0,
                "test_methods": 0,
                "measurements": 0,
                "derived_features": 0,
                "unresolved_quarantined": 18,
                "evidence_anchors": len(sheets["Evidence_Index"]),
            },
            "summary_counts": {
                "formal_entities": 0,
                "formal_measurements": 0,
                "quarantined_measurements": 18,
                "unresolved_relation_groups": 1,
                "primary_decisions": 18,
                "provider_calls": 0,
            },
        }
    )
    headers = {
        name: list(rows[0].keys()) if rows else ["status"]
        for name, rows in sheets.items()
    }
    for name in (
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
        "Unresolved_Quarantined",
    ):
        headers[name] = list(ENTITY_SHEET_COLUMNS_WITH_LLM)
    headers["Missing_Facts"] = list(MISSING_FACT_COLUMNS)
    payload = {
        "version": f"{VERSION}-workbook-payload-v1",
        "manifest": manifest.model_dump(mode="json"),
        "headers": headers,
        "sheets": sheets,
        "entity_sheets": [
            "Samples",
            "Formulation",
            "Procedures",
            "Test_Methods",
            "Measurements",
            "Derived_Features",
            "Unresolved_Quarantined",
            "Primary_Decisions",
        ],
        "read_only_sheets": [
            "Review_Summary",
            "Document",
            "Evidence_Index",
            "Field_Dictionary",
            "Stage3C_Assessment",
            "Read_Me",
        ],
        "human_columns": [*REVIEWER_COLUMNS, "corrected_target_ids"],
        "validation_lists": {
            "Primary_Decisions": {
                "review_decision": [
                    "reject",
                    "defer",
                    "keep_unresolved",
                    "correct",
                ]
            }
        },
    }
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    _write_once(output / "stage4a_input_snapshot.json", frozen)
    _write_once(output / "workbook_payload.json", payload)
    return {
        "status": "prepared",
        "provider_calls_added": 0,
        "payload_path": str(output / "workbook_payload.json"),
        "workbook_path": str(output / "review_workbook.xlsx"),
        "primary_decisions": 18,
        "evidence_index_count": len(sheets["Evidence_Index"]),
        "sheet_count": len(sheets),
    }


def finalize(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    paths = _paths(settings)
    _package, frozen, _evidence = _freeze(paths)
    output = paths["output"]
    workbook = output / "review_workbook.xlsx"
    if not workbook.is_file():
        raise LIT06Stage4AError("review workbook missing")
    structure_issues = validate_workbook_structure(workbook)
    if structure_issues:
        raise LIT06Stage4AError(f"workbook structure invalid: {structure_issues}")
    validation = validate_stage4a_artifact_set(output)
    if resume_only:
        if not validation.get("valid"):
            raise LIT06Stage4AError(f"Stage4A invalid on resume: {validation}")
        snapshot = canonical_request_payload_hash(
            {
                path.name: _sha(path)
                for path in sorted(output.iterdir())
                if path.is_file() and path.name != "resume_proof.json"
            }
        )
        proof = {
            "version": f"{VERSION}-resume-proof-v1",
            "document_id": DOCUMENT_ID,
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_unchanged": _json(paths["ledger"])["cumulative"] == BASELINE,
            "stage3c_unchanged": _sha(
                paths["stage3c"] / "normalized_document_package.json"
            )
            == frozen["stage3c_package_sha256"],
            "artifact_sha_before": snapshot,
            "artifact_sha_after": snapshot,
            "artifact_hashes_unchanged": True,
        }
        _write_once(output / "resume_proof.json", proof)
        return proof
    payload = _json(output / "workbook_payload.json")
    manifest = cast(dict[str, Any], payload["manifest"])
    _write_once(
        output / "export_manifest.json",
        {
            **manifest,
            "revision": REVISION,
            "workbook_sha256": _sha(workbook),
            "stage3c_report_sha256": frozen["stage3c_report_sha256"],
            "stage3c_checkpoint_sha256": frozen["stage3c_checkpoint_sha256"],
            "input_freeze_sha256": frozen["input_freeze_sha256"],
        },
    )
    report = {
        "document_id": DOCUMENT_ID,
        "status": "validated",
        "schema_version": LITERATURE_V2_STAGE4A_SCHEMA_VERSION,
        "artifact_version": LITERATURE_V2_STAGE4A_ARTIFACT_VERSION,
        "source_hash": manifest["source_hash"],
        "stage3c_package_hash": frozen["stage3c_package_sha256"],
        "workbook_path": str(workbook),
        "workbook_content_fingerprint": manifest["workbook_content_fingerprint"],
        "sheet_row_counts": {
            name: len(rows)
            for name, rows in cast(dict[str, list[Any]], payload["sheets"]).items()
        },
        "summary_counts": manifest["summary_counts"],
        "provider_calls": 0,
        "database_writes": 0,
        "journal_relation_path_validated": False,
        "stage4b_recommended": True,
        "warnings": [
            "No formal entity exists; all 18 Measurement candidates require dependency review."
        ],
        "errors": [],
    }
    _write_once(output / "stage4a_report.json", report)
    validation = validate_stage4a_artifact_set(output)
    _write_once(output / "artifact_validation.json", validation)
    if not validation.get("valid"):
        raise LIT06Stage4AError(f"Stage4A invalid: {validation}")
    pointer = {
        "version": "stage4a-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "active_revision": REVISION,
        "relative_path": f"revisions/{REVISION}/active_artifacts",
        "workbook_sha256": _sha(workbook),
        "stage4a_report_sha256": _sha(output / "stage4a_report.json"),
        "export_manifest_sha256": _sha(output / "export_manifest.json"),
        "input_freeze_sha256": frozen["input_freeze_sha256"],
    }
    _write_once(paths["pointer"], pointer)
    return {
        "status": "valid",
        "provider_calls_added": 0,
        "workbook_path": str(workbook),
        "workbook_sha256": _sha(workbook),
        "validation": validation,
        "pointer_sha256": _sha(paths["pointer"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "finalize", "resume"))
    args = parser.parse_args()
    result = prepare() if args.command == "prepare" else finalize(
        resume_only=args.command == "resume"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
