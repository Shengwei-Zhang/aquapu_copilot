"""Write-once Stage 4A workbook payload and deterministic validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS_WITH_LLM,
    LITERATURE_REVIEW_WORKBOOK_VERSION,
    LITERATURE_V2_CALCULATION_VERSION,
    LLM_SUGGESTION_COLUMNS,
    MISSING_FACT_COLUMNS,
    REVIEWER_COLUMNS,
    Stage4AReport,
)
from backend.domain.literature_v2 import (
    LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
    LITERATURE_V2_LOCATOR_VERSION,
    LITERATURE_V2_NORMALIZATION_VERSION,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3c_deterministic import (
    APPROVED_LEDGER_SHA256,
    DOCUMENT_ID,
    validate_deterministic_stage3c,
)
from backend.services.literature.stage3c_deterministic import (
    REVISION_NAME as STAGE3C_REVISION,
)
from backend.services.literature.stage4a_import import validate_review_decisions
from backend.services.literature.stage4a_rows import immutable_payload
from backend.services.literature.stage4a_workbook import (
    build_workbook_payload,
    read_manifest,
    sheet_row_counts,
    validate_workbook_structure,
)

REVISION_NAME = "stage4a-deterministic-r1"
WORKBOOK_NAME = "review_workbook.xlsx"
PREPARED_PAYLOAD_NAME = "stage4a_workbook_payload.json"
EXPECTED_STAGE3C_REPORT_SHA256 = (
    "5f1929e40ec8fa3f97194ccb59a04c141c85e83114e157067d7e3bd4676bb683"
)
EXPECTED_STAGE3C_CHECKPOINT_SHA256 = (
    "02dfda9ffe4d8824eac9a37f61d5e6eaac006a7ed022ca1ba23099c16f058f80"
)
EXPECTED_STAGE3B_REPORT_SHA256 = (
    "49cf5642f4c21032408722abf0cf86cd9a6ac5b1d0b685a303131fcb6e62c522"
)

QUARANTINED_HEADERS = [
    "candidate_id",
    "disposition",
    "issue_codes",
    "sample_id",
    "test_method_id",
    "canonical_field_code",
    "raw_value",
    "raw_unit",
    "evidence_ids",
    "source_quote",
    "page",
    "table_id",
    "cell_ref",
    "header_path",
    "recovery_class",
    "review_status",
]
UNRESOLVED_RELATION_HEADERS = [
    "pack_id",
    "terminal_status",
    "source_candidate_id",
    "target_candidate_id",
    "target_canonical_id",
    "decision",
    "evidence_ids",
    "confidence",
    "reason",
    "review_status",
]
PROVENANCE_HEADERS = ["binding", "sha256", "relative_path", "status"]
EVIDENCE_REVIEW_HEADERS = [
    "issue_id",
    "evidence_id",
    "disposition",
    "source_quote",
    "page",
    "locator_type",
    "context_pack_ids",
    "reason",
    "review_status",
]
DERIVED_TRACE_HEADERS = [
    "feature_id",
    "sample_id",
    "canonical_field_code",
    "calculation_status",
    "formula_version",
    "input_fact_ids",
    "input_procedure_step_ids",
    "evidence_ids",
    "procedure_id",
    "selected_step_ordinal",
    "sample_applicability_basis",
    "sample_applicability_valid",
]


class DeterministicStage4AError(RuntimeError):
    """Fail-closed deterministic Stage 4A error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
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
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths() -> dict[str, Path]:
    root = _root()
    stage3a = (
        root
        / "data/real_data/literature/04_stage3a/documents/real"
        / DOCUMENT_ID
    )
    stage3b_run = (
        root
        / "data/real_data/literature/05_stage3b/documents/real"
        / DOCUMENT_ID
        / "revisions/stage3b-run-r4"
    )
    stage3b = stage3b_run / "active_artifacts_revision2"
    stage3c = (
        root
        / "data/real_data/literature/07_stage3c/documents/real"
        / DOCUMENT_ID
        / "revisions"
        / STAGE3C_REVISION
    )
    stage4a_root = (
        root
        / "data/real_data/literature/08_stage4a/documents/real"
        / DOCUMENT_ID
    )
    return {
        "root": root,
        "stage2": root
        / "data/real_data/literature/03_stage2/documents/real"
        / DOCUMENT_ID,
        "stage3a": stage3a,
        "stage3b": stage3b,
        "stage3b_run": stage3b_run,
        "stage3c": stage3c,
        "stage4a_root": stage4a_root,
        "output": stage4a_root / "revisions" / REVISION_NAME,
        "ledger": root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / DOCUMENT_ID
        / "billable_budget_ledger.json",
    }


def _locator(anchor: Any | None) -> dict[str, str]:
    if anchor is None:
        return {
            "source_quote": "",
            "page": "",
            "table_id": "",
            "cell_ref": "",
            "header_path": "",
        }
    locator = anchor.canonical_locator
    page = (
        locator.pdf_page_index
        if locator and locator.pdf_page_index is not None
        else anchor.pdf_page_index
    )
    table_id = locator.source_table_id if locator else None
    cell_ref = ""
    if locator and (
        locator.table_row_index is not None or locator.table_column_index is not None
    ):
        cell_ref = (
            f"r{locator.table_row_index if locator.table_row_index is not None else '?'}"
            f"c{locator.table_column_index if locator.table_column_index is not None else '?'}"
        )
    return {
        "source_quote": anchor.source_quote or "",
        "page": "" if page is None else str(page),
        "table_id": table_id or "",
        "cell_ref": cell_ref,
        "header_path": " > ".join(
            str(item) for item in (locator.table_header_path if locator else [])
        ),
    }


def _quarantine_rows(
    package: Any,
    stage3a_candidates: list[dict[str, Any]],
    resolutions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates = {
        str(row.get("candidate_id")): row for row in stage3a_candidates
    }
    anchors = {
        anchor.evidence_id: anchor for anchor in package.evidence_anchors
    }
    recovery = {
        "quarantine_appearance_no_promotion": "human_review_recoverable",
        "provider_linkage_required": "new_llm_relation_required",
        "quarantine_dependency_dropped": "not_recoverable_under_frozen_dependencies",
    }
    rows: list[dict[str, Any]] = []
    for resolution in resolutions:
        if not (
            resolution.get("candidate_type") == "measurement"
            and resolution.get("status") == "quarantined"
        ):
            continue
        candidate = candidates.get(str(resolution.get("candidate_id"))) or {}
        raw = candidate.get("raw_payload") or {}
        evidence_ids = list(resolution.get("evidence_ids") or [])
        primary = next(
            (anchors[evidence_id] for evidence_id in evidence_ids if evidence_id in anchors),
            None,
        )
        rows.append(
            {
                "candidate_id": resolution.get("candidate_id"),
                "disposition": resolution.get("disposition"),
                "issue_codes": ";".join(resolution.get("issue_codes") or []),
                "sample_id": resolution.get("sample_id") or "",
                "test_method_id": resolution.get("test_method_id") or "",
                "canonical_field_code": raw.get("canonical_property_code") or "",
                "raw_value": raw.get("raw_value"),
                "raw_unit": raw.get("raw_unit") or "",
                "evidence_ids": ";".join(evidence_ids),
                **_locator(primary),
                "recovery_class": recovery.get(
                    str(resolution.get("disposition")), "unclassified"
                ),
                "review_status": "read_only_pending",
            }
        )
    return rows


def _unresolved_relation_rows(pack_matrix: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pack in pack_matrix.get("packs") or []:
        if pack.get("terminal_status") != "unresolved_for_review":
            continue
        suggestions = (pack.get("response") or {}).get("suggestions") or []
        if not suggestions:
            suggestions = [{}]
        for suggestion in suggestions:
            rows.append(
                {
                    "pack_id": pack.get("pack_id"),
                    "terminal_status": pack.get("terminal_status"),
                    "source_candidate_id": suggestion.get("source_candidate_id") or "",
                    "target_candidate_id": suggestion.get("target_candidate_id") or "",
                    "target_canonical_id": suggestion.get("target_canonical_id") or "",
                    "decision": suggestion.get("decision") or "unresolved",
                    "evidence_ids": ";".join(suggestion.get("evidence_ids") or []),
                    "confidence": suggestion.get("confidence"),
                    "reason": suggestion.get("reason") or "",
                    "review_status": "read_only_pending",
                }
            )
    return rows


def _evidence_review_rows(paths: dict[str, Path]) -> list[dict[str, Any]]:
    matrix = json.loads(
        (
            paths["stage3a"]
            / "stage3a_completeness_repair_wave_8aad_evidence_matrix.json"
        ).read_text(encoding="utf-8")
    )
    row = next(
        (
            item
            for item in matrix.get("rows") or []
            if item.get("evidence_id") == "EVD-AA96A1980BA5D60E4148"
        ),
        None,
    )
    if row is None:
        raise DeterministicStage4AError("EVD-AA96 evidence matrix row is missing")
    locator = row.get("canonical_locator") or {}
    return [
        {
            "issue_id": "ISSUE-D562BFAA7C226CFC",
            "evidence_id": row["evidence_id"],
            "disposition": "unresolved_for_review",
            "source_quote": row.get("exact_source_quote") or "",
            "page": locator.get("pdf_page_index"),
            "locator_type": locator.get("locator_type") or "",
            "context_pack_ids": ";".join(
                str(item.get("context_pack_id"))
                for item in row.get("chunk_context_packs") or []
            ),
            "reason": (
                "Distinct-locator 250 mL label has ambiguous semantic sample linkage; "
                "retained as an evidence-level issue, not a candidate."
            ),
            "review_status": "read_only_pending",
        }
    ]


def _provenance_rows(paths: dict[str, Path]) -> list[dict[str, Any]]:
    bindings = [
        (
            "stage3b_active_report",
            paths["stage3b_run"]
            / "stage3b_r4_consolidated_reconciliation_report_revision2.json",
            "active",
        ),
        ("stage3c_report", paths["stage3c"] / "stage3c_report.json", "active"),
        (
            "stage3c_checkpoint",
            paths["stage3c"] / "stage3c_checkpoint.json",
            "active",
        ),
        (
            "scale_readiness_report",
            paths["stage3c"] / "scale_readiness_report.json",
            "active",
        ),
        (
            "derived_feature_trace_audit",
            paths["stage3c"] / "derived_feature_trace_audit.json",
            "active",
        ),
    ]
    return [
        {
            "binding": name,
            "sha256": _sha(path),
            "relative_path": str(path.relative_to(paths["root"])),
            "status": status,
        }
        for name, path, status in bindings
    ]


def _apply_blank_human_columns(sheets: dict[str, list[dict[str, Any]]]) -> None:
    for rows in sheets.values():
        for row in rows:
            for column in REVIEWER_COLUMNS:
                if column in row:
                    row[column] = ""


def _derived_trace_rows(stage3c_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "feature_id": row["feature_id"],
            "sample_id": row["sample_id"],
            "canonical_field_code": row["canonical_field_code"],
            "calculation_status": row["calculation_status"],
            "formula_version": row["formula_version"],
            "input_fact_ids": ";".join(row.get("input_fact_ids") or []),
            "input_procedure_step_ids": ";".join(
                row.get("input_procedure_step_ids") or []
            ),
            "evidence_ids": ";".join(row.get("input_evidence_ids") or []),
            "procedure_id": row.get("procedure_id") or "",
            "selected_step_ordinal": row.get("selected_step_ordinal"),
            "sample_applicability_basis": (
                row.get("sample_applicability_basis") or ""
            ),
            "sample_applicability_valid": row.get(
                "sample_applicability_valid"
            ),
        }
        for row in _read_jsonl(stage3c_dir / "derived_feature_trace.jsonl")
    ]


def _ensure_evidence_review_index(
    sheets: dict[str, list[dict[str, Any]]],
    evidence_review_rows: list[dict[str, Any]],
) -> None:
    existing = {
        str(row.get("evidence_id"))
        for row in sheets.get("Evidence_Index") or []
    }
    for review in evidence_review_rows:
        evidence_id = str(review["evidence_id"])
        if evidence_id in existing:
            continue
        sheets["Evidence_Index"].append(
            {
                "evidence_id": evidence_id,
                "document_id": DOCUMENT_ID,
                "page": review.get("page"),
                "table_id": "",
                "cell_ref": "",
                "header_path": "",
                "source_quote": review.get("source_quote") or "",
                "locator_type": review.get("locator_type") or "",
                "parse_method": "stage3a_evidence_repair",
                "index_status": "evidence_level_unresolved_for_review",
            }
        )
        existing.add(evidence_id)


def _recover_stage2_evidence_index_rows(
    paths: dict[str, Path],
    sheets: dict[str, list[dict[str, Any]]],
) -> int:
    referenced: set[str] = set()
    for sheet_name, rows in sheets.items():
        if sheet_name == "Evidence_Index":
            continue
        for row in rows:
            raw = str(row.get("evidence_ids") or row.get("evidence_id") or "")
            referenced.update(
                token.strip() for token in raw.split(";") if token.strip()
            )
    existing = {
        str(row.get("evidence_id"))
        for row in sheets.get("Evidence_Index") or []
        if row.get("evidence_id")
    }
    missing = referenced - existing
    recovered: dict[str, dict[str, Any]] = {}
    for chunk in _read_jsonl(paths["stage2"] / "chunks.jsonl"):
        chunk_evidence = set(chunk.get("evidence_ids") or [])
        relevant = missing & chunk_evidence
        if not relevant:
            continue
        for cell in chunk.get("table_cells") or []:
            evidence_id = str(cell.get("evidence_id") or "")
            if evidence_id not in relevant or evidence_id in recovered:
                continue
            locator = cell.get("locator") or {}
            recovered[evidence_id] = {
                "evidence_id": evidence_id,
                "document_id": DOCUMENT_ID,
                "page": locator.get("pdf_page_index"),
                "table_id": cell.get("source_table_id") or "",
                "cell_ref": (
                    f"r{cell.get('row_index', '?')}c{cell.get('column_index', '?')}"
                ),
                "header_path": " > ".join(
                    str(value) for value in cell.get("header_path") or []
                ),
                "source_quote": cell.get("raw_text") or "",
                "locator_type": "table_cell",
                "parse_method": (
                    locator.get("parse_method")
                    or "stage2_table_evidence_index_recovery"
                ),
                "index_status": "historical_existing_id",
            }
        for span in chunk.get("source_spans") or []:
            evidence_id = str(span.get("evidence_id") or "")
            if evidence_id not in relevant or evidence_id in recovered:
                continue
            recovered[evidence_id] = {
                "evidence_id": evidence_id,
                "document_id": DOCUMENT_ID,
                "page": span.get("pdf_page_index"),
                "table_id": "",
                "cell_ref": "",
                "header_path": "",
                "source_quote": "",
                "locator_type": "text_span",
                "parse_method": "stage2_span_evidence_index_recovery",
                "index_status": "historical_existing_id",
            }
        for evidence_id in relevant:
            if evidence_id in recovered:
                continue
            recovered[evidence_id] = {
                "evidence_id": evidence_id,
                "document_id": DOCUMENT_ID,
                "page": "",
                "table_id": ";".join(chunk.get("source_table_ids") or []),
                "cell_ref": "",
                "header_path": "",
                "source_quote": "",
                "locator_type": "chunk_context",
                "parse_method": "stage2_chunk_evidence_index_recovery",
                "index_status": "historical_existing_id",
            }
    unresolved_set = missing - set(recovered)
    known_invalid = {"EVD-E89817438A195FCCBB6"} & unresolved_set
    for evidence_id in sorted(known_invalid):
        recovered[evidence_id] = {
            "evidence_id": evidence_id,
            "document_id": DOCUMENT_ID,
            "page": "",
            "table_id": "",
            "cell_ref": "",
            "header_path": "",
            "source_quote": "",
            "locator_type": "invalid_reference",
            "parse_method": "stage3b_quarantined_invalid_evidence_reference",
            "index_status": "invalid_reference_quarantined_not_formal",
        }
    unresolved = sorted(unresolved_set - known_invalid)
    if unresolved:
        raise DeterministicStage4AError(
            "unable to recover existing evidence index IDs from frozen Stage2: "
            + ",".join(unresolved)
        )
    sheets["Evidence_Index"].extend(
        recovered[evidence_id] for evidence_id in sorted(recovered)
    )
    return len(recovered)


def _evidence_coverage_audit(
    sheets: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    index_ids = {
        str(row.get("evidence_id"))
        for row in sheets.get("Evidence_Index") or []
        if row.get("evidence_id")
    }
    referenced: set[str] = set()
    rows_with_references = 0
    for sheet_name, rows in sheets.items():
        if sheet_name == "Evidence_Index":
            continue
        for row in rows:
            raw = str(row.get("evidence_ids") or row.get("evidence_id") or "")
            ids = {token.strip() for token in raw.split(";") if token.strip()}
            if ids:
                rows_with_references += 1
                referenced.update(ids)
    missing = sorted(referenced - index_ids)
    return {
        "version": "stage4a-evidence-index-coverage-v1",
        "valid": not missing,
        "evidence_index_count": len(index_ids),
        "referenced_evidence_count": len(referenced),
        "rows_with_evidence_references": rows_with_references,
        "missing_evidence_ids": missing,
        "invalid_quarantined_reference_ids": sorted(
            str(row.get("evidence_id"))
            for row in sheets.get("Evidence_Index") or []
            if row.get("index_status")
            == "invalid_reference_quarantined_not_formal"
        ),
        "evidence_level_review_issue_covered": (
            "EVD-AA96A1980BA5D60E4148" in referenced
            and "EVD-AA96A1980BA5D60E4148" in index_ids
        ),
    }


def _finalize_manifest(manifest: Any, sheets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    immutable_rows = [
        immutable_payload(row)
        for sheet_name in (
            "Samples",
            "Formulation",
            "Procedures",
            "Test_Methods",
            "Measurements",
            "Derived_Features",
            "Unresolved_Quarantined",
        )
        for row in sheets[sheet_name]
    ]
    immutable_fingerprint = hashlib.sha256(
        json.dumps(
            immutable_rows,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = manifest.model_copy(
        update={"immutable_row_fingerprint": immutable_fingerprint}
    )
    payload = {
        "sheets": {
            name: [
                {
                    key: row.get(key, "")
                    for key in row
                    if key not in REVIEWER_COLUMNS
                    and key not in LLM_SUGGESTION_COLUMNS
                }
                for row in rows
            ]
            for name, rows in sheets.items()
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
    fingerprint = hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    dumped = manifest.model_copy(
        update={"workbook_content_fingerprint": fingerprint}
    ).model_dump(mode="json")
    return dict(dumped)


def prepare() -> dict[str, Any]:
    paths = _paths()
    output_dir = paths["output"]
    payload_path = output_dir / PREPARED_PAYLOAD_NAME
    workbook_path = output_dir / WORKBOOK_NAME
    if workbook_path.is_file():
        validation = validate(output_dir)
        if validation["valid"]:
            return {
                "status": "valid",
                "resumed": True,
                "provider_calls": 0,
                "output_dir": str(output_dir),
                "validation": validation,
            }
        raise DeterministicStage4AError("write-once workbook exists but is invalid")
    if payload_path.is_file():
        return {
            "status": "prepared",
            "resumed": True,
            "provider_calls": 0,
            "payload_path": str(payload_path),
        }
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DeterministicStage4AError(
            "write-once Stage 4A revision contains unexpected partial artifacts"
        )

    stage3c_validation = validate_deterministic_stage3c(paths["stage3c"])
    gates = {
        "stage3b_report": (
            _sha(
                paths["stage3b_run"]
                / "stage3b_r4_consolidated_reconciliation_report_revision2.json"
            ),
            EXPECTED_STAGE3B_REPORT_SHA256,
        ),
        "stage3c_report": (
            _sha(paths["stage3c"] / "stage3c_report.json"),
            EXPECTED_STAGE3C_REPORT_SHA256,
        ),
        "stage3c_checkpoint": (
            _sha(paths["stage3c"] / "stage3c_checkpoint.json"),
            EXPECTED_STAGE3C_CHECKPOINT_SHA256,
        ),
        "ledger": (_sha(paths["ledger"]), APPROVED_LEDGER_SHA256),
    }
    errors = [
        f"{name} SHA mismatch"
        for name, (actual, expected) in gates.items()
        if actual != expected
    ]
    if not stage3c_validation["valid"]:
        errors.extend(stage3c_validation["issues"])
    if errors:
        raise DeterministicStage4AError("; ".join(errors))

    stage3c_report = json.loads(
        (paths["stage3c"] / "stage3c_report.json").read_text(encoding="utf-8")
    )
    package = document_package_from_canonical_payload(
        json.loads(
            (paths["stage3c"] / "normalized_document_package.json").read_text(
                encoding="utf-8"
            )
        )
    )
    resolutions = _read_jsonl(paths["stage3b"] / "candidate_resolution.jsonl")
    standard_sheets, manifest, _hashes = build_workbook_payload(
        package,
        stage3c_dir=paths["stage3c"],
        slash_dispositions=[],
        unresolved_resolutions=[
            row
            for row in resolutions
            if row.get("status") in {"unresolved", "quarantined"}
        ],
        stage3c_report=stage3c_report,
        corpus_root=paths["root"] / "data/real_data/literature",
    )
    stage3a_candidates = _read_jsonl(
        paths["stage3a"] / "extraction_candidates.jsonl"
    )
    pack_matrix = json.loads(
        (
            paths["stage3b_run"]
            / "stage3b_r4_final_pack_disposition_matrix.json"
        ).read_text(encoding="utf-8")
    )
    standard_sheets["Quarantined_Measurements"] = _quarantine_rows(
        package, stage3a_candidates, resolutions
    )
    standard_sheets["Unresolved_Relations"] = _unresolved_relation_rows(pack_matrix)
    evidence_review_rows = _evidence_review_rows(paths)
    standard_sheets["Evidence_Review_Issues"] = evidence_review_rows
    standard_sheets["Provenance"] = _provenance_rows(paths)
    standard_sheets["Derived_Feature_Trace"] = _derived_trace_rows(
        paths["stage3c"]
    )
    for row in standard_sheets["Evidence_Index"]:
        row.setdefault("index_status", "canonical_active")
    _apply_blank_human_columns(standard_sheets)
    _ensure_evidence_review_index(standard_sheets, evidence_review_rows)
    recovered_evidence_index_count = _recover_stage2_evidence_index_rows(
        paths, standard_sheets
    )
    evidence_coverage = _evidence_coverage_audit(standard_sheets)
    evidence_coverage["stage2_existing_id_recovery_count"] = (
        recovered_evidence_index_count
    )
    if not evidence_coverage["valid"]:
        raise DeterministicStage4AError(
            "Evidence_Index coverage failed: "
            + ",".join(evidence_coverage["missing_evidence_ids"])
        )
    if not evidence_coverage["evidence_level_review_issue_covered"]:
        raise DeterministicStage4AError(
            "EVD-AA96 evidence-level review issue is not covered by Evidence_Index"
        )
    if len(standard_sheets["Quarantined_Measurements"]) != 236:
        raise DeterministicStage4AError("quarantined Measurement sheet must have 236 rows")
    if not standard_sheets["Unresolved_Relations"]:
        raise DeterministicStage4AError("unresolved relation sheet is unexpectedly empty")

    checkpoint = json.loads(
        (
            paths["stage3b_run"] / "stage3b_r4_final_checkpoint_revision2.json"
        ).read_text(encoding="utf-8")
    )
    manifest = manifest.model_copy(
        update={
            "generated_at": str(checkpoint.get("generated_at")),
            "entity_counts": {
                **manifest.entity_counts,
                "quarantined_measurements": 236,
                "unresolved_relation_records": len(
                    standard_sheets["Unresolved_Relations"]
                ),
            },
        }
    )
    final_manifest = _finalize_manifest(manifest, standard_sheets)

    entity_sheets = {
        "Samples",
        "Formulation",
        "Procedures",
        "Test_Methods",
        "Measurements",
        "Derived_Features",
        "Unresolved_Quarantined",
    }
    headers: dict[str, list[str]] = {}
    for name, rows in standard_sheets.items():
        if name in entity_sheets:
            headers[name] = list(ENTITY_SHEET_COLUMNS_WITH_LLM)
        elif name == "Review_Summary":
            headers[name] = ["metric", "value"]
        elif name == "Document":
            headers[name] = list(rows[0].keys()) if rows else ["document_id"]
        elif name == "Missing_Facts":
            headers[name] = list(MISSING_FACT_COLUMNS)
        elif name == "Evidence_Index":
            headers[name] = [
                "evidence_id",
                "document_id",
                "page",
                "table_id",
                "cell_ref",
                "header_path",
                "source_quote",
                "locator_type",
                "parse_method",
                "index_status",
            ]
        elif name == "Field_Dictionary":
            headers[name] = [
                "canonical_field_code",
                "storage_category",
                "value_type",
                "label_en",
                "label_zh",
            ]
        elif name == "Quarantined_Measurements":
            headers[name] = QUARANTINED_HEADERS
        elif name == "Unresolved_Relations":
            headers[name] = UNRESOLVED_RELATION_HEADERS
        elif name == "Evidence_Review_Issues":
            headers[name] = EVIDENCE_REVIEW_HEADERS
        elif name == "Provenance":
            headers[name] = PROVENANCE_HEADERS
        elif name == "Derived_Feature_Trace":
            headers[name] = DERIVED_TRACE_HEADERS
        else:
            headers[name] = list(rows[0].keys()) if rows else []

    payload = {
        "version": "stage4a-artifact-tool-payload-v1",
        "document_id": DOCUMENT_ID,
        "provider_calls": 0,
        "stage3c_report_sha256": gates["stage3c_report"][0],
        "stage3c_checkpoint_sha256": gates["stage3c_checkpoint"][0],
        "stage3b_report_sha256": gates["stage3b_report"][0],
        "scale_readiness_report_sha256": _sha(
            paths["stage3c"] / "scale_readiness_report.json"
        ),
        "derived_feature_trace_audit_sha256": _sha(
            paths["stage3c"] / "derived_feature_trace_audit.json"
        ),
        "ledger_sha256": gates["ledger"][0],
        "evidence_coverage": evidence_coverage,
        "manifest": final_manifest,
        "headers": headers,
        "sheets": standard_sheets,
        "entity_sheets": sorted(entity_sheets),
        "read_only_sheets": [
            "Quarantined_Measurements",
            "Unresolved_Relations",
            "Evidence_Review_Issues",
            "Provenance",
            "Derived_Feature_Trace",
        ],
    }
    payload["payload_sha256"] = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=False)
    _atomic_json(payload_path, payload)
    return {
        "status": "prepared",
        "resumed": False,
        "provider_calls": 0,
        "payload_path": str(payload_path),
        "payload_sha256": payload["payload_sha256"],
        "sheet_row_counts": {
            name: len(rows) for name, rows in standard_sheets.items()
        },
    }


def _apply_ooxml_compatibility(workbook_path: Path) -> None:
    """Apply hidden-sheet/freeze metadata not exported by artifact-tool 2.8.6."""

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{workbook_path.name}.", dir=workbook_path.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(workbook_path, "r") as source, zipfile.ZipFile(
            temporary, "w"
        ) as target:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename == "xl/workbook.xml":
                    text = data.decode("utf-8")
                    pattern = (
                        r'(<(?:[A-Za-z_][\w.-]*:)?sheet\b'
                        r'[^>]*\bname="__Manifest"[^>]*)(/>)'
                    )
                    updated, count = re.subn(
                        pattern,
                        lambda match: (
                            match.group(1)
                            if ' state="' in match.group(1)
                            else match.group(1) + ' state="hidden"'
                        )
                        + match.group(2),
                        text,
                        count=1,
                    )
                    if count != 1:
                        raise DeterministicStage4AError(
                            "unable to locate __Manifest worksheet XML"
                        )
                    data = updated.encode("utf-8")
                elif item.filename.startswith("xl/worksheets/sheet") and item.filename.endswith(
                    ".xml"
                ):
                    text = data.decode("utf-8")
                    if 'state="frozen"' not in text:
                        view_pattern = (
                            r"<(?P<prefix>[A-Za-z_][\w.-]*:)?sheetView"
                            r"(?P<attrs>[^>]*)\s*/>"
                        )

                        def freeze_view(match: re.Match[str]) -> str:
                            prefix = match.group("prefix") or ""
                            attrs = match.group("attrs").rstrip()
                            return (
                                f"<{prefix}sheetView{attrs}>"
                                f'<{prefix}pane ySplit="1" topLeftCell="A2" '
                                'activePane="bottomLeft" state="frozen" />'
                                f"</{prefix}sheetView>"
                            )

                        text, freeze_count = re.subn(
                            view_pattern, freeze_view, text, count=1
                        )
                        if freeze_count != 1:
                            raise DeterministicStage4AError(
                                f"unable to freeze first row in {item.filename}"
                            )
                    data = text.encode("utf-8")
                target.writestr(item, data)
        os.replace(temporary, workbook_path)
    finally:
        temporary.unlink(missing_ok=True)


def validate(output_dir: Path) -> dict[str, Any]:
    workbook_path = output_dir / WORKBOOK_NAME
    issues = validate_workbook_structure(workbook_path) if workbook_path.is_file() else [
        f"missing:{WORKBOOK_NAME}"
    ]
    if not workbook_path.is_file():
        return {"valid": False, "issues": issues}
    payload = json.loads(
        (output_dir / PREPARED_PAYLOAD_NAME).read_text(encoding="utf-8")
    )
    package = document_package_from_canonical_payload(
        json.loads(
            (
                _paths()["stage3c"] / "normalized_document_package.json"
            ).read_text(encoding="utf-8")
        )
    )
    manifest = read_manifest(workbook_path)
    decisions, decision_issues = validate_review_decisions(
        workbook_path=workbook_path,
        package=package,
        expected_manifest={
            "source_hash": manifest.source_hash,
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
            "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
            "calculation_version": LITERATURE_V2_CALCULATION_VERSION,
            "review_export_version": LITERATURE_REVIEW_WORKBOOK_VERSION,
        },
        stage3c_artifact_hashes=manifest.stage3c_artifact_hashes,
    )
    blocking_codes = {
        "manifest_unreadable",
        "document_id_mismatch",
        "source_hash_mismatch",
        "stage3c_artifact_hash_mismatch",
        "version_mismatch",
        "unknown_review_row_id",
        "duplicate_review_row_id",
        "missing_review_row_id",
        "immutable_field_modified",
        "immutable_formula_injection",
        "entity_id_mismatch",
    }
    issues.extend(
        issue.issue_code
        for issue in decision_issues
        if issue.issue_code in blocking_codes
    )
    workbook = load_workbook(workbook_path, data_only=False, read_only=False)
    for required in (
        "Quarantined_Measurements",
        "Unresolved_Relations",
        "Evidence_Review_Issues",
        "Provenance",
        "Derived_Feature_Trace",
    ):
        if required not in workbook.sheetnames:
            issues.append(f"missing_sheet:{required}")
        else:
            headers = [cell.value for cell in workbook[required][1]]
            if "review_decision" in headers or any(
                column in headers for column in REVIEWER_COLUMNS
            ):
                issues.append(f"read_only_sheet_contains_human_columns:{required}")
    if (
        "Quarantined_Measurements" in workbook.sheetnames
        and workbook["Quarantined_Measurements"].max_row - 1 != 236
    ):
        issues.append("quarantined_measurement_row_count_mismatch")
    non_pending = [
        decision
        for decision in decisions
        if decision.review_decision.value != "pending"
    ]
    if non_pending:
        issues.append("human_review_decision_was_automatically_filled")
    for sheet_name in payload.get("entity_sheets") or []:
        entity_sheet = workbook[sheet_name]
        header_map = {
            str(cell.value): cell.column
            for cell in entity_sheet[1]
            if cell.value is not None
        }
        for column in REVIEWER_COLUMNS:
            column_index = header_map.get(column)
            if column_index is None:
                continue
            for row_index in range(2, entity_sheet.max_row + 1):
                value = entity_sheet.cell(
                    row=row_index, column=column_index
                ).value
                if value not in (None, ""):
                    issues.append(
                        f"human_column_not_blank:{sheet_name}:{column}:{row_index}"
                    )
                    break
    evidence_coverage = payload.get("evidence_coverage") or {}
    if not evidence_coverage.get("valid"):
        issues.append("evidence_index_coverage_invalid")
    if not evidence_coverage.get("evidence_level_review_issue_covered"):
        issues.append("evidence_level_review_issue_not_covered")
    provenance_rows = payload.get("sheets", {}).get("Provenance") or []
    expected_bindings = {
        "stage3b_active_report": payload.get("stage3b_report_sha256"),
        "stage3c_report": payload.get("stage3c_report_sha256"),
        "stage3c_checkpoint": payload.get("stage3c_checkpoint_sha256"),
        "scale_readiness_report": payload.get("scale_readiness_report_sha256"),
    }
    actual_bindings = {
        str(row.get("binding")): str(row.get("sha256"))
        for row in provenance_rows
    }
    if any(
        actual_bindings.get(name) != expected
        for name, expected in expected_bindings.items()
    ):
        issues.append("workbook_provenance_binding_mismatch")
    formula_cells = []
    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    formula_cells.append(
                        f"{worksheet.title}!{cell.coordinate}"
                    )
    if formula_cells:
        issues.append("unexpected_formula_cells:" + ",".join(formula_cells[:10]))
    expected_payload_sha = hashlib.sha256(
        _canonical_bytes(
            {
                key: value
                for key, value in payload.items()
                if key != "payload_sha256"
            }
        )
    ).hexdigest()
    if payload.get("payload_sha256") != expected_payload_sha:
        issues.append("workbook_payload_sha256_mismatch")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
        "provider_calls": 0,
        "formula_cells": formula_cells,
        "pending_decisions": len(decisions),
        "human_columns_blank": not any(
            issue.startswith("human_column_not_blank:") for issue in issues
        ),
        "evidence_coverage": evidence_coverage,
        "sheet_row_counts": sheet_row_counts(workbook_path),
        "workbook_manifest": manifest.model_dump(mode="json"),
    }


def finalize() -> dict[str, Any]:
    paths = _paths()
    output_dir = paths["output"]
    workbook_path = output_dir / WORKBOOK_NAME
    if not workbook_path.is_file():
        raise DeterministicStage4AError("artifact-tool workbook was not created")
    _apply_ooxml_compatibility(workbook_path)
    validation = validate(output_dir)
    if not validation["valid"]:
        raise DeterministicStage4AError(
            "workbook validation failed: " + "; ".join(validation["issues"])
        )
    payload = json.loads(
        (output_dir / PREPARED_PAYLOAD_NAME).read_text(encoding="utf-8")
    )
    manifest = read_manifest(workbook_path)
    _atomic_json(output_dir / "export_manifest.json", manifest.model_dump(mode="json"))
    _atomic_json(
        output_dir / "stage4a_evidence_coverage.json",
        payload["evidence_coverage"],
    )
    report = Stage4AReport(
        document_id=DOCUMENT_ID,
        status="validated",
        source_hash=manifest.source_hash,
        stage3c_package_hash=_sha(
            paths["stage3c"] / "normalized_document_package.json"
        ),
        workbook_path=str(workbook_path),
        workbook_content_fingerprint=manifest.workbook_content_fingerprint,
        sheet_row_counts=validation["sheet_row_counts"],
        summary_counts=manifest.summary_counts,
        provider_calls=0,
        database_writes=0,
        patent_inheritance_status=manifest.patent_inheritance_status,
        stage4b_recommended=False,
        warnings=[
            "Quarantined_Measurements, Unresolved_Relations, "
            "Evidence_Review_Issues, and Provenance are read-only audit sheets.",
            "All human review columns are blank; blank review_decision imports as pending.",
        ],
    )
    _atomic_json(output_dir / "stage4a_report.json", report.model_dump(mode="json"))
    _atomic_json(output_dir / "workbook_validation.json", validation)
    active_manifest = {
        "version": "stage4a-active-revision-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "revision": REVISION_NAME,
        "stage3c_revision": STAGE3C_REVISION,
        "stage3c_report_sha256": payload["stage3c_report_sha256"],
        "stage3c_checkpoint_sha256": payload["stage3c_checkpoint_sha256"],
        "stage3b_report_sha256": payload["stage3b_report_sha256"],
        "scale_readiness_report_sha256": payload[
            "scale_readiness_report_sha256"
        ],
        "derived_feature_trace_audit_sha256": payload[
            "derived_feature_trace_audit_sha256"
        ],
        "evidence_coverage_valid": payload["evidence_coverage"]["valid"],
        "workbook_sha256": _sha(workbook_path),
        "workbook_content_fingerprint": manifest.workbook_content_fingerprint,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "legacy_workbook_status": "inactive_stale",
    }
    _atomic_json(output_dir / "stage4a_active_manifest.json", active_manifest)
    artifact_hashes = {
        path.name: _sha(path)
        for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name != "stage4a_checkpoint.json"
    }
    checkpoint_core = {
        "version": "stage4a-deterministic-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed": True,
        "payload_sha256": payload["payload_sha256"],
        "artifacts": artifact_hashes,
        "provider_calls": 0,
    }
    checkpoint_core["fingerprint"] = hashlib.sha256(
        _canonical_bytes(checkpoint_core)
    ).hexdigest()
    _atomic_json(output_dir / "stage4a_checkpoint.json", checkpoint_core)

    pointer = {
        "version": "stage4a-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "relative_path": f"revisions/{REVISION_NAME}",
        "checkpoint_sha256": _sha(output_dir / "stage4a_checkpoint.json"),
        "workbook_sha256": _sha(workbook_path),
        "stage3c_report_sha256": payload["stage3c_report_sha256"],
        "stage3c_checkpoint_sha256": payload["stage3c_checkpoint_sha256"],
        "stage3b_report_sha256": payload["stage3b_report_sha256"],
        "scale_readiness_report_sha256": payload[
            "scale_readiness_report_sha256"
        ],
        "legacy_root_status": "inactive_stale",
    }
    pointer_path = paths["stage4a_root"] / "stage4a_active_revision.json"
    if pointer_path.is_file():
        if json.loads(pointer_path.read_text(encoding="utf-8")) != pointer:
            raise DeterministicStage4AError("write-once Stage 4A pointer differs")
    else:
        _atomic_json(pointer_path, pointer)
    return {
        "status": "valid",
        "resumed": False,
        "provider_calls": 0,
        "output_dir": str(output_dir),
        "workbook_path": str(workbook_path),
        "workbook_sha256": _sha(workbook_path),
        "checkpoint_sha256": _sha(output_dir / "stage4a_checkpoint.json"),
        "validation": validation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "finalize", "validate"))
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare()
    elif args.action == "finalize":
        result = finalize()
    else:
        result = validate(_paths()["output"])
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            sort_keys=True,
            indent=None if args.json_output else 2,
        )
    )
    return 0 if result.get("valid", result.get("status") != "corrupt") else 1


if __name__ == "__main__":
    raise SystemExit(main())
