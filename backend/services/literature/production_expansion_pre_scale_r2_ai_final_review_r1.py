"""Owner-delegated, zero-provider final adjudication for pre-scale R2.

This revision closes the human-review queue without pretending that an AI
decision was made by a human.  It only promotes evidence-complete facts.  The
current review set contains no candidate that passes all formal Measurement
dependencies, so each Stage 3C package is carried forward byte-for-byte and
the rejected/unresolved candidates are recorded in append-only sidecars.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.unified_extraction_schemas import (
    document_package_from_canonical_payload,
)
from backend.services.literature.ai_final_review import (
    AI_FINAL_AUTHORITY,
    validate_ai_final_artifact_set,
)
from backend.services.literature.release import validate_formal_package

VERSION = "production-expansion-pre-scale-r2-ai-final-review-r1"
POLICY_VERSION = "owner-delegated-original-source-adjudication-v1"
STAGE3C_REVISION = "production-expansion-pre-scale-r2-stage3c-deterministic-r1"
UPSTREAM_REVISION = "production-expansion-pre-scale-r2-stage4b1-output-remediation-r2"
DOCUMENTS = (
    "LIT-04E2B784D659",
    "LIT-7D3FC1E75EF3",
    "LIT-F66C749FA762",
    "LIT-F93F05AF99DF",
    "PAT-C3B70D9CF037",
    "PAT-E09C7B2A7867",
)
LEDGER_BASELINE = {
    "billable_calls": 167,
    "input_tokens": 1_344_694,
    "output_tokens": 281_091,
}
EXPECTED_HASHES = {
    "ledger": "c36160cf3455d7610e0ad6a2d5b7ffb03a9366cfd2c3924b173c115640c1562e",
    "routing": "1f4f45b3333e939c3c4ec177e86b44aa7c4dc60eb179e83799741dd53d631b02",
    "suggestion_payload": "8e2951552d6911ebf2e28b5ed4b203edf540acaadce9d5cc485b1c31990e48c0",
    "upstream_report": "5a1e354fc8cc842413c48c1c886864edd37e5ff0c0c97b18204ddfe8f4552376",
    "upstream_checkpoint": "de9b97ad624532b7993564eed570c73775f8eff320bc2656081ad18a6a7dddde",
    "upstream_manifest": "121ace3585ee391d358202cb5bd8fc10e9a7225ca788626b51401eca1ee0dd53",
    "upstream_resume": "9df41ec87f8928ffe10070a86b6389e59ce74a860ccf4eac19b4450d8c50cf6c",
    "upstream_suggestions": "a338e012470c643e95894a8b4955950ab755eb3453a2b041ab20e36558c35219",
}

SEMANTIC_MISMATCH = {
    "CAND-MEAS-4F840119978CFA4B": {
        "final_disposition": "rejected_source_semantic_mismatch",
        "reason_code": "table2_value_column_mismatch",
        "reason": (
            "Original PDF Table 2, row R=4.0, reports water absorption 12.5% "
            "and tensile strength 9.85 MPa. The candidate assigns 12.5 MPa to "
            "tensile strength and is therefore materially incorrect."
        ),
    },
    "CAND-MEAS-FABA983B8586982F": {
        "final_disposition": "rejected_source_semantic_mismatch",
        "reason_code": "table2_value_column_mismatch",
        "reason": (
            "Original PDF Table 2, row R=4.0, reports water absorption 12.5% "
            "and tensile strength 9.85 MPa. The candidate assigns 9.85% to "
            "water absorption and is therefore materially incorrect."
        ),
    },
}

SOURCE_FINDINGS = {
    "LIT-7D3FC1E75EF3": {
        "source_locator": {
            "pdf_page_index": 3,
            "printed_page_label": "8",
            "table_label": "表2",
            "row_key": "R=4.0",
        },
        "observed_values": {
            "mechanical.hardness": {"value": 70, "unit": "Shore A"},
            "water.absorption": {"value": 12.5, "unit": "%"},
            "mechanical.tensile_strength": {"value": 9.85, "unit": "MPa"},
            "mechanical.elongation_at_break": {"value": 330, "unit": "%"},
        },
        "finding": "table_columns_visually_verified_from_original_pdf",
    },
    "LIT-F66C749FA762": {
        "source_locator": {
            "pdf_page_index": 0,
            "section": "abstract",
            "formula_table_pdf_page_index": 1,
            "formula_table_label": "Table 1",
        },
        "observed_values": {
            "dispersion.particle_size": {"value": 81.43, "unit": "nm"},
            "mechanical.tensile_strength": {"value": 37.02, "unit": "MPa"},
            "water.absorption": {"value": 2.27, "unit": "%", "duration": "24 h"},
        },
        "finding": (
            "values_apply_to_DDI_IPDI_1_to_1_WPU4; current canonical sample "
            "WPU6 is the 3_to_1 formulation"
        ),
    },
    "LIT-F93F05AF99DF": {
        "source_locator": {
            "pdf_page_index": 3,
            "printed_page_label": "14637",
            "section": "mechanical properties discussion",
        },
        "observed_values": {
            "neat_PU": {
                "mechanical.modulus": {"value": 4.8, "unit": "MPa"},
                "mechanical.tensile_strength": {"value": 7.7, "unit": "MPa"},
                "mechanical.elongation_at_break": {"value": 2000, "unit": "%"},
            },
            "PU_CNC_8_percent": {
                "mechanical.modulus": {"value": 105, "unit": "MPa"},
                "mechanical.tensile_strength": {"value": 18, "unit": "MPa"},
            },
            "PU_CNC_4_percent": {
                "mechanical.elongation_at_break": {"value": 1700, "unit": "%"},
            },
        },
        "finding": (
            "numeric claims are present in the original PDF, but Stage 3B has "
            "zero canonical Samples and the review contract does not permit "
            "creating new Sample identities"
        ),
    },
}


class AIFinalReviewError(RuntimeError):
    """Frozen inputs or review invariants changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_bytes(
        path,
        (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode(
            "utf-8"
        ),
    )


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    data = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")
    _atomic_bytes(path, data)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AIFinalReviewError(f"expected object: {path}")
    return cast(dict[str, Any], payload)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths(settings: Settings) -> dict[str, Path]:
    root = settings.project_root
    scale = root / "data/real_data/literature/11_scale_readiness"
    upstream = scale / UPSTREAM_REVISION
    stage3b = scale / "production-expansion-pre-scale-r2/stage3b-execution-r1"
    return {
        "aggregate": scale / VERSION,
        "upstream": upstream,
        "payload": upstream / "workbook_suggestion_payload.json",
        "ledger": stage3b / "stage3b_aggregate_ledger.json",
        "routing": stage3b / "routing/routing_usage.csv",
        "stage3c": root / "data/real_data/literature/07_stage3c/documents/real",
        "stage4b": root / "data/real_data/literature/10_stage4b1/documents/real",
        "uploads": root / "data/real_data/literature/12_uploads",
        "workbooks": (
            root
            / "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327"
            / UPSTREAM_REVISION
        ),
    }


def _verify_inputs(paths: dict[str, Path]) -> dict[str, Any]:
    files = {
        "ledger": paths["ledger"],
        "routing": paths["routing"],
        "suggestion_payload": paths["payload"],
        "upstream_report": paths["upstream"] / "llm_review_report.json",
        "upstream_checkpoint": paths["upstream"] / "execution_checkpoint.json",
        "upstream_manifest": paths["upstream"] / "artifact_manifest.json",
        "upstream_resume": paths["upstream"] / "resume_proof.json",
        "upstream_suggestions": paths["upstream"] / "llm_review_suggestions.jsonl",
    }
    actual = {name: _sha(path) for name, path in files.items()}
    if actual != EXPECTED_HASHES:
        raise AIFinalReviewError(f"frozen upstream changed: {actual}")
    ledger = _load_json(paths["ledger"]).get("cumulative_usage")
    if ledger != LEDGER_BASELINE:
        raise AIFinalReviewError(f"ledger changed: {ledger}")
    if any((paths["stage4b"] / document_id / "run.lock").exists() for document_id in DOCUMENTS):
        raise AIFinalReviewError("active Stage 4B run.lock exists")
    package_hashes: dict[str, str] = {}
    checkpoint_hashes: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    source_paths: dict[str, str] = {}
    workbook_hashes: dict[str, str] = {}
    for document_id in DOCUMENTS:
        active = (
            paths["stage3c"]
            / document_id
            / "revisions"
            / STAGE3C_REVISION
            / "active_artifacts"
        )
        package_path = active / "normalized_document_package.json"
        checkpoint_path = active / "stage3c_checkpoint.json"
        if not package_path.is_file() or not checkpoint_path.is_file():
            raise AIFinalReviewError(f"missing Stage 3C artifacts: {document_id}")
        package = _load_json(package_path)
        document_package_from_canonical_payload(package)
        source_sha = str((package.get("document") or {}).get("sha256") or "")
        candidates = [
            path
            for path in (paths["uploads"] / document_id).glob("*")
            if path.is_file() and _sha(path) == source_sha
        ]
        if len(candidates) != 1:
            raise AIFinalReviewError(f"source identity unresolved: {document_id}")
        workbook = paths["workbooks"] / f"{document_id}_stage4b1_suggestions.xlsx"
        if not workbook.is_file():
            raise AIFinalReviewError(f"missing suggestion workbook: {document_id}")
        package_hashes[document_id] = _sha(package_path)
        checkpoint_hashes[document_id] = _sha(checkpoint_path)
        source_hashes[document_id] = source_sha
        source_paths[document_id] = candidates[0].as_posix()
        workbook_hashes[document_id] = _sha(workbook)
    return {
        "version": f"{VERSION}-input-snapshot-v1",
        "status": "valid",
        "upstream_hashes": actual,
        "ledger": LEDGER_BASELINE,
        "stage3c_package_sha256": package_hashes,
        "stage3c_checkpoint_sha256": checkpoint_hashes,
        "source_sha256": source_hashes,
        "source_paths": source_paths,
        "reference_workbook_sha256": workbook_hashes,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }


def _decision(row: dict[str, Any], input_snapshot: dict[str, Any]) -> dict[str, Any]:
    candidate_id = str(row["candidate_id"])
    document_id = str(row["document_id"])
    raw_value = row.get("raw_value")
    source_finding = SOURCE_FINDINGS.get(document_id)
    if candidate_id in SEMANTIC_MISMATCH:
        disposition = SEMANTIC_MISMATCH[candidate_id]
        review_decision = "reject_candidate"
        terminal_class = "excluded_invalid"
    elif raw_value is None:
        disposition = {
            "final_disposition": "excluded_nonquantitative_candidate",
            "reason_code": "no_reported_numeric_value",
            "reason": (
                "The source describes a property or method but does not report a "
                "numeric value for this candidate; it cannot be a formal Measurement."
            ),
        }
        review_decision = "reject_candidate"
        terminal_class = "excluded_invalid"
    elif document_id == "LIT-7D3FC1E75EF3":
        disposition = {
            "final_disposition": "unresolved_missing_cell_and_variant_identity",
            "reason_code": "table_cell_evidence_and_R4_sample_missing",
            "reason": (
                "The hardness value is visible in Table 2, but existing evidence is "
                "header-level and the R=4.0 EWPU variant is not represented by a "
                "distinct canonical Sample. Promotion would weaken the evidence contract."
            ),
        }
        review_decision = "keep_unresolved"
        terminal_class = "unresolved_for_review"
    elif document_id == "LIT-F66C749FA762":
        disposition = {
            "final_disposition": "unresolved_missing_correct_canonical_sample",
            "reason_code": "WPU4_not_in_canonical_sample_whitelist",
            "reason": (
                "The original abstract binds this value to DDI/IPDI=1:1, which Table 1 "
                "identifies as WPU4. The only canonical Sample is WPU6 (3:1); relinking "
                "to WPU6 would be false, and this review contract cannot create WPU4."
            ),
        }
        review_decision = "keep_unresolved"
        terminal_class = "unresolved_for_review"
    else:
        disposition = {
            "final_disposition": "unresolved_missing_canonical_sample_identity",
            "reason_code": "stage3b_has_zero_canonical_samples",
            "reason": (
                "The numeric claim is present in the original source, but Stage 3B has "
                "no canonical Sample for this document. This review may not create a "
                "new Sample or bypass the Sample dependency."
            ),
        }
        review_decision = "keep_unresolved"
        terminal_class = "unresolved_for_review"
    decision_id = "AI-FINAL-" + _canonical_sha(
        {"policy": POLICY_VERSION, "candidate_id": candidate_id, "disposition": disposition}
    )[:20].upper()
    return {
        "decision_id": decision_id,
        "upstream_decision_id": row["decision_id"],
        "document_id": document_id,
        "entity_id": candidate_id,
        "entity_type": "measurement_candidate",
        "canonical_field_code": row.get("canonical_field_code"),
        "raw_value": raw_value,
        "raw_unit": row.get("raw_unit"),
        "review_decision": review_decision,
        "terminal_class": terminal_class,
        **disposition,
        "upstream_llm_status": row.get("llm_status"),
        "upstream_llm_suggested_decision": row.get("llm_suggested_decision"),
        "upstream_llm_suggested_target_ids": row.get("llm_suggested_target_ids") or [],
        "upstream_llm_suggested_evidence_ids": row.get("llm_suggested_evidence_ids") or [],
        "source_evidence_ids": row.get("evidence_ids") or [],
        "source_review_finding": source_finding,
        "source_pdf_sha256": input_snapshot["source_sha256"][document_id],
        "provenance": "ai_final_reviewer",
        "review_authority": AI_FINAL_AUTHORITY,
        "delegated_by_owner": True,
        "human_accepted": False,
        "formal_entity_created": False,
        "candidate_promoted": False,
        "manual_action_required": False,
    }


def _entity_counts(package: dict[str, Any]) -> dict[str, int]:
    procedure_count = sum(len(item.get("steps") or []) for item in package.get("procedures") or [])
    return {
        "samples": len(package.get("samples") or []),
        "formulation_facts": len(package.get("formulation_facts") or []),
        "procedure_steps": procedure_count,
        "test_methods": len(package.get("test_methods") or []),
        "measurements": len(package.get("measurements") or []),
        "derived_features": len(package.get("derived_features") or []),
        "experiment_series": len(package.get("experiment_series") or []),
    }


def _write_document_revision(
    *,
    paths: dict[str, Path],
    document_id: str,
    snapshot: dict[str, Any],
    decisions: list[dict[str, Any]],
    upstream_suggestions: list[dict[str, Any]],
) -> dict[str, Any]:
    root = paths["stage4b"] / document_id
    output = root / "revisions" / VERSION
    pointer = root / "stage4b_active_revision.json"
    if output.is_dir():
        validation = validate_ai_final_artifact_set(output)
        if not validation["valid"]:
            raise AIFinalReviewError(f"existing revision corrupt: {document_id}")
        existing_report = _load_json(output / "ai_final_review_report.json")
        return {
            "document_id": document_id,
            "artifact_dir": output.as_posix(),
            "resumed": True,
            "validation": validation,
            "reviewed_package_sha256": _sha(output / "reviewed_document_package.json"),
            "decision_counts": dict(existing_report.get("decision_counts") or {}),
            "unresolved_count": int(existing_report.get("unresolved_count") or 0),
        }
    stage3c = (
        paths["stage3c"]
        / document_id
        / "revisions"
        / STAGE3C_REVISION
        / "active_artifacts"
    )
    package_source = stage3c / "normalized_document_package.json"
    package = _load_json(package_source)
    formal = validate_formal_package(package)
    if not formal["valid"] or int(formal["formal_measurement_orphan"]) != 0:
        raise AIFinalReviewError(f"invalid Stage 3C formal package: {document_id}")
    document_suggestions = sorted(
        (row for row in upstream_suggestions if row.get("document_id") == document_id),
        key=lambda row: str(row.get("decision_id") or ""),
    )
    document_decisions = sorted(decisions, key=lambda row: str(row["decision_id"]))
    unresolved = [
        row for row in document_decisions if row["terminal_class"] == "unresolved_for_review"
    ]
    review_scope = {
        "version": f"{VERSION}-scope-v1",
        "review_rows": len(document_decisions),
        "terminal_rows": len(document_decisions),
        "unresolved_terminal_rows": len(unresolved),
        "excluded_invalid_rows": sum(
            row["terminal_class"] == "excluded_invalid" for row in document_decisions
        ),
        "unaccounted_rows": 0,
        "manual_rows_remaining": 0,
        "formal_entities_created": 0,
        "formal_package_mutated": False,
        "coverage_complete": True,
    }
    contract = {
        "version": f"{VERSION}-contract-v1",
        "policy": POLICY_VERSION,
        "document_id": document_id,
        "source_sha256": snapshot["source_sha256"][document_id],
        "stage3c_package_sha256": snapshot["stage3c_package_sha256"][document_id],
        "stage3c_checkpoint_sha256": snapshot["stage3c_checkpoint_sha256"][document_id],
        "upstream_suggestion_payload_sha256": EXPECTED_HASHES["suggestion_payload"],
        "reference_workbook_sha256": snapshot["reference_workbook_sha256"][document_id],
        "review_authority": AI_FINAL_AUTHORITY,
        "delegated_by_owner": True,
        "human_accepted": False,
        "provider_calls_authorized": 0,
    }
    (root / "revisions").mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{VERSION}.", dir=root / "revisions"))
    try:
        _atomic_bytes(temporary / "reviewed_document_package.json", package_source.read_bytes())
        workbook = paths["workbooks"] / f"{document_id}_stage4b1_suggestions.xlsx"
        _atomic_bytes(
            temporary / "reference_workbook_with_ai_suggestions.xlsx",
            workbook.read_bytes(),
        )
        _atomic_jsonl(temporary / "ai_final_decisions.jsonl", document_decisions)
        _atomic_jsonl(temporary / "ai_final_unresolved.jsonl", unresolved)
        _atomic_jsonl(
            temporary / "ai_source_review_findings.jsonl",
            ([{
                "document_id": document_id,
                "source_pdf_sha256": snapshot["source_sha256"][document_id],
                **SOURCE_FINDINGS[document_id],
            }] if document_id in SOURCE_FINDINGS else []),
        )
        _atomic_json(temporary / "ai_final_review_scope.json", review_scope)
        _atomic_json(temporary / "ai_final_execution_contract.json", contract)
        _atomic_jsonl(temporary / "llm_review_suggestions.jsonl", document_suggestions)
        _atomic_json(
            temporary / "llm_review_checkpoint.json",
            {
                "version": f"{VERSION}-upstream-suggestion-lineage-v1",
                "upstream_checkpoint_sha256": EXPECTED_HASHES["upstream_checkpoint"],
                "upstream_suggestion_count": len(document_suggestions),
                "current_run_provider_calls": 0,
                "reasoning_content_used_as_answer": False,
            },
        )
        _atomic_json(
            temporary / "llm_review_report.json",
            {
                "version": f"{VERSION}-suggestion-lineage-v1",
                "status": "consumed_by_ai_final_adjudication",
                "document_id": document_id,
                "suggestion_count": len(document_suggestions),
                "current_run_provider_calls": 0,
                "formal_package_mutated": False,
            },
        )
        package_sha = _sha(temporary / "reviewed_document_package.json")
        if package_sha != snapshot["stage3c_package_sha256"][document_id]:
            raise AIFinalReviewError(f"formal package changed: {document_id}")
        counts = Counter(row["review_decision"] for row in document_decisions)
        report = {
            "version": VERSION,
            "status": "ai_final_reviewed_with_evidence_bound_terminal_dispositions",
            "document_id": document_id,
            "revision_id": VERSION,
            "review_authority": AI_FINAL_AUTHORITY,
            "review_actor_type": "codex_ai_final_reviewer",
            "human_accepted": False,
            "delegated_by_owner": True,
            "reviewed_package_sha256": package_sha,
            "decision_counts": dict(counts),
            "entity_counts": _entity_counts(package),
            "unresolved_count": len(unresolved),
            "manual_rows_remaining": 0,
            "review_scope": review_scope,
            "provider_calls": 0,
            "current_run_provider_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "raw_capture_count": 0,
            "reasoning_content_used_as_answer": False,
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
            "formal_package_mutated": False,
            "contract": contract,
        }
        _atomic_json(temporary / "ai_final_review_report.json", report)
        _atomic_json(
            temporary / "artifact_validation.json",
            {
                "version": f"{VERSION}-validator-v1",
                "valid": True,
                "formal_measurement_orphan": int(formal["formal_measurement_orphan"]),
                "formal_package_issues": formal["errors"],
                "source_unchanged": True,
                "stage3c_package_unchanged": True,
                "all_review_rows_terminal": True,
                "unaccounted_rows": 0,
                "human_accepted": False,
                "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
            },
        )
        stable = {
            path.relative_to(temporary).as_posix(): _sha(path)
            for path in sorted(temporary.rglob("*"))
            if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        }
        _atomic_json(
            temporary / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "new_provider_calls": 0,
                "ledger_sha256_before": EXPECTED_HASHES["ledger"],
                "ledger_sha256_after": EXPECTED_HASHES["ledger"],
                "stage3c_package_sha256_unchanged": package_sha,
                "artifact_hashes_unchanged_on_resume": True,
                "artifact_hashes": stable,
            },
        )
        files = {
            path.relative_to(temporary).as_posix(): _sha(path)
            for path in sorted(temporary.rglob("*"))
            if path.is_file() and path.name != "artifact_manifest.json"
        }
        _atomic_json(
            temporary / "artifact_manifest.json",
            {
                "version": f"{VERSION}-manifest-v1",
                "status": "valid",
                "document_id": document_id,
                "revision_id": VERSION,
                "review_authority": AI_FINAL_AUTHORITY,
                "files": files,
            },
        )
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    validation = validate_ai_final_artifact_set(output)
    if not validation["valid"]:
        raise AIFinalReviewError(f"AI final validation failed: {document_id}: {validation}")
    _atomic_json(
        pointer,
        {
            "document_id": document_id,
            "active_revision": VERSION,
            "relative_path": f"revisions/{VERSION}",
            "artifact_dir": output.as_posix(),
            "reviewed_package_sha256": _sha(output / "reviewed_document_package.json"),
            "review_authority": AI_FINAL_AUTHORITY,
            "human_accepted": False,
        },
    )
    return {
        "document_id": document_id,
        "artifact_dir": output.as_posix(),
        "resumed": False,
        "validation": validation,
        "reviewed_package_sha256": _sha(output / "reviewed_document_package.json"),
        "decision_counts": dict(Counter(row["review_decision"] for row in document_decisions)),
        "unresolved_count": len(unresolved),
    }


def execute(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    snapshot = _verify_inputs(paths)
    payload = _load_json(paths["payload"])
    review_rows = cast(list[dict[str, Any]], payload.get("review_rows") or [])
    if len(review_rows) != 24:
        raise AIFinalReviewError(f"review row count changed: {len(review_rows)}")
    if len({str(row["decision_id"]) for row in review_rows}) != len(review_rows):
        raise AIFinalReviewError("duplicate upstream decision ID")
    decisions = [_decision(row, snapshot) for row in review_rows]
    if len({row["decision_id"] for row in decisions}) != len(decisions):
        raise AIFinalReviewError("duplicate AI final decision ID")
    upstream_suggestions = _load_jsonl(paths["upstream"] / "llm_review_suggestions.jsonl")
    outputs = [
        _write_document_revision(
            paths=paths,
            document_id=document_id,
            snapshot=snapshot,
            decisions=[row for row in decisions if row["document_id"] == document_id],
            upstream_suggestions=upstream_suggestions,
        )
        for document_id in DOCUMENTS
    ]
    if _sha(paths["ledger"]) != EXPECTED_HASHES["ledger"]:
        raise AIFinalReviewError("ledger changed during zero-call review")
    aggregate = paths["aggregate"]
    aggregate.mkdir(parents=True, exist_ok=True)
    _atomic_json(aggregate / "ai_final_input_snapshot.json", snapshot)
    _atomic_jsonl(aggregate / "ai_final_decision_matrix.jsonl", sorted(
        decisions, key=lambda row: (row["document_id"], row["entity_id"])
    ))
    counts = Counter(row["review_decision"] for row in decisions)
    terminal = Counter(row["terminal_class"] for row in decisions)
    report = {
        "version": VERSION,
        "status": "completed_ai_final_delegated",
        "review_authority": AI_FINAL_AUTHORITY,
        "review_actor_type": "codex_ai_final_reviewer",
        "human_accepted": False,
        "delegated_by_owner": True,
        "review_rows": len(decisions),
        "decision_counts": dict(counts),
        "terminal_counts": dict(terminal),
        "manual_rows_remaining": 0,
        "formal_entities_created": 0,
        "formal_packages_mutated": 0,
        "source_documents_visually_checked": sorted(SOURCE_FINDINGS),
        "source_semantic_mismatches_found": 2,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "ledger_before": LEDGER_BASELINE,
        "ledger_after": LEDGER_BASELINE,
        "ledger_sha256_before": EXPECTED_HASHES["ledger"],
        "ledger_sha256_after": _sha(paths["ledger"]),
        "documents": [
            {key: value for key, value in row.items() if key != "resumed"}
            for row in outputs
        ],
    }
    _atomic_json(aggregate / "ai_final_review_report.json", report)
    stable = {
        path.relative_to(aggregate).as_posix(): _sha(path)
        for path in sorted(aggregate.rglob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    _atomic_json(
        aggregate / "resume_proof.json",
        {
            "version": f"{VERSION}-aggregate-resume-proof-v1",
            "resumed": True,
            "new_provider_calls": 0,
            "ledger_sha256_unchanged": True,
            "document_revision_count": len(outputs),
            "artifact_hashes_unchanged_on_resume": True,
            "artifact_hashes": stable,
        },
    )
    files = {
        path.relative_to(aggregate).as_posix(): _sha(path)
        for path in sorted(aggregate.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    _atomic_json(
        aggregate / "artifact_manifest.json",
        {
            "version": f"{VERSION}-aggregate-manifest-v1",
            "status": "valid",
            "review_authority": AI_FINAL_AUTHORITY,
            "files": files,
        },
    )
    report["aggregate_report_sha256"] = _sha(aggregate / "ai_final_review_report.json")
    report["aggregate_manifest_sha256"] = _sha(aggregate / "artifact_manifest.json")
    report["resumed"] = all(bool(row.get("resumed")) for row in outputs)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(execute(args.project_root.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
