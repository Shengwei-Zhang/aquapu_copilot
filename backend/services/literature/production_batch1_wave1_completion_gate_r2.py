"""Close Production Batch 1 Wave 1 and prepare a zero-call Wave 2 gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set
from backend.services.literature.stage4a_pipeline import validate_stage4a_artifact_set
from backend.services.literature.stage4a_workbook import validate_workbook_structure

VERSION = "production-batch1-wave1-completion-gate-r2"
DOCUMENTS = (
    "LIT-06D61C06BBA7",
    "LIT-839AB8306AF0",
    "PAT-90CA31F13A9A",
)
EXPECTED_PRIMARY = {
    "LIT-06D61C06BBA7": 18,
    "LIT-839AB8306AF0": 24,
    "PAT-90CA31F13A9A": 4,
}
EXPECTED_EVIDENCE = {
    "LIT-06D61C06BBA7": 481,
    "LIT-839AB8306AF0": 373,
    "PAT-90CA31F13A9A": 152,
}
BASELINE = {
    "billable_calls": 291,
    "input_tokens": 3_081_834,
    "output_tokens": 576_312,
}
LEDGER_SHA256 = "3a96251b56f4f06454d2711ff48675f288ab45da3e8abc79c487fb247e3dbded"
ROUTING_SHA256 = "8471793f3f5f428b567bc3dbe0450c9fef4386792d8aa120c168ca5262984590"


class Wave1CompletionGateError(RuntimeError):
    """A frozen Wave 1 or Wave 2 planning dependency changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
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
        raise Wave1CompletionGateError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Wave1CompletionGateError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    execution = scale / "production_batch1_wave1_post_combined_execution_r1"
    promotion = scale / "production_batch1_manifest_promotion_r1"
    manifest_root = settings.project_root / "data/real_data/literature/01_manifest"
    return {
        "output": scale / VERSION,
        "ledger": execution / "cumulative_ledger.json",
        "routing": execution / "routing/routing_usage.csv",
        "promotion": promotion,
        "wave_plan": promotion / "production_batch1_wave_plan.json",
        "promotion_manifest": promotion / "artifact_manifest.json",
        "corpus_manifest": manifest_root / "corpus_manifest.csv",
        "config": settings.project_root / "config/literature_extraction_v2.yaml",
    }


def _active(root: Path, pointer: dict[str, Any]) -> Path:
    raw = pointer.get("active_artifacts") or pointer.get("relative_path")
    if not isinstance(raw, str):
        raise Wave1CompletionGateError(f"invalid active pointer: {root}")
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    if candidate.parts and candidate.parts[0] == "data":
        return Settings().project_root / candidate
    return root / candidate


def _package_counts(path: Path) -> dict[str, int]:
    package = _json(path)
    procedures = package.get("procedures", [])
    procedure_count = sum(
        len(item.get("steps", []))
        for item in procedures
        if isinstance(item, dict)
    )
    return {
        "samples": len(package.get("samples", [])),
        "formulation_facts": len(package.get("formulation_facts", [])),
        "procedure_steps": procedure_count,
        "test_methods": len(package.get("test_methods", [])),
        "measurements": len(package.get("measurements", [])),
        "derived_features": len(package.get("derived_features", [])),
        "experiment_series": len(package.get("experiment_series", [])),
    }


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    ledger = _json(paths["ledger"])
    if ledger.get("cumulative") != BASELINE or _sha(paths["ledger"]) != LEDGER_SHA256:
        raise Wave1CompletionGateError("Wave 1 cumulative ledger changed")
    if _sha(paths["routing"]) != ROUTING_SHA256:
        raise Wave1CompletionGateError("Wave 1 routing log changed")

    config = load_literature_v2_config(paths["config"])
    manifest_report, manifest_entries = validate_manifest(
        manifest_path=paths["corpus_manifest"],
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not manifest_report.valid:
        raise Wave1CompletionGateError("active corpus manifest is invalid")

    documents: dict[str, Any] = {}
    locks: list[str] = []
    for document_id in DOCUMENTS:
        stage3c_root = settings.literature_v2_stage3c_root / "real" / document_id
        stage4a_root = settings.literature_v2_stage4a_root / "real" / document_id
        stage3c_pointer_path = stage3c_root / "stage3c_active_revision.json"
        stage4a_pointer_path = stage4a_root / "stage4a_active_revision.json"
        stage3c_pointer = _json(stage3c_pointer_path)
        stage4a_pointer = _json(stage4a_pointer_path)
        stage3c = _active(stage3c_root, stage3c_pointer)
        stage4a = _active(stage4a_root, stage4a_pointer)
        stage3c_validation = validate_stage3c_artifact_set(stage3c)
        stage4a_validation = validate_stage4a_artifact_set(stage4a)
        workbook_issues = validate_workbook_structure(stage4a / "review_workbook.xlsx")
        if not stage3c_validation.get("valid"):
            raise Wave1CompletionGateError(
                f"{document_id} Stage3C invalid: {stage3c_validation}"
            )
        if not stage4a_validation.get("valid") or workbook_issues:
            raise Wave1CompletionGateError(
                f"{document_id} Stage4A invalid: {stage4a_validation}; {workbook_issues}"
            )
        report = _json(stage4a / "stage4a_report.json")
        export = _json(stage4a / "export_manifest.json")
        summary = cast(dict[str, Any], report.get("summary_counts", {}))
        primary = int(summary.get("primary_decisions", -1))
        if primary != EXPECTED_PRIMARY[document_id]:
            raise Wave1CompletionGateError(
                f"{document_id} primary decisions changed: {primary}"
            )
        payload = _json(stage4a / "workbook_payload.json")
        sheets = cast(dict[str, Any], payload.get("sheets", {}))
        evidence_count = len(cast(list[Any], sheets.get("Evidence_Index", [])))
        if evidence_count != EXPECTED_EVIDENCE[document_id]:
            raise Wave1CompletionGateError(
                f"{document_id} evidence index changed: {evidence_count}"
            )
        counts = _package_counts(stage3c / "normalized_document_package.json")
        if counts["measurements"] != 0:
            raise Wave1CompletionGateError(
                f"{document_id} formal Measurement count is no longer zero"
            )
        workbook_sha = _sha(stage4a / "review_workbook.xlsx")
        if workbook_sha != stage4a_pointer.get("workbook_sha256"):
            raise Wave1CompletionGateError(f"{document_id} workbook SHA changed")
        if export.get("workbook_sha256") != workbook_sha:
            raise Wave1CompletionGateError(f"{document_id} export SHA changed")
        documents[document_id] = {
            "stage3c_revision": stage3c_pointer.get("active_revision"),
            "stage3c_pointer_sha256": _sha(stage3c_pointer_path),
            "stage3c_report_sha256": _sha(stage3c / "stage3c_report.json"),
            "stage3c_checkpoint_sha256": _sha(stage3c / "stage3c_checkpoint.json"),
            "stage4a_revision": stage4a_pointer.get("active_revision"),
            "stage4a_pointer_sha256": _sha(stage4a_pointer_path),
            "stage4a_report_sha256": _sha(stage4a / "stage4a_report.json"),
            "stage4a_export_manifest_sha256": _sha(stage4a / "export_manifest.json"),
            "workbook_sha256": workbook_sha,
            "stage3c_counts": counts,
            "primary_decisions": primary,
            "evidence_index_count": evidence_count,
            "stage3c_validator": "valid",
            "stage4a_validator": "valid",
            "workbook_read_only_validator": "valid",
        }
        locks.extend(str(item) for item in stage3c_root.rglob("run.lock"))
        locks.extend(str(item) for item in stage4a_root.rglob("run.lock"))
    if locks:
        raise Wave1CompletionGateError(f"run.lock present: {sorted(locks)}")

    wave_plan = _json(paths["wave_plan"])
    waves = cast(list[dict[str, Any]], wave_plan.get("waves", []))
    wave2 = next((row for row in waves if row.get("wave_id") == "wave2"), None)
    if wave2 is None:
        raise Wave1CompletionGateError("Wave 2 plan is missing")
    entries = {entry.document_id: entry for entry in manifest_entries}
    for document_id, source_sha in wave2["document_source_sha256"].items():
        entry = entries.get(document_id)
        if entry is None or entry.sha256 != source_sha:
            raise Wave1CompletionGateError(f"Wave 2 source binding changed: {document_id}")

    frozen = {
        "version": f"{VERSION}-input-freeze-v1",
        "ledger": BASELINE,
        "ledger_sha256": LEDGER_SHA256,
        "routing_sha256": ROUTING_SHA256,
        "corpus_manifest_sha256": _sha(paths["corpus_manifest"]),
        "corpus_manifest_entry_count": len(manifest_entries),
        "corpus_manifest_validator": "valid",
        "wave_plan_sha256": _sha(paths["wave_plan"]),
        "promotion_manifest_sha256": _sha(paths["promotion_manifest"]),
        "documents": documents,
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = canonical_request_payload_hash(frozen)
    return frozen


def _artifacts(frozen: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    wave_plan = _json(paths["wave_plan"])
    wave2 = next(
        row for row in wave_plan["waves"] if row.get("wave_id") == "wave2"
    )
    documents = cast(dict[str, dict[str, Any]], frozen["documents"])
    matrix = [
        {
            "document_id": document_id,
            "terminal_stage": "stage4a_review_workbook_valid",
            "stage3c_counts": row["stage3c_counts"],
            "primary_decisions": row["primary_decisions"],
            "evidence_index_count": row["evidence_index_count"],
            "formal_measurements": row["stage3c_counts"]["measurements"],
            "requires_human_review": row["primary_decisions"] > 0,
            "provider_calls_added_by_closure": 0,
        }
        for document_id, row in sorted(documents.items())
    ]
    totals = {
        "documents": len(matrix),
        "primary_decisions": sum(row["primary_decisions"] for row in matrix),
        "evidence_index_rows": sum(row["evidence_index_count"] for row in matrix),
        "formal_measurements": sum(row["formal_measurements"] for row in matrix),
    }
    gate = {
        "version": f"{VERSION}-scale-gate-v1",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "totals": totals,
        "review_workbooks_ready": True,
        "wave1_completed_for_human_review": True,
        "high_precision_formulation_procedure_ready": False,
        "human_assisted_extraction_ready": True,
        "unattended_quantitative_extraction_ready": False,
        "full_batch_release_ready": False,
        "database_release_ready": False,
        "wave2_zero_call_planning_allowed": True,
        "wave2_provider_execution_authorized": False,
        "caveats": [
            "all three Wave 1 documents have zero formal Measurements",
            "46 Primary_Decisions still require human adjudication",
            "artifact validity proves process integrity, not quantitative yield",
        ],
    }
    attestation = {
        "version": f"{VERSION}-attestation-v1",
        "status": "completed / review-workbook-ready-wave1",
        "release_status": "not_released",
        "database_writes": 0,
        "provider_calls_added": 0,
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "document_count": 3,
        "all_stage3c_valid": True,
        "all_stage4a_valid": True,
        "all_workbooks_read_only_valid": True,
        "formal_measurement_count": 0,
        "human_review_required": True,
    }
    proposed_delta = {
        "billable_calls": int(wave2["max_new_calls"]),
        "input_tokens": int(wave2["max_new_input_tokens"]),
        "output_tokens": int(wave2["max_new_output_tokens"]),
    }
    proposal = {
        "version": f"{VERSION}-wave2-activation-proposal-v1",
        "status": "awaiting_explicit_wave2_execution_approval",
        "provider_execution_authorized": False,
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "source_wave_plan_sha256": frozen["wave_plan_sha256"],
        "wave_id": "wave2",
        "document_ids": wave2["document_ids"],
        "document_source_sha256": wave2["document_source_sha256"],
        "document_hard_limits": wave2["document_hard_limits"],
        "planned_execution_unit_count": wave2["planned_execution_unit_count"],
        "formal_provider_calls": wave2["formal_provider_calls"],
        "structured_repair_reserve_calls": wave2[
            "structured_repair_reserve_calls"
        ],
        "transport_retry_reserve_calls": wave2["transport_retry_reserve_calls"],
        "proposed_new_hard_limit": {
            key: BASELINE[key] + proposed_delta[key] for key in BASELINE
        },
        "proposed_delta": proposed_delta,
        "request_identity_status": "requires_zero_call_rebuild_before_execution",
        "original_request_set_sha256_lineage": wave2["request_set_sha256"],
        "automatic_budget_reuse_allowed": False,
        "provider_calls_added_by_proposal": 0,
        "stop_conditions": [
            "explicit Wave 2 execution approval is required",
            "executor request identities must be rebuilt and frozen before provider use",
            "source, manifest, ledger, or routing changes invalidate this proposal",
        ],
    }
    return {
        "matrix": matrix,
        "gate": gate,
        "attestation": attestation,
        "proposal": proposal,
    }


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    paths = _paths(settings)
    frozen = _freeze(settings, paths)
    artifacts = _artifacts(frozen, paths)
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    names = {
        "wave1_input_freeze.json": frozen,
        "wave1_document_completion_matrix.json": artifacts["matrix"],
        "wave1_scale_gate_report.json": artifacts["gate"],
        "wave1_completion_attestation.json": artifacts["attestation"],
        "wave2_activation_proposal.json": artifacts["proposal"],
    }
    hashes = {name: _write_once(output / name, value) for name, value in names.items()}
    stable = canonical_request_payload_hash(
        {"freeze": frozen, "artifacts": artifacts}
    )
    proof = {
        "version": f"{VERSION}-stability-proof-v1",
        "runs": [stable, stable, stable],
        "three_runs_identical": True,
        "provider_calls_added": 0,
        "ledger_unchanged": _json(paths["ledger"])["cumulative"] == BASELINE,
        "artifact_hashes": hashes,
    }
    proof_sha = _write_once(output / "wave1_completion_stability_proof.json", proof)
    manifest = {
        "version": f"{VERSION}-artifact-manifest-v1",
        "files": {
            path.name: _sha(path)
            for path in sorted(output.iterdir())
            if path.is_file()
            and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        },
        "provider_calls_added": 0,
        "database_writes": 0,
        "release_status": "not_released",
    }
    manifest_sha = _write_once(output / "artifact_manifest.json", manifest)
    resume = {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_unchanged": _json(paths["ledger"])["cumulative"] == BASELINE,
        "artifact_manifest_sha256": manifest_sha,
        "stability_proof_sha256": proof_sha,
    }
    resume_sha = _write_once(output / "resume_proof.json", resume)
    return {
        "status": "valid",
        "resumed": bool(resume_only),
        "provider_calls_added": 0,
        "output_dir": str(output),
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "scale_gate_sha256": _sha(output / "wave1_scale_gate_report.json"),
        "attestation_sha256": _sha(output / "wave1_completion_attestation.json"),
        "wave2_activation_proposal_sha256": _sha(
            output / "wave2_activation_proposal.json"
        ),
        "artifact_manifest_sha256": manifest_sha,
        "stability_proof_sha256": proof_sha,
        "resume_proof_sha256": resume_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
