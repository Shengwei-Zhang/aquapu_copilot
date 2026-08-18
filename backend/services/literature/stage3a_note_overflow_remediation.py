"""Zero-call E925 note-overflow salvage gate and repair proposal."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    V3ExecutionError,
    _ledger_usage,
    _read_json,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    DOCUMENT_ID,
    EXPECTED_HASHES,
    RESULTS_R2_FILENAME,
    _paths,
    _write_once,
)
from backend.services.literature.stage3a_execution_r2_transport_recovery import (
    CHECKPOINT_FILENAME as TRANSPORT_CHECKPOINT_FILENAME,
)
from backend.services.literature.stage3a_output_exhaustion_r2 import (
    PROPOSAL_R2_FILENAME,
)
from backend.services.literature.stage3a_pipeline import _atomic_write_json

POLICY_VERSION = "nonsemantic-note-overflow-policy-v1"
UNIT_ID = "AUDIT-GRANDCHILD-E925789F0B9B7B0A360F"
REQUEST_SHA = "87378a269c53975a75027e56e3d885d522220e204fafa2e8246aa8ca22298324"
CACHE_KEY = "7b197596d8ab3882b8c1f4a04066df8160171bff9524a0ca2ced1c2b2aba6f00"
BASELINE_USAGE = {
    "provider_calls": 417,
    "input_tokens": 6_420_959,
    "output_tokens": 1_759_012,
    "cache_hits": 170,
}
CAPS = {
    "provider_calls": 448,
    "input_tokens": 7_400_000,
    "output_tokens": 2_150_000,
}
DIAGNOSIS_FILENAME = (
    "stage3a_completeness_audit_v3_e925_note_overflow_diagnosis_revision1.json"
)
REPAIR_PROPOSAL_FILENAME = (
    "stage3a_completeness_audit_v3_e925_note_overflow_repair_proposal_revision1.json"
)
STABILITY_FILENAME = (
    "stage3a_completeness_audit_v3_e925_note_overflow_stability_proof_revision1.json"
)
REPORT_FILENAME = "stage3a_e925_note_overflow_remediation_report.json"


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()


def _evaluate(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = _paths(stage3a_dir, stage4_dir)
    for field, expected in EXPECTED_HASHES.items():
        if field in {
            "canonical_request_set_sha256",
            "execution_id_set_sha256",
            "ctx_7de_parent_response_sha256",
        }:
            continue
        if _sha256_file(paths[field]) != expected:
            raise V3ExecutionError(f"frozen R2 artifact changed: {field}")
    if _ledger_usage(paths["ledger"]) != BASELINE_USAGE:
        raise V3ExecutionError("note-overflow remediation ledger baseline changed")

    proposal = _read_json(stage3a_dir / PROPOSAL_R2_FILENAME)
    units = {
        str(row["audit_unit_id"]): row for row in proposal["execution_units"]
    }
    unit = units[UNIT_ID]
    contract = unit["request_contract"]
    if (
        contract["canonical_request_sha256"] != REQUEST_SHA
        or contract["cache_key"] != CACHE_KEY
        or contract["model_tier"] != "pro"
        or contract["thinking_mode"] != "disabled"
        or contract.get("reasoning_effort") is not None
    ):
        raise V3ExecutionError("E925 frozen request contract changed")

    checkpoint = _read_json(stage3a_dir / TRANSPORT_CHECKPOINT_FILENAME)
    attempt_rows = (checkpoint.get("attempt_history") or {}).get(UNIT_ID) or []
    if (
        checkpoint.get("completed_execution_units")
        or checkpoint.get("stopped_execution_unit") != UNIT_ID
        or checkpoint.get("stop_error_type") != "V3ExecutionError"
        or "note bound exceeded" not in str(checkpoint.get("stop_error") or "")
        or len(attempt_rows) != 1
        or int((checkpoint.get("transport_retry_pool") or {}).get("used") or 0)
        != 0
    ):
        raise V3ExecutionError("E925 note-overflow failure state changed")
    attempt = attempt_rows[0]
    if (
        attempt.get("canonical_request_sha256") != REQUEST_SHA
        or attempt.get("cache_key") != CACHE_KEY
        or attempt.get("status") != "failed"
    ):
        raise V3ExecutionError("E925 failed-attempt identity changed")

    cache_path = settings.deepseek_routing_cache_dir / f"{CACHE_KEY}.json"
    result_path = stage3a_dir / RESULTS_R2_FILENAME
    raw_sources = [
        {
            "source_type": "routing_cache",
            "path": cache_path.as_posix(),
            "exists": cache_path.is_file(),
        },
        {
            "source_type": "r2_execution_results",
            "path": result_path.as_posix(),
            "exists": result_path.is_file(),
        },
        {
            "source_type": "transport_checkpoint",
            "path": (stage3a_dir / TRANSPORT_CHECKPOINT_FILENAME).as_posix(),
            "exists": True,
            "contains_raw_content": False,
        },
    ]
    raw_content: str | None = None
    provider_provenance: list[dict[str, Any]] = []
    if cache_path.is_file():
        cache = _read_json(cache_path)
        candidate = cache.get("content")
        if isinstance(candidate, str) and candidate.strip():
            raw_content = candidate
            provider_provenance = list(cache.get("provider_provenance") or [])
    if raw_content is None and result_path.is_file():
        result = _read_json(result_path)
        saved = (result.get("audit_results") or {}).get(UNIT_ID) or {}
        candidate = saved.get("raw_provider_response")
        if isinstance(candidate, str) and candidate.strip():
            raw_content = candidate
            provider_provenance = list(saved.get("provider_provenance") or [])

    conditions = {
        "raw_complete_json_available": raw_content is not None,
        "reported_error_is_note_length": True,
        "sole_error_is_note_length": False,
        "sole_error_verification": "unverified_raw_response_unavailable",
        "required_structured_fields_validated": False,
        "unit_and_target_scope_validated": False,
        "reference_whitelists_validated": False,
        "enumerations_validated": False,
        "target_coverage_validated": False,
        "note_is_declared_nonsemantic": True,
        "no_other_validation_errors": False,
        "raw_response_sha_available": raw_content is not None,
        "provider_provenance_available": bool(provider_provenance),
    }
    eligible = all(conditions.values())
    diagnosis = {
        "version": "stage3a-e925-note-overflow-diagnosis-v1",
        "status": "eligible" if eligible else "raw_response_unavailable",
        "document_id": DOCUMENT_ID,
        "unit_id": UNIT_ID,
        "normalization_policy": POLICY_VERSION,
        "canonical_request_sha256": REQUEST_SHA,
        "cache_key": CACHE_KEY,
        "route": {
            "model_tier": "pro",
            "thinking_mode": "disabled",
            "reasoning_effort": None,
        },
        "ledger": BASELINE_USAGE,
        "caps": CAPS,
        "transport_retry_pool": {"used": 0, "limit": 3},
        "raw_sources": raw_sources,
        "salvage_conditions": conditions,
        "raw_response_available": raw_content is not None,
        "raw_response_sha256": (
            hashlib.sha256(raw_content.encode()).hexdigest()
            if raw_content is not None
            else None
        ),
        "raw_note_length": None,
        "schema_note_limit": 64,
        "provider_calls": 0,
    }
    proposal = {
        "version": "stage3a-e925-note-overflow-repair-proposal-revision1",
        "status": "awaiting_explicit_approval",
        "document_id": DOCUMENT_ID,
        "unit_id": UNIT_ID,
        "reason": "raw_provider_content_unavailable",
        "lineage": {
            "supersedes_diagnosis_sha256": (
                "5fa1c16fdc84f3fa5d3ce3a4ee480fa2d999cb1f0ef824c4714c546890f39857"
            ),
            "supersedes_repair_proposal_sha256": (
                "8f76792d6d992ed62ca355ee3b6034aa31f905da75e3f53e82e7391c56a58aca"
            ),
            "reason": "do not claim sole-error verification without raw content",
        },
        "normalization_policy": POLICY_VERSION,
        "frozen_request": {
            "canonical_request_sha256": REQUEST_SHA,
            "cache_key": CACHE_KEY,
            "route": "deepseek-pro/thinking-disabled",
        },
        "prohibited_actions": [
            "do_not_infer_or_reconstruct_raw_note",
            "do_not_salvage_from_error_text_or_token_counts",
            "do_not_call_remaining_28_units",
            "do_not_replay_E925_without_new_explicit_approval",
        ],
        "required_resolution": [
            "recover exact raw provider response from an authoritative provider log",
            "or approve one exact-request replay with raw-response capture",
        ],
        "provider_calls": 0,
        "ledger_unchanged": True,
    }
    return diagnosis, proposal


def run_remediation(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("note-overflow approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    runs = [
        _evaluate(settings=settings, stage3a_dir=stage3a_dir, stage4_dir=stage4_dir)
        for _ in range(3)
    ]
    diagnosis_bytes = [_canonical_bytes(run[0]) for run in runs]
    proposal_bytes = [_canonical_bytes(run[1]) for run in runs]
    stable = len(set(diagnosis_bytes)) == 1 and len(set(proposal_bytes)) == 1
    if not stable:
        raise V3ExecutionError("note-overflow zero-call gate is not stable")
    diagnosis, proposal = runs[0]
    diagnosis_path = stage3a_dir / DIAGNOSIS_FILENAME
    proposal_path = stage3a_dir / REPAIR_PROPOSAL_FILENAME
    _write_once(diagnosis_path, diagnosis)
    _write_once(proposal_path, proposal)
    stability = {
        "version": "stage3a-e925-note-overflow-stability-proof-revision1",
        "document_id": DOCUMENT_ID,
        "run_count": 3,
        "diagnosis_sha256_runs": [
            hashlib.sha256(value).hexdigest() for value in diagnosis_bytes
        ],
        "repair_proposal_sha256_runs": [
            hashlib.sha256(value).hexdigest() for value in proposal_bytes
        ],
        "diagnosis_stable": len(set(diagnosis_bytes)) == 1,
        "repair_proposal_stable": len(set(proposal_bytes)) == 1,
        "ledger": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / STABILITY_FILENAME, stability)
    report = {
        "status": "repair_proposal_required_raw_response_unavailable",
        "document_id": DOCUMENT_ID,
        "unit_id": UNIT_ID,
        "provider_calls": 0,
        "ledger": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
        "normalization_performed": False,
        "remaining_execution_units_started": False,
        "diagnosis_sha256": _sha256_file(diagnosis_path),
        "repair_proposal_sha256": _sha256_file(proposal_path),
        "stability_proof_sha256": _sha256_file(stage3a_dir / STABILITY_FILENAME),
        "raw_response_available": False,
        "raw_note_length": None,
        "canonical_response_sha256": None,
        "semantic_fields_changed": None,
        "transport_retry_pool": {"used": 0, "limit": 3},
        "downstream_started": False,
    }
    _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
    return report


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / args.document_id
    )
    lock_path = stage4_dir / "run.lock"
    try:
        with RunLock(lock_path, "stage3a-e925-note-overflow-remediation"):
            report = run_remediation(
                settings=settings,
                document_id=args.document_id,
            )
    except Exception as exc:
        report = {
            "status": "preflight_failed_closed",
            "document_id": args.document_id,
            "provider_calls": 0,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == (
        "repair_proposal_required_raw_response_unavailable"
    ) else 1


if __name__ == "__main__":
    raise SystemExit(_main())
