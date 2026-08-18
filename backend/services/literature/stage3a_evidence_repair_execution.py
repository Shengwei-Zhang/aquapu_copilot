"""Execute the approved THS Stage 3A nine-evidence repair wave.

This module is deliberately document- and proposal-bound.  It permits one
billable request, captures the raw final content before validation, and then
performs only deterministic Stage 3A reconciliation.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CandidateDisposition,
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
    IssueCode,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import NormalizationStatus
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _payload_hash,
    _with_response_schema,
    build_provider_request,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    _ledger_usage,
    _persist_cumulative_ledger,
    _sha256_file,
)
from backend.services.literature.stage3a_evidence_repair_planner import (
    DETERMINISTIC_FILENAME,
    DOCUMENT_ID,
    MATRIX_FILENAME,
    OUTPUT_FEASIBILITY_FILENAME,
    PROMPT_VERSION,
    PROPOSAL_FILENAME,
    REPAIR_PROPOSAL_SHA256,
    SCHEMA_VERSION,
    SOURCE_REPAIR_FILENAME,
    STABILITY_FILENAME,
    EvidenceRepairPlanningError,
    EvidenceRepairResponse,
    _read_json,
    _read_jsonl,
    _request_contract,
    build_repair_execution_inputs,
    validate_repair_response,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    _finalize_stage3a,
)
from backend.services.literature.stage3a_pipeline import (
    _canonical_json_hash,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3a_validation import (
    make_issue,
    stable_candidate_id,
)

APPROVED_HASHES = {
    "source_repair_proposal": ("8aadf095ebe64b3d17716a0dcc8ba7921dd6b2ad939464a1eff158e64633ba91"),
    "evidence_matrix": ("4fc2d33b457522663d2c7e38d2cff56763511e2799153f20390d9a8e30f4801a"),
    "deterministic_dispositions": (
        "939c84b28992b0f54f44600735f38d2df4561245ba1f01b78261d5d7baf77ada"
    ),
    "execution_proposal": ("b670a4628cee1c88b068a9e91fce775e6cee80167072631015e2005ac19e6515"),
    "output_feasibility": ("a6f1b8b6e6742c0ea97a6bd6ce0a25f8b9e500f025d8b637a65ed7a09765d977"),
    "stability_proof": ("22ede078a928f9bb4dc04c83eef3034f34476cc983033d598385d23871eec845"),
    "immutable_snapshot": ("c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"),
}
APPROVED_EVIDENCE_ID = "EVD-AA96A1980BA5D60E4148"
APPROVED_REQUEST_SHA256 = "212f656f4f531cf6172d8465a151d9f8a7909803f39b076c60960f25751bf85d"
APPROVED_CACHE_KEY = "a8e7b5dc9943987aedd686f6bfcccc352259644524ed54007a996706a1b40ba1"
BASELINE_USAGE = {
    "provider_calls": 446,
    "input_tokens": 7_160_905,
    "output_tokens": 1_805_520,
    "cache_hits": 170,
}
NARROW_CAPS = {
    "provider_calls": 447,
    "input_tokens": 7_165_000,
    "output_tokens": 1_817_808,
}
APPROVAL_FILENAME = "budget_approval_stage3a_evidence_repair_8aad.json"
RESULT_FILENAME = "stage3a_completeness_repair_wave_8aad_provider_result.json"
CHECKPOINT_FILENAME = "stage3a_completeness_repair_wave_8aad_execution_checkpoint.json"
FAILURE_FILENAME = "stage3a_completeness_repair_wave_8aad_execution_failure.json"
REPORT_FILENAME = "stage3a_completeness_repair_wave_8aad_final_report.json"
DISPOSITIONS_FILENAME = "stage3a_evidence_dispositions.jsonl"
REPAIR_CANDIDATES_FILENAME = "stage3a_evidence_repair_candidates.jsonl"
REPAIR_ISSUES_FILENAME = "stage3a_evidence_repair_issues.jsonl"
REPAIR_MANIFEST_FILENAME = "stage3a_evidence_repair_manifest.json"
EXECUTION_UNIT_ID = "AUDIT-EVIDENCE-REPAIR-EVD-AA96A1980BA5D60E4148"
POLICY_VERSION = "stage3a-evidence-repair-execution-v1"


class EvidenceRepairExecutionError(RuntimeError):
    """The approved repair execution failed closed."""


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            raise EvidenceRepairExecutionError(f"write-once artifact changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(_canonical_bytes(payload))
    temporary.replace(path)


def _artifact_paths(stage3a_dir: Path) -> dict[str, Path]:
    return {
        "source_repair_proposal": stage3a_dir / SOURCE_REPAIR_FILENAME,
        "evidence_matrix": stage3a_dir / MATRIX_FILENAME,
        "deterministic_dispositions": stage3a_dir / DETERMINISTIC_FILENAME,
        "execution_proposal": stage3a_dir / PROPOSAL_FILENAME,
        "output_feasibility": stage3a_dir / OUTPUT_FEASIBILITY_FILENAME,
        "stability_proof": stage3a_dir / STABILITY_FILENAME,
        "immutable_snapshot": stage3a_dir / "stage3a_audit_input_snapshot.jsonl",
    }


def _write_approval(stage4_dir: Path) -> Path:
    path = stage4_dir / APPROVAL_FILENAME
    payload = {
        "version": "stage3a-evidence-repair-budget-approval-v1",
        "document_id": DOCUMENT_ID,
        "approved_phase": "stage3a_9_evidence_repair_only",
        "approved_request_count": 1,
        "approved_evidence_id": APPROVED_EVIDENCE_ID,
        "request_sha256": APPROVED_REQUEST_SHA256,
        "cache_key": APPROVED_CACHE_KEY,
        "route": {"model_tier": "pro", "thinking_mode": "disabled"},
        "baseline_usage": BASELINE_USAGE,
        "cumulative_hard_limits": NARROW_CAPS,
        "transport_retry_authorized": False,
        "downstream_authorized": False,
        "approved_hashes": APPROVED_HASHES,
    }
    _write_once(path, _canonical_bytes(payload))
    return path


def _preflight(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if (stage3a_dir / "run.lock").exists() or (stage4_dir / "run.lock").exists():
        raise EvidenceRepairExecutionError("document run.lock already exists")
    paths = _artifact_paths(stage3a_dir)
    for key, expected in APPROVED_HASHES.items():
        path = paths[key]
        if not path.is_file() or _sha256_file(path) != expected:
            raise EvidenceRepairExecutionError(f"{key} SHA changed")
    if _ledger_usage(stage4_dir / "billable_budget_ledger.json") != BASELINE_USAGE:
        raise EvidenceRepairExecutionError("ledger baseline changed")
    proposal = _read_json(paths["execution_proposal"])
    if (
        proposal.get("document_id") != DOCUMENT_ID
        or proposal.get("provider_required_evidence_ids") != [APPROVED_EVIDENCE_ID]
        or int(proposal.get("request_count") or 0) != 1
        or int(proposal.get("pre_final_candidate_count") or 0) != 626
    ):
        raise EvidenceRepairExecutionError("repair execution scope changed")
    contract = cast(dict[str, Any], proposal["request_contracts"][0])
    payload = cast(dict[str, Any], proposal["request_payloads"][0])
    if (
        contract.get("canonical_request_sha256") != APPROVED_REQUEST_SHA256
        or contract.get("cache_key") != APPROVED_CACHE_KEY
        or contract.get("model_tier") != "pro"
        or contract.get("thinking_mode") != "disabled"
        or contract.get("reasoning_effort") is not None
        or int(contract.get("max_retries") or 0) != 0
        or int(contract.get("serialized_request_token_count") or 0) != 2468
        or int(contract.get("configured_max_output_tokens") or 0) != 8192
        or contract.get("transport_retry_included") is not False
    ):
        raise EvidenceRepairExecutionError("approved request contract changed")
    rebuilt, request = _request_contract(
        settings=settings,
        stage3a_dir=stage3a_dir,
        payload=payload,
    )
    if rebuilt != contract or _payload_hash(request) != APPROVED_REQUEST_SHA256:
        raise EvidenceRepairExecutionError("canonical request rebuild mismatch")
    routed = _execution_settings(settings, stage3a_dir)
    context, messages = build_repair_execution_inputs(
        settings=routed,
        payload=payload,
    )
    no_call_executor = create_routed_executor(
        routed,
        provider=cast(Any, _FailIfCalledProvider()),
    )
    decision = no_call_executor.router.route(context)
    actual_request = build_provider_request(
        decision,
        _with_response_schema(messages, EvidenceRepairResponse),
    )
    actual_cache_key = no_call_executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    if (
        _payload_hash(actual_request) != APPROVED_REQUEST_SHA256
        or actual_cache_key != APPROVED_CACHE_KEY
        or decision.model_tier.value != "pro"
        or decision.thinking_mode.value != "disabled"
        or decision.reasoning_effort is not None
        or decision.max_retries != 0
    ):
        raise EvidenceRepairExecutionError(
            "RoutedExecutor request does not match the frozen request"
        )
    candidates = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
    if len(candidates) != 626 or len({str(row["candidate_id"]) for row in candidates}) != 626:
        raise EvidenceRepairExecutionError("626-candidate baseline changed")
    progress = _read_json(stage3a_dir / "stage3a_completeness_audit_progress.json")
    if (
        int(progress.get("completed_unit_count") or 0) != 155
        or len(progress.get("completed_units") or {}) != 155
    ):
        raise EvidenceRepairExecutionError("155-unit audit baseline changed")
    r2_results = _read_json(stage3a_dir / "stage3a_completeness_audit_v3_execution_r2_results.json")
    if len(r2_results.get("audit_results") or {}) != 29:
        raise EvidenceRepairExecutionError("29-result R2 baseline changed")
    approval_path = _write_approval(stage4_dir)
    preflight = {
        "version": POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "status": "valid",
        "approved_hashes": {key: _sha256_file(path) for key, path in paths.items()},
        "ledger": BASELINE_USAGE,
        "candidate_count": 626,
        "semantic_audit_units": 155,
        "r2_result_count": 29,
        "request_sha256": APPROVED_REQUEST_SHA256,
        "cache_key": APPROVED_CACHE_KEY,
        "serialized_input_tokens": 2468,
        "configured_max_output_tokens": 8192,
        "route": {
            "provider": decision.provider,
            "model_name": decision.model_name,
            "model_tier": decision.model_tier.value,
            "thinking_mode": decision.thinking_mode.value,
            "reasoning_effort": decision.reasoning_effort,
            "max_retries": decision.max_retries,
        },
        "approval_sha256": _sha256_file(approval_path),
        "provider_calls": 0,
    }
    return proposal, payload, preflight


class _FailIfCalledProvider:
    last_call_metrics = None

    def generate_routed(self, *_: Any, **__: Any) -> str:
        raise AssertionError("provider called during zero-call preflight")


def _persist_provider_result(
    *,
    stage3a_dir: Path,
    response: EvidenceRepairResponse,
    raw_capture: dict[str, Any],
    result: Any,
    usage_delta: dict[str, int],
    cumulative_usage: dict[str, int],
) -> Path:
    response_payload = response.model_dump(mode="json")
    payload = {
        "version": "stage3a-evidence-repair-provider-result-v1",
        "document_id": DOCUMENT_ID,
        "execution_unit_id": EXECUTION_UNIT_ID,
        "evidence_id": APPROVED_EVIDENCE_ID,
        "status": "provider_completed",
        "canonical_request_sha256": APPROVED_REQUEST_SHA256,
        "cache_key": APPROVED_CACHE_KEY,
        "raw_capture": raw_capture,
        "response": response_payload,
        "response_sha256": _canonical_json_hash(response_payload),
        "route": {
            "model_name": result.model_name,
            "model_tier": result.route_decision.model_tier.value,
            "thinking_mode": result.thinking_mode.value,
            "reasoning_effort": result.reasoning_effort,
        },
        "cache_hit": result.cache_hit,
        "retry_count": result.retry_count,
        "fallback_used": result.fallback_used,
        "normalization_applied": False,
        "semantic_fields_changed": False,
        "usage_delta": usage_delta,
        "cumulative_usage": cumulative_usage,
    }
    path = stage3a_dir / RESULT_FILENAME
    _write_once(path, _canonical_bytes(payload))
    return path


def _execute_provider(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    routed = _execution_settings(settings, stage3a_dir)
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=NARROW_CAPS["input_tokens"] - BASELINE_USAGE["input_tokens"],
            max_output_tokens=NARROW_CAPS["output_tokens"] - BASELINE_USAGE["output_tokens"],
        ),
    )
    capturing = RawCapturingRoutedProvider(
        budgeted,
        capture_root=stage3a_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    executor = create_routed_executor(routed, provider=capturing)
    context, messages = build_repair_execution_inputs(
        settings=routed,
        payload=payload,
    )
    capturing.bind(
        RawCaptureContext(
            document_id=DOCUMENT_ID,
            execution_unit_id=EXECUTION_UNIT_ID,
            attempt_id=f"{EXECUTION_UNIT_ID}-attempt-1",
            canonical_request_sha256=APPROVED_REQUEST_SHA256,
            cache_key=APPROVED_CACHE_KEY,
            provider="deepseek",
            model="deepseek-v4-pro",
            route={"model_tier": "pro", "thinking_mode": "disabled"},
            thinking={
                "mode": "disabled",
                "reasoning_effort": None,
                "max_tokens": 8192,
            },
        )
    )
    caught: Exception | None = None
    result: Any = None
    try:
        result = executor.execute(
            context=context,
            messages=messages,
            response_model=EvidenceRepairResponse,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            allow_model_fallback=False,
            bypass_cache=True,
            write_cache=True,
            parsed_result_validator=lambda response: validate_repair_response(
                response,
                allowed_evidence_ids={APPROVED_EVIDENCE_ID},
                allowed_candidate_ids={"CAND-SAMP-C04B14E6646B63F6"},
            ),
        )
    except Exception as exc:  # noqa: BLE001 - persisted fail-closed evidence
        caught = exc
    usage_delta = budgeted.snapshot()
    cumulative = _persist_cumulative_ledger(
        path=stage4_dir / "billable_budget_ledger.json",
        baseline=BASELINE_USAGE,
        delta=usage_delta,
    )
    if (
        cumulative["provider_calls"] > NARROW_CAPS["provider_calls"]
        or cumulative["input_tokens"] > NARROW_CAPS["input_tokens"]
        or cumulative["output_tokens"] > NARROW_CAPS["output_tokens"]
    ):
        caught = caught or EvidenceRepairExecutionError("narrow cumulative budget exceeded")
    if caught is not None:
        failure = {
            "version": "stage3a-evidence-repair-execution-failure-v1",
            "document_id": DOCUMENT_ID,
            "execution_unit_id": EXECUTION_UNIT_ID,
            "status": "provider_failed",
            "error_type": type(caught).__name__,
            "error": str(caught),
            "raw_capture": capturing.last_capture,
            "usage_delta": usage_delta,
            "cumulative_usage": cumulative,
            "retry_authorized": False,
            "provider_calls_after_failure": 0,
        }
        _write_once(stage3a_dir / FAILURE_FILENAME, _canonical_bytes(failure))
        raise EvidenceRepairExecutionError(
            f"approved provider request failed: {type(caught).__name__}: {caught}"
        ) from caught
    if (
        result is None
        or result.parsed_result is None
        or capturing.last_capture is None
        or result.cache_hit
        or result.retry_count
        or result.fallback_used
        or usage_delta["billable_calls"] != 1
    ):
        raise EvidenceRepairExecutionError("provider success contract violated")
    result_path = _persist_provider_result(
        stage3a_dir=stage3a_dir,
        response=result.parsed_result,
        raw_capture=capturing.last_capture,
        result=result,
        usage_delta=usage_delta,
        cumulative_usage=cumulative,
    )
    checkpoint = {
        "version": POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "completed_execution_units": {
            EXECUTION_UNIT_ID: {
                "status": "provider_completed",
                "request_sha256": APPROVED_REQUEST_SHA256,
                "cache_key": APPROVED_CACHE_KEY,
                "result_sha256": _sha256_file(result_path),
                "raw_capture": capturing.last_capture,
            }
        },
        "usage_delta": usage_delta,
        "cumulative_usage": cumulative,
        "provider_calls": 1,
        "retries": 0,
    }
    _atomic_write_json(stage3a_dir / CHECKPOINT_FILENAME, checkpoint)
    return _read_json(result_path)


def _final_llm_disposition(result: dict[str, Any]) -> dict[str, Any]:
    response = EvidenceRepairResponse.model_validate(result["response"])
    decision = response.repairs[0]
    final_disposition = decision.disposition
    python_status = "validated"
    python_reason = "LLM disposition is non-creating and evidence-local."
    existing = list(decision.existing_candidate_ids)
    if decision.disposition in {
        "supports_existing_candidate",
        "duplicate_or_alias",
        "new_candidate_required",
    }:
        # The only apparent match lives at a different locator.  Text equality
        # alone is not sufficient to bind or create a sample fact.
        final_disposition = "unresolved_for_review"
        existing = []
        python_status = "deferred"
        python_reason = (
            "Distinct-locator 250 mL evidence has ambiguous sample identity; "
            "Python refused similarity-only binding or candidate creation."
        )
    return {
        "evidence_id": APPROVED_EVIDENCE_ID,
        "disposition": final_disposition,
        "suggested_disposition": decision.disposition,
        "existing_candidate_ids": existing,
        "candidate_type": None,
        "canonical_field_code": None,
        "sample_id": None,
        "test_method_id": None,
        "structured_payload": [],
        "reason": decision.reason,
        "confidence": decision.confidence,
        "source": "deepseek_evidence_repair",
        "request_sha256": APPROVED_REQUEST_SHA256,
        "response_sha256": result["response_sha256"],
        "python_validation_status": python_status,
        "python_validation_reason": python_reason,
        "candidate_creation_authorized": False,
    }


def _appearance_candidates(
    *,
    matrix: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
    specifications = {
        "EVD-8A218DA31F67F3AB5119": {
            "sample_id": "CAND-SAMP-0F717AB721300014",
            "sample_ref": "S1",
            "column_header": "EVD-9908465EFC590A90003A",
        },
        "EVD-658EB79946DFF400AF12": {
            "sample_id": "CAND-SAMP-F21FB29152A83317",
            "sample_ref": "S2",
            "column_header": "EVD-5F332A692FFF76D2B896",
        },
        "EVD-10A4E4FB698D95733E93": {
            "sample_id": "CAND-SAMP-0E9F0648A59A1B76",
            "sample_ref": "S3",
            "column_header": "EVD-EB8A167FF499CA4688AC",
        },
    }
    rows = {str(row["evidence_id"]): row for row in matrix["rows"]}
    candidates: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    by_evidence: dict[str, list[str]] = {}
    for evidence_id, spec in specifications.items():
        row = rows[evidence_id]
        table = row["table_provenance"]
        evidence_ids = [
            evidence_id,
            "EVD-94B3D0C4CD183E53C9B7",
            spec["column_header"],
        ]
        local_ref = f"REPAIR-{evidence_id}"
        batch_id = "BATCH-REPAIR-8AAD-APPEARANCE"
        candidate_id = stable_candidate_id(
            document_id=DOCUMENT_ID,
            candidate_type=CandidateType.MEASUREMENT,
            canonical_field=None,
            raw_occurrence=(f"{spec['sample_ref']}|{row['exact_source_quote']}||{local_ref}|外观"),
            evidence_ids=evidence_ids,
            context_identity=(f"CTX-3F816024922872882C4B|{batch_id}|{local_ref}"),
        )
        raw_payload = {
            "local_ref": local_ref,
            "local_sample_ref": spec["sample_ref"],
            "local_test_method_ref": "UNMAPPED-APPEARANCE-OBSERVATION",
            "property_name_raw": "外观",
            "canonical_property_code": None,
            "unmapped_concept": "appearance",
            "unmapped_reason": ("PU field dictionary has no canonical appearance property code."),
            "raw_value": row["exact_source_quote"],
            "raw_unit": None,
            "missing_reason": None,
            "evidence_ids": evidence_ids,
            "table_id": table["table_id"],
            "cell_evidence_ids": [evidence_id],
            "row_header_evidence_ids": ["EVD-94B3D0C4CD183E53C9B7"],
            "column_header_evidence_ids": [spec["column_header"]],
            "header_path": table["header_path"],
            "reason": (
                "Evidence-bound primary table appearance observation; retained "
                "as quarantined because field and method contracts are unresolved."
            ),
        }
        candidate = ExtractionCandidate(
            candidate_id=candidate_id,
            candidate_type=CandidateType.MEASUREMENT,
            document_id=DOCUMENT_ID,
            context_pack_id="CTX-3F816024922872882C4B",
            origin_context_pack_id="CTX-3F816024922872882C4B",
            supporting_context_pack_ids=[],
            extraction_batch_id=batch_id,
            raw_payload=raw_payload,
            evidence_ids=evidence_ids,
            source_scope=CandidateSourceScope.PRIMARY,
            validation_status=CandidateValidationStatus.QUARANTINED,
            issue_codes=[
                IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED,
                IssueCode.DEPENDENCY_METHOD_MISSING,
                IssueCode.ORPHAN_MEASUREMENT,
            ],
            disposition=CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED,
            provider_run_ids=[],
            prompt_version="stage3a-evidence-repair-deterministic-v1",
            routing_policy_version="ds-routing-v1.4",
            local_ref=local_ref,
            depends_on_candidate_ids=[spec["sample_id"]],
            canonical_field_code=None,
            unmapped_concept="appearance",
            unmapped_reason=("PU field dictionary has no canonical appearance property code."),
            model_field_code_raw="appearance",
            review_required=True,
            normalization_status=NormalizationStatus.PENDING,
            table_id=table["table_id"],
            cell_evidence_ids=[evidence_id],
            row_header_evidence_ids=["EVD-94B3D0C4CD183E53C9B7"],
            column_header_evidence_ids=[spec["column_header"]],
            header_path=table["header_path"],
        )
        candidates.append(candidate.model_dump(mode="json"))
        by_evidence[evidence_id] = [candidate_id]
        for code, message in (
            (
                IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED,
                "Appearance has no allowed canonical PU field code.",
            ),
            (
                IssueCode.DEPENDENCY_METHOD_MISSING,
                "Appearance observation has no canonical TestMethod.",
            ),
            (
                IssueCode.ORPHAN_MEASUREMENT,
                "Appearance candidate is not eligible as a formal Measurement.",
            ),
        ):
            issues.append(
                make_issue(
                    document_id=DOCUMENT_ID,
                    issue_code=code,
                    message=message,
                    candidate_id=candidate_id,
                    context_pack_id="CTX-3F816024922872882C4B",
                    evidence_ids=evidence_ids,
                    details={
                        "origin": "stage3a_evidence_repair",
                        "repair_proposal_sha256": REPAIR_PROPOSAL_SHA256,
                    },
                    severity="warning",
                ).model_dump(mode="json")
            )
    return candidates, issues, by_evidence


def _materialize_reconciliation(
    *,
    stage3a_dir: Path,
    result: dict[str, Any],
) -> dict[str, Any]:
    deterministic = _read_jsonl(stage3a_dir / DETERMINISTIC_FILENAME)
    matrix = _read_json(stage3a_dir / MATRIX_FILENAME)
    candidates, issues, candidate_ids = _appearance_candidates(matrix=matrix)
    dispositions: list[dict[str, Any]] = []
    for row in deterministic:
        disposition = {
            **row,
            "source": "python_deterministic",
            "python_validation_status": "validated",
            "candidate_ids": candidate_ids.get(str(row["evidence_id"]), []),
        }
        dispositions.append(disposition)
    dispositions.append(_final_llm_disposition(result))
    dispositions.sort(key=lambda row: str(row["evidence_id"]))
    if len(dispositions) != 9 or len({str(row["evidence_id"]) for row in dispositions}) != 9:
        raise EvidenceRepairExecutionError("9/9 evidence disposition closure failed")
    disposition_bytes = _canonical_jsonl(dispositions)
    candidate_bytes = _canonical_jsonl(candidates)
    issue_bytes = _canonical_jsonl(issues)
    disposition_path = stage3a_dir / DISPOSITIONS_FILENAME
    candidate_path = stage3a_dir / REPAIR_CANDIDATES_FILENAME
    issue_path = stage3a_dir / REPAIR_ISSUES_FILENAME
    _write_once(disposition_path, disposition_bytes)
    _write_once(candidate_path, candidate_bytes)
    _write_once(issue_path, issue_bytes)
    manifest = {
        "version": "stage3a-evidence-repair-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "validated",
        "source_repair_proposal_sha256": REPAIR_PROPOSAL_SHA256,
        "execution_proposal_sha256": APPROVED_HASHES["execution_proposal"],
        "provider_result_sha256": _sha256_file(stage3a_dir / RESULT_FILENAME),
        "evidence_disposition_count": 9,
        "repair_candidate_count": len(candidates),
        "repair_issue_count": len(issues),
        "new_candidate_evidence_ids": sorted(candidate_ids),
        "artifacts": {
            "dispositions": {
                "path": disposition_path.name,
                "sha256": _sha256_file(disposition_path),
            },
            "candidates": {
                "path": candidate_path.name,
                "sha256": _sha256_file(candidate_path),
            },
            "issues": {
                "path": issue_path.name,
                "sha256": _sha256_file(issue_path),
            },
        },
        "provider_calls": 0,
    }
    manifest_path = stage3a_dir / REPAIR_MANIFEST_FILENAME
    _write_once(manifest_path, _canonical_bytes(manifest))
    return {
        "dispositions": dispositions,
        "repair_candidates": candidates,
        "repair_issues": issues,
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": _sha256_file(manifest_path),
    }


def execute_approved_evidence_repair(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise EvidenceRepairExecutionError("approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root / "data/real_data/literature/10_stage4b1/documents/real" / document_id
    )
    proposal, payload, preflight = _preflight(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    _ = proposal
    if preflight_only:
        return {
            "status": "preflight_valid",
            "document_id": document_id,
            "provider_calls": 0,
            "preflight": preflight,
        }
    with RunLock(
        stage3a_dir / "run.lock",
        "stage3a-evidence-repair-8aad",
    ):
        result = _execute_provider(
            settings=settings,
            stage3a_dir=stage3a_dir,
            stage4_dir=stage4_dir,
            payload=payload,
        )
        reconciliation = _materialize_reconciliation(
            stage3a_dir=stage3a_dir,
            result=result,
        )
        finalization = _finalize_stage3a(
            settings=settings,
            stage3a_dir=stage3a_dir,
            stage4_dir=stage4_dir,
            approval_filename=APPROVAL_FILENAME,
        )
        validation = validate_stage3a_artifact_set(stage3a_dir)
        if not validation.get("valid"):
            raise EvidenceRepairExecutionError("Stage 3A artifact set remained invalid")
        final_candidates = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
        status_counts: dict[str, int] = {}
        type_counts: dict[str, int] = {}
        for candidate in final_candidates:
            status = str(candidate["validation_status"])
            candidate_type = str(candidate["candidate_type"])
            status_counts[status] = status_counts.get(status, 0) + 1
            type_counts[candidate_type] = type_counts.get(candidate_type, 0) + 1
        formal_orphans = [
            row["candidate_id"]
            for row in final_candidates
            if row["candidate_type"] == "measurement"
            and row["validation_status"] == "validated"
            and len(row.get("depends_on_candidate_ids") or []) < 2
        ]
        report = {
            "version": POLICY_VERSION,
            "document_id": document_id,
            "status": "stage3a_completed",
            "provider_result": result,
            "raw_response_sha256": ((result.get("raw_capture") or {}).get("raw_content_sha256")),
            "llm_disposition": result["response"]["repairs"][0],
            "evidence_dispositions": reconciliation["dispositions"],
            "repair_candidate_count": len(reconciliation["repair_candidates"]),
            "repair_candidate_status": "quarantined",
            "candidate_count": len(final_candidates),
            "candidate_status_counts": dict(sorted(status_counts.items())),
            "candidate_type_counts": dict(sorted(type_counts.items())),
            "formal_measurement_orphan_count": len(formal_orphans),
            "stage3a_artifact_validation": validation,
            "resume_proof": finalization["resume_proof"],
            "new_provider_repair_wave": False,
            "usage_delta": result["usage_delta"],
            "cumulative_usage": result["cumulative_usage"],
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
            "downstream_started": False,
            "completed_at": datetime.now(UTC).isoformat(),
        }
        _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
        return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    try:
        result = execute_approved_evidence_repair(
            settings=Settings(),
            document_id=args.document_id,
            preflight_only=args.preflight_only,
        )
    except (EvidenceRepairExecutionError, EvidenceRepairPlanningError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
