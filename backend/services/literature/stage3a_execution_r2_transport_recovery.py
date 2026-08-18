"""Resume the frozen Stage 3A R2 graph with bounded transport-only retries."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CompletenessAuditResponse,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3 import (
    PROPOSAL_FILENAME,
    RESULTS_FILENAME,
)
from backend.services.literature.stage3a_completeness_v3_execution import (
    EXECUTION_CHECKPOINT_FILENAME,
    V3ExecutionError,
    _ledger_usage,
    _NoCallProvider,
    _persist_cumulative_ledger,
    _read_json,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_feasibility import (
    PROPOSAL_R1_FILENAME,
)
from backend.services.literature.stage3a_execution_r1_recovery import (
    ADJUDICATION_FILENAME,
    _reconstruct_runtime_r1,
    _reduce_and_materialize_adjudicated,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    R1_RESULTS_FILENAME,
    _execution_settings,
    _validate_existing_27,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    APPROVAL_FILENAME as ORIGINAL_APPROVAL_FILENAME,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    CHECKPOINT_FILENAME as ORIGINAL_CHECKPOINT_FILENAME,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    DOCUMENT_ID,
    EXPECTED_HASHES,
    REPLACED_IDS,
    RESULTS_R2_FILENAME,
    _combined_checkpoint,
    _finalize_stage3a,
    _materialize_output_reducers,
    _paths,
    _r2_context,
    _r2_messages,
    _request_contract,
    _route_contract,
    _save_r2_result,
    _validate_output_response,
    _write_once,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    PREFLIGHT_FILENAME as ORIGINAL_PREFLIGHT_FILENAME,
)
from backend.services.literature.stage3a_output_exhaustion_r2 import (
    CANONICAL_PARENT_RESPONSE_SHA256,
    PROPOSAL_R2_FILENAME,
    RECOVERY_PROMPT_VERSION,
    _build_artifacts,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    _atomic_write_json,
    _canonical_json_hash,
    _validate_completeness_response_projection,
)
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportRetryPool,
    TransportRetryStopped,
    execute_with_transport_retry,
    network_transport_preflight,
)

APPROVAL_FILENAME = (
    "budget_approval_stage3a_execution_r2_transport_recovery_v1.json"
)
APPROVAL_VERSION = "stage3a-r2-transport-retry-policy-v1-approval-v1"
PREFLIGHT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_transport_recovery_preflight.json"
)
NETWORK_PREFLIGHT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_network_preflight.json"
)
CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_transport_recovery_checkpoint.json"
)
COMBINED_CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_transport_combined_checkpoint.json"
)
REPORT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_transport_recovery_report.json"
)

FAILED_EXECUTION_UNIT = "AUDIT-GRANDCHILD-E925789F0B9B7B0A360F"
BASELINE_USAGE = {
    "provider_calls": 416,
    "input_tokens": 6_382_917,
    "output_tokens": 1_758_976,
    "cache_hits": 170,
}
CAPS = {
    "provider_calls": 448,
    "input_tokens": 7_400_000,
    "output_tokens": 2_150_000,
}
GLOBAL_TRANSPORT_RETRY_LIMIT = 3
RETRYABLE_PRIOR_MARKERS = (
    "ConnectError",
    "nodename nor servname",
    "name resolution",
)


def _approval_payload(proposal: dict[str, Any]) -> dict[str, Any]:
    return {
        "approval_version": APPROVAL_VERSION,
        "approval_status": "approved",
        "document_id": DOCUMENT_ID,
        "approved_phase": "stage3a_completeness_v3_execution_r2_transport_recovery_only",
        **EXPECTED_HASHES,
        "current_spent_at_approval": BASELINE_USAGE,
        "approved_cumulative_cap": CAPS,
        "approved_execution_unit_ids": proposal["remaining_execution_unit_ids"],
        "transport_retry_policy": {
            "version": "transport-retry-policy-v1",
            "global_retry_limit": GLOBAL_TRANSPORT_RETRY_LIMIT,
            "per_unit_retry_limit": 1,
            "e925_new_attempt_limit": 2,
            "retry_wait_seconds": [3.0, 15.0],
            "retryable_http_status": [408, 429, 500, 502, 503, 504],
            "request_identity_must_match": True,
            "provider_internal_retries": 0,
        },
        "restrictions": {
            "dynamic_split": False,
            "route_change": False,
            "schema_repair": False,
            "provider_repair": False,
            "mock": False,
            "fallback": False,
            "ocr": False,
            "downstream": False,
        },
    }


def _identity(unit: dict[str, Any]) -> RequestIdentity:
    contract = unit["request_contract"]
    return RequestIdentity(
        canonical_request_sha256=str(contract["canonical_request_sha256"]),
        cache_key=str(contract["cache_key"]),
        dependency_hash=str(unit["dependency_hash"]),
        model_name=str(contract["model_name"]),
        model_tier=str(contract["model_tier"]),
        thinking_mode=str(contract["thinking_mode"]),
        reasoning_effort=contract.get("reasoning_effort"),
        configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
    )


def _validate_frozen_proposal(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    ledger_baseline: dict[str, int] = BASELINE_USAGE,
    allowed_r2_result_ids: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    paths = _paths(stage3a_dir, stage4_dir)
    for field, expected in EXPECTED_HASHES.items():
        if field in {
            "canonical_request_set_sha256",
            "execution_id_set_sha256",
            "ctx_7de_parent_response_sha256",
        }:
            continue
        if _sha256_file(paths[field]) != expected:
            raise V3ExecutionError(f"R2 frozen artifact changed: {field}")
    if _ledger_usage(paths["ledger"]) != ledger_baseline:
        raise V3ExecutionError("transport recovery ledger baseline changed")

    persisted = _read_json(paths["active_r2_proposal_sha256"])
    runtime = _build_artifacts(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        allowed_usage=ledger_baseline,
        allowed_changed_protected=frozenset({"ledger", "routing_log"}),
    )[PROPOSAL_R2_FILENAME]
    proposal = copy.deepcopy(runtime)
    runtime_r1 = _reconstruct_runtime_r1(settings=settings, stage3a_dir=stage3a_dir)
    for unit in proposal["execution_units"]:
        unit_id = str(unit["audit_unit_id"])
        if not unit.get("parent_execution_unit_id"):
            proposal["execution_payloads"][unit_id] = runtime_r1["execution_payloads"][
                unit_id
            ]

    ids = list(proposal["remaining_execution_unit_ids"])
    if persisted["remaining_execution_unit_ids"] != ids:
        raise V3ExecutionError("runtime R2 execution order differs from frozen proposal")
    if (
        len(ids) != 29
        or _canonical_json_hash(ids) != EXPECTED_HASHES["execution_id_set_sha256"]
        or ids[0] != FAILED_EXECUTION_UNIT
        or REPLACED_IDS & set(ids)
    ):
        raise V3ExecutionError("transport recovery execution ID set changed")
    units = {str(row["audit_unit_id"]): row for row in proposal["execution_units"]}
    payloads = proposal["execution_payloads"]
    if set(units) != set(ids) or set(payloads) != set(ids):
        raise V3ExecutionError("transport recovery unit membership changed")

    routed = _execution_settings(settings, stage3a_dir)
    executor = create_routed_executor(routed, provider=_NoCallProvider())
    request_rows: list[dict[str, Any]] = []
    routes: Counter[tuple[str, str, str]] = Counter()
    for unit_id in ids:
        unit = units[unit_id]
        contract = _request_contract(
            settings=routed,
            executor=executor,
            unit=unit,
            payload=payloads[unit_id],
        )
        if contract != unit["request_contract"]:
            raise V3ExecutionError(f"{unit_id}: frozen request changed")
        route = _route_contract(executor, unit)
        routes[
            (
                str(route["model_tier"]),
                str(route["thinking_mode"]),
                str(route["reasoning_effort"] or "none"),
            )
        ] += 1
        request_rows.append(
            {
                "execution_unit_id": unit_id,
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "serialized_request_token_count": contract[
                    "serialized_request_token_count"
                ],
                "worst_case_json_tokens": unit["output_feasibility"][
                    "worst_case_json_tokens"
                ],
            }
        )
    if _canonical_json_hash(request_rows) != EXPECTED_HASHES[
        "canonical_request_set_sha256"
    ]:
        raise V3ExecutionError("transport recovery request set changed")
    if routes != Counter(
        {
            ("flash", "disabled", "none"): 4,
            ("pro", "disabled", "none"): 6,
            ("pro", "enabled", "medium"): 19,
        }
    ):
        raise V3ExecutionError("transport recovery route distribution changed")

    original_checkpoint = _read_json(stage3a_dir / ORIGINAL_CHECKPOINT_FILENAME)
    completed = original_checkpoint.get("completed_execution_units") or {}
    failed = original_checkpoint.get("failed_execution_units") or {}
    failed_row = failed.get(FAILED_EXECUTION_UNIT)
    if completed or not isinstance(failed_row, dict):
        raise V3ExecutionError("E925 prior failure state changed")
    error_text = str(failed_row.get("error") or "")
    if (
        failed_row.get("status") != "provider_failed"
        or int(failed_row.get("provider_attempts") or 0) != 1
        or not all(marker in error_text for marker in RETRYABLE_PRIOR_MARKERS[:2])
    ):
        raise V3ExecutionError("E925 prior failure is not the approved DNS ConnectError")
    result_path = stage3a_dir / RESULTS_R2_FILENAME
    if result_path.exists():
        prior_results = _read_json(result_path).get("audit_results") or {}
        if set(prior_results) != set(allowed_r2_result_ids):
            raise V3ExecutionError("unexpected R2 recovery result membership")
        if FAILED_EXECUTION_UNIT in prior_results and not allowed_r2_result_ids:
            raise V3ExecutionError("E925 prior failure unexpectedly has success content")

    original = _read_json(stage3a_dir / PROPOSAL_FILENAME)
    existing = _validate_existing_27(stage3a_dir=stage3a_dir, original=original)
    r1_results = _read_json(stage3a_dir / R1_RESULTS_FILENAME).get("audit_results") or {}
    r1_proposal = _read_json(stage3a_dir / PROPOSAL_R1_FILENAME)
    r1_units = {
        str(row["audit_unit_id"]): row for row in r1_proposal["execution_units"]
    }
    for unit_id, saved in r1_results.items():
        response = CompletenessAuditResponse.model_validate(saved["response"])
        _validate_completeness_response_projection(
            response,
            payload=r1_proposal["execution_payloads"][unit_id],
        )
        if saved["dependency_hash"] != r1_units[unit_id]["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: existing result dependency changed")
    if len(r1_results) != 4:
        raise V3ExecutionError("expected four existing R1 execution results")
    adjudication = _read_json(stage3a_dir / ADJUDICATION_FILENAME)
    if (
        not adjudication.get("parent_completed")
        or adjudication.get("canonical_parent_response_sha256")
        != CANONICAL_PARENT_RESPONSE_SHA256
    ):
        raise V3ExecutionError("CTX-7DE adjudication changed")

    existing_hashes = {
        "semantic_results_sha256": _sha256_file(stage3a_dir / RESULTS_FILENAME),
        "semantic_checkpoint_sha256": _sha256_file(
            stage3a_dir / EXECUTION_CHECKPOINT_FILENAME
        ),
        "r1_results_sha256": _sha256_file(stage3a_dir / R1_RESULTS_FILENAME),
        "original_r2_checkpoint_sha256": _sha256_file(
            stage3a_dir / ORIGINAL_CHECKPOINT_FILENAME
        ),
        "original_r2_preflight_sha256": _sha256_file(
            stage3a_dir / ORIGINAL_PREFLIGHT_FILENAME
        ),
        "original_r2_approval_sha256": _sha256_file(
            stage4_dir / ORIGINAL_APPROVAL_FILENAME
        ),
    }
    return proposal, request_rows, {
        "existing_semantic_results": existing,
        "existing_r1_execution_result_count": len(r1_results),
        "existing_artifact_hashes": existing_hashes,
        "prior_e925_failure": failed_row,
    }


def _preflight(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    proposal, request_rows, existing = _validate_frozen_proposal(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    approval = _approval_payload(proposal)
    _write_once(stage4_dir / APPROVAL_FILENAME, approval)
    preflight = {
        "version": "stage3a-r2-transport-recovery-preflight-v1",
        "status": "valid",
        "document_id": DOCUMENT_ID,
        "approval_sha256": _sha256_file(stage4_dir / APPROVAL_FILENAME),
        "frozen_hashes": EXPECTED_HASHES,
        "baseline_usage": BASELINE_USAGE,
        "caps": CAPS,
        "execution_unit_count": 29,
        "execution_unit_ids": proposal["remaining_execution_unit_ids"],
        "transport_retry_pool_limit": GLOBAL_TRANSPORT_RETRY_LIMIT,
        "provider_internal_retries": 0,
        "request_identity_frozen": True,
        "provider_calls": 0,
        "requests": request_rows,
        **existing,
    }
    _write_once(stage3a_dir / PREFLIGHT_FILENAME, preflight)
    return proposal, preflight


def _initial_checkpoint(
    *,
    stage3a_dir: Path,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    original = _read_json(stage3a_dir / ORIGINAL_CHECKPOINT_FILENAME)
    return {
        "version": "stage3a-r2-transport-recovery-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "preflight_sha256": _sha256_file(stage3a_dir / PREFLIGHT_FILENAME),
        "prior_failed_execution_units": original["failed_execution_units"],
        "completed_execution_units": {},
        "attempt_history": {},
        "transport_retry_pool": {
            "limit": GLOBAL_TRANSPORT_RETRY_LIMIT,
            "used": 0,
            "remaining": GLOBAL_TRANSPORT_RETRY_LIMIT,
        },
        "successful_provider_calls": 0,
        "transport_attempts": 0,
        "usage_delta": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "cumulative_usage": BASELINE_USAGE,
        "network_preflight_sha256": None,
        "frozen_preflight": preflight["status"] == "valid",
    }


def _execute(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    proposal: dict[str, Any],
    preflight: dict[str, Any],
    network_preflight: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_path = stage3a_dir / CHECKPOINT_FILENAME
    if checkpoint_path.exists():
        raise V3ExecutionError("transport recovery checkpoint already exists")
    checkpoint = _initial_checkpoint(stage3a_dir=stage3a_dir, preflight=preflight)
    checkpoint["network_preflight_sha256"] = _sha256_file(
        stage3a_dir / NETWORK_PREFLIGHT_FILENAME
    )
    _atomic_write_json(checkpoint_path, checkpoint)

    routed = _execution_settings(settings, stage3a_dir)
    provider = BudgetedRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=CAPS["provider_calls"] - BASELINE_USAGE["provider_calls"],
            max_input_tokens=CAPS["input_tokens"] - BASELINE_USAGE["input_tokens"],
            max_output_tokens=CAPS["output_tokens"] - BASELINE_USAGE["output_tokens"],
        ),
    )
    executor = create_routed_executor(routed, provider=provider)
    pool = TransportRetryPool(limit=GLOBAL_TRANSPORT_RETRY_LIMIT)
    units = {str(row["audit_unit_id"]): row for row in proposal["execution_units"]}
    payloads = proposal["execution_payloads"]
    ids = list(proposal["remaining_execution_unit_ids"])

    def persist_attempt(unit_id: str, row: dict[str, Any]) -> None:
        checkpoint["attempt_history"].setdefault(unit_id, []).append(row)
        checkpoint["transport_attempts"] = provider.billable_calls
        checkpoint["transport_retry_pool"] = {
            "limit": pool.limit,
            "used": pool.used,
            "remaining": pool.remaining,
        }
        snapshot = provider.snapshot()
        checkpoint["usage_delta"] = snapshot
        checkpoint["cumulative_usage"] = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=BASELINE_USAGE,
            delta=snapshot,
        )
        _atomic_write_json(checkpoint_path, checkpoint)

    for index, unit_id in enumerate(ids, start=1):
        unit = units[unit_id]
        payload = payloads[unit_id]
        frozen_identity = _identity(unit)
        context = _r2_context(unit=unit)
        route = _route_contract(executor, unit)
        messages = _r2_messages(settings=routed, unit=unit, payload=payload)

        def current_identity(
            frozen_unit: dict[str, Any] = unit,
            frozen_payload: dict[str, Any] = payload,
            frozen_unit_id: str = unit_id,
        ) -> RequestIdentity:
            contract = _request_contract(
                settings=routed,
                executor=executor,
                unit=frozen_unit,
                payload=frozen_payload,
            )
            if contract != frozen_unit["request_contract"]:
                raise V3ExecutionError(
                    f"{frozen_unit_id}: request changed before attempt"
                )
            _route_contract(executor, frozen_unit)
            return _identity(frozen_unit)

        def validate_response(
            response: CompletenessAuditResponse,
            frozen_unit: dict[str, Any] = unit,
            frozen_payload: dict[str, Any] = payload,
        ) -> None:
            _validate_output_response(
                response=response,
                unit=frozen_unit,
                payload=frozen_payload,
            )

        def call_provider(
            frozen_context: Any = context,
            frozen_messages: list[dict[str, str]] = messages,
            frozen_unit: dict[str, Any] = unit,
            frozen_unit_id: str = unit_id,
        ) -> Any:
            result = executor.execute(
                context=frozen_context,
                messages=frozen_messages,
                response_model=CompletenessAuditResponse,
                prompt_version=(
                    RECOVERY_PROMPT_VERSION
                    if frozen_unit.get("parent_execution_unit_id")
                    else COMPLETENESS_PROMPT_VERSION
                ),
                schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                allow_model_fallback=False,
                bypass_cache=True,
                parsed_result_validator=validate_response,
            )
            if result.cache_hit or result.retry_count or result.fallback_used:
                raise V3ExecutionError(
                    f"{frozen_unit_id}: internal retry/cache/fallback prohibited"
                )
            if result.parsed_result is None:
                raise V3ExecutionError(f"{frozen_unit_id}: parsed response missing")
            return result

        def record_attempt(
            row: dict[str, Any],
            frozen_unit_id: str = unit_id,
        ) -> None:
            persist_attempt(frozen_unit_id, row)

        try:
            recovered = execute_with_transport_retry(
                call=call_provider,
                identity=frozen_identity,
                current_identity=current_identity,
                retry_pool=pool,
                max_transport_retries=1,
                usage_snapshot=provider.snapshot,
                on_attempt=record_attempt,
            )
        except TransportRetryStopped as exc:
            snapshot = provider.snapshot()
            cumulative = _persist_cumulative_ledger(
                path=stage4_dir / "billable_budget_ledger.json",
                baseline=BASELINE_USAGE,
                delta=snapshot,
            )
            checkpoint["usage_delta"] = snapshot
            checkpoint["cumulative_usage"] = cumulative
            checkpoint["stopped_execution_unit"] = unit_id
            checkpoint["stop_error_type"] = type(exc.cause).__name__
            checkpoint["stop_error"] = str(exc.cause)
            _atomic_write_json(checkpoint_path, checkpoint)
            report = {
                "status": "provider_failed_closed",
                "document_id": DOCUMENT_ID,
                "failed_execution_unit": unit_id,
                "completed_execution_units": len(
                    checkpoint["completed_execution_units"]
                ),
                "transport_attempts": snapshot["billable_calls"],
                "successful_provider_calls": checkpoint[
                    "successful_provider_calls"
                ],
                "transport_retry_pool": checkpoint["transport_retry_pool"],
                "attempts": exc.attempts,
                "usage_delta": snapshot,
                "cumulative_usage": cumulative,
                "network_preflight": network_preflight,
                "error_type": type(exc.cause).__name__,
                "error": str(exc.cause),
                "duplicate_billing_risk": False,
                "downstream_started": False,
            }
            _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
            return report

        result = recovered.value
        response = result.parsed_result
        _save_r2_result(
            path=stage3a_dir / RESULTS_R2_FILENAME,
            unit=unit,
            response=response,
        )
        serialized = int(unit["request_contract"]["serialized_request_token_count"])
        attempts = recovered.attempts
        input_tokens = sum(
            int(row["usage_delta"]["input_tokens"]) for row in attempts
        )
        output_tokens = sum(
            int(row["usage_delta"]["output_tokens"]) for row in attempts
        )
        checkpoint["completed_execution_units"][unit_id] = {
            "status": "provider_completed",
            "dependency_hash": unit["dependency_hash"],
            "canonical_request_sha256": frozen_identity.canonical_request_sha256,
            "cache_key": frozen_identity.cache_key,
            "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
            "provider_attempts": len(attempts),
            "transport_retries": len(attempts) - 1,
            "route_contract": route,
            "serialized_request_tokens": serialized,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "input_inflation_ratio": (
                input_tokens / (serialized * len(attempts)) if serialized else None
            ),
            "cache_hit": False,
            "split_count": 0,
        }
        checkpoint["successful_provider_calls"] = len(
            checkpoint["completed_execution_units"]
        )
        checkpoint["routing_log_sha256"] = _sha256_file(
            stage3a_dir.parent / "routing_usage.csv"
        )
        checkpoint["usage_delta"] = provider.snapshot()
        checkpoint["cumulative_usage"] = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=BASELINE_USAGE,
            delta=provider.snapshot(),
        )
        _atomic_write_json(checkpoint_path, checkpoint)
        print(
            json.dumps(
                {
                    "execution_unit": unit_id,
                    "index": index,
                    "total": len(ids),
                    "status": "provider_completed",
                    "attempts": len(attempts),
                    "transport_retries": len(attempts) - 1,
                    "route": {
                        "model_tier": route["model_tier"],
                        "thinking_mode": route["thinking_mode"],
                        "reasoning_effort": route["reasoning_effort"],
                    },
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cumulative_usage": checkpoint["cumulative_usage"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if len(checkpoint["completed_execution_units"]) != len(ids):
        raise V3ExecutionError("transport recovery did not complete all frozen units")
    return {
        "status": "all_r2_execution_units_completed",
        "checkpoint": checkpoint,
        "cumulative_usage": checkpoint["cumulative_usage"],
    }


def _effective_checkpoint(
    *,
    stage3a_dir: Path,
    recovery_checkpoint: dict[str, Any],
) -> Path:
    payload = {
        "version": "stage3a-r2-effective-execution-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed_execution_units": recovery_checkpoint[
            "completed_execution_units"
        ],
        "failed_execution_units": {},
        "original_failure_checkpoint_sha256": _sha256_file(
            stage3a_dir / ORIGINAL_CHECKPOINT_FILENAME
        ),
        "transport_recovery_checkpoint_sha256": _sha256_file(
            stage3a_dir / CHECKPOINT_FILENAME
        ),
        "usage_delta": recovery_checkpoint["usage_delta"],
        "cumulative_usage": recovery_checkpoint["cumulative_usage"],
    }
    path = stage3a_dir / COMBINED_CHECKPOINT_FILENAME
    _atomic_write_json(path, payload)
    return path


def execute_recovery(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("transport recovery approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    proposal, preflight = _preflight(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    if preflight_only:
        return {
            "status": "preflight_valid",
            "document_id": document_id,
            "provider_calls": 0,
            "preflight": preflight,
        }
    network = network_transport_preflight(
        base_url=settings.deepseek_base_url,
        attempts=3,
        timeout_seconds=min(5.0, settings.deepseek_connect_timeout_seconds),
    )
    _atomic_write_json(stage3a_dir / NETWORK_PREFLIGHT_FILENAME, network)
    if network["status"] != "valid":
        report = {
            "status": "network_preflight_failed",
            "document_id": document_id,
            "network_preflight": network,
            "provider_calls": 0,
            "usage_delta": {
                "billable_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
            "cumulative_usage": _ledger_usage(
                stage4_dir / "billable_budget_ledger.json"
            ),
            "downstream_started": False,
        }
        _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
        return report
    execution = _execute(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        proposal=proposal,
        preflight=preflight,
        network_preflight=network,
    )
    if execution["status"] != "all_r2_execution_units_completed":
        return execution

    reducer, _ = _materialize_output_reducers(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
    )
    effective = _effective_checkpoint(
        stage3a_dir=stage3a_dir,
        recovery_checkpoint=execution["checkpoint"],
    )
    combined = _combined_checkpoint(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
        r2_checkpoint_path=effective,
    )
    adjudication = _read_json(stage3a_dir / ADJUDICATION_FILENAME)
    final_reducer, merge_proposal = _reduce_and_materialize_adjudicated(
        stage3a_dir=stage3a_dir,
        runtime_r1=_read_json(stage3a_dir / PROPOSAL_R1_FILENAME),
        adjudication=adjudication,
    )
    if merge_proposal is not None:
        report = {
            "status": "merge_repair_wave_requires_approval",
            "document_id": document_id,
            "transport_attempts": execution["checkpoint"]["usage_delta"][
                "billable_calls"
            ],
            "successful_provider_calls": 29,
            "usage_delta": execution["checkpoint"]["usage_delta"],
            "cumulative_usage": execution["cumulative_usage"],
            "output_reducer": reducer,
            "final_reducer": final_reducer,
            "combined_checkpoint": combined,
            "merge_proposal_path": merge_proposal.as_posix(),
            "stage3a_finalized": False,
            "downstream_started": False,
        }
        _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
        return report

    finalization = _finalize_stage3a(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        approval_filename=APPROVAL_FILENAME,
    )
    checkpoint = execution["checkpoint"]
    completed = list(checkpoint["completed_execution_units"].values())
    ratios = [
        float(row["input_inflation_ratio"])
        for row in completed
        if row.get("input_inflation_ratio") is not None
    ]
    candidates = [
        json.loads(line)
        for line in (stage3a_dir / "extraction_candidates.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    candidate_status = Counter(
        str(row.get("disposition") or "unresolved") for row in candidates
    )
    formal_orphans = sum(
        row.get("candidate_type") == "measurement"
        and row.get("disposition") == "promoted"
        and not row.get("depends_on_candidate_ids")
        for row in candidates
    )
    histories = checkpoint["attempt_history"]
    retries = [
        row
        for rows in histories.values()
        for row in rows
        if row.get("retry_scheduled")
    ]
    report = {
        **finalization,
        "document_id": document_id,
        "transport_attempts": checkpoint["usage_delta"]["billable_calls"],
        "successful_provider_calls": checkpoint["successful_provider_calls"],
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "transport_retries": retries,
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": execution["cumulative_usage"],
        "network_preflight": network,
        "route_distribution": proposal["route_distribution"],
        "output_reducer": reducer,
        "final_reducer": final_reducer,
        "combined_checkpoint": combined,
        "candidate_disposition": dict(sorted(candidate_status.items())),
        "formal_measurement_orphans": formal_orphans,
        "input_inflation": {
            "unit_count": len(ratios),
            "average_ratio": sum(ratios) / len(ratios) if ratios else None,
            "maximum_ratio": max(ratios) if ratios else None,
            "minimum_ratio": min(ratios) if ratios else None,
        },
        "duplicate_billing_risk": False,
        "empty_completion_count": 0,
        "output_exhausted_count": 0,
        "cache_hits": 0,
        "dynamic_split_count": 0,
        "repair_call_count": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "new_provider_repair_wave": False,
        "downstream_started": False,
    }
    _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
    return report


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / args.document_id
    )
    lock_path = stage4_dir / "run.lock"
    if lock_path.exists():
        report = {
            "status": "preflight_failed_closed",
            "document_id": args.document_id,
            "provider_calls": 0,
            "error_type": "RunLockError",
            "error": "run.lock exists before transport recovery",
        }
    else:
        try:
            with RunLock(
                lock_path,
                "stage3a-completeness-v3-execution-r2-transport-recovery-v1",
            ):
                report = execute_recovery(
                    settings=settings,
                    document_id=args.document_id,
                    preflight_only=args.preflight_only,
                )
        except Exception as exc:
            ledger_path = stage4_dir / "billable_budget_ledger.json"
            usage = _ledger_usage(ledger_path) if ledger_path.exists() else {}
            report = {
                "status": "preflight_failed_closed",
                "document_id": args.document_id,
                "provider_calls": max(
                    0,
                    int(usage.get("provider_calls") or 0)
                    - BASELINE_USAGE["provider_calls"],
                ),
                "current_usage": usage,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] in {
        "preflight_valid",
        "network_preflight_failed",
        "provider_failed_closed",
        "merge_repair_wave_requires_approval",
        "stage3a_completed",
    } else 1


if __name__ == "__main__":
    raise SystemExit(_main())
