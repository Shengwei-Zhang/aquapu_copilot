"""Replay E925 with raw capture, then finish the frozen R2 execution graph."""

from __future__ import annotations

import argparse
import json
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
from backend.services.literature.nonsemantic_note_overflow import (
    POLICY_VERSION as NOTE_POLICY_VERSION,
)
from backend.services.literature.nonsemantic_note_overflow import (
    NoteOverflowSalvageError,
    salvage_nonsemantic_note_overflow,
)
from backend.services.literature.provider_raw_capture import (
    CAPTURE_POLICY_VERSION,
    RawCaptureContext,
    RawCapturingRoutedProvider,
    load_verified_raw_capture,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    V3ExecutionError,
    _ledger_usage,
    _persist_cumulative_ledger,
    _read_json,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r1_recovery import (
    ADJUDICATION_FILENAME,
    _reduce_and_materialize_adjudicated,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    DOCUMENT_ID,
    RESULTS_R2_FILENAME,
    _combined_checkpoint,
    _finalize_stage3a,
    _materialize_output_reducers,
    _r2_context,
    _r2_messages,
    _request_contract,
    _route_contract,
    _save_r2_result,
    _validate_output_response,
    _write_once,
)
from backend.services.literature.stage3a_execution_r2_transport_recovery import (
    CHECKPOINT_FILENAME as PRIOR_TRANSPORT_CHECKPOINT_FILENAME,
)
from backend.services.literature.stage3a_execution_r2_transport_recovery import (
    _validate_frozen_proposal,
)
from backend.services.literature.stage3a_note_overflow_remediation import (
    DIAGNOSIS_FILENAME,
    REPAIR_PROPOSAL_FILENAME,
    STABILITY_FILENAME,
)
from backend.services.literature.stage3a_output_exhaustion_r2 import (
    OUTPUT_NOTE_MAX_CHARS,
    RECOVERY_PROMPT_VERSION,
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

UNIT_ID = "AUDIT-GRANDCHILD-E925789F0B9B7B0A360F"
REQUEST_SHA = "87378a269c53975a75027e56e3d885d522220e204fafa2e8246aa8ca22298324"
CACHE_KEY = "7b197596d8ab3882b8c1f4a04066df8160171bff9524a0ca2ced1c2b2aba6f00"
EXPECTED_REMEDIATION_HASHES = {
    "diagnosis_sha256": (
        "a08fb4120e5899bb558011ae9ffb1d54091373eb63ecdc15d3ad4fb79daa07b7"
    ),
    "repair_proposal_sha256": (
        "b4c439fdf95db471c59acac3709736b8e1af13e4aec4ee4050c86474c7266f71"
    ),
    "stability_proof_sha256": (
        "1df0270f0b153b9a3e3a28f7d418bc233fd197a30ff1e070863159160497a920"
    ),
}
BASELINE_USAGE = {
    "provider_calls": 417,
    "input_tokens": 6_420_959,
    "output_tokens": 1_759_012,
    "cache_hits": 170,
}
CAPS = {
    "provider_calls": 449,
    "input_tokens": 7_400_000,
    "output_tokens": 2_150_000,
}
GLOBAL_TRANSPORT_RETRY_LIMIT = 3
APPROVAL_FILENAME = "budget_approval_stage3a_r2_raw_capture_replay_v1.json"
PREFLIGHT_FILENAME = "stage3a_completeness_audit_v3_r2_raw_capture_preflight.json"
NETWORK_PREFLIGHT_FILENAME = (
    "stage3a_completeness_audit_v3_r2_raw_capture_network_preflight.json"
)
CHECKPOINT_FILENAME = "stage3a_completeness_audit_v3_r2_raw_capture_checkpoint.json"
EFFECTIVE_CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_r2_raw_capture_effective_checkpoint.json"
)
NORMALIZATION_DIRNAME = "nonsemantic_note_normalizations"
REPORT_FILENAME = "stage3a_r2_raw_capture_recovery_report.json"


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


def _approval_payload(proposal: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": "stage3a-r2-raw-capture-replay-approval-v1",
        "status": "approved",
        "document_id": DOCUMENT_ID,
        "approved_phase": "stage3a_r2_raw_capture_replay_and_completion_only",
        "remediation_hashes": EXPECTED_REMEDIATION_HASHES,
        "r2_proposal_sha256": (
            "a5d1cea63d4ac286db0aeb8970359cc1cdb2565861eb715bcea416beef9d8f47"
        ),
        "canonical_request_set_sha256": (
            "ef023683aca0b21b02fa300d1e6d2ab026d81c546b5ddbb9eff2ab737dd3f591"
        ),
        "execution_id_set_sha256": (
            "c92e351ce61295391488655515bd9c37171dd0084f226224cead332b74f63276"
        ),
        "immutable_snapshot_sha256": (
            "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
        ),
        "baseline_usage": BASELINE_USAGE,
        "caps": CAPS,
        "execution_unit_ids": proposal["remaining_execution_unit_ids"],
        "e925": {
            "unit_id": UNIT_ID,
            "canonical_request_sha256": REQUEST_SHA,
            "cache_key": CACHE_KEY,
            "route": "deepseek-pro/thinking-disabled",
            "approved_replay_attempts": 1,
            "maximum_transport_retries": 1,
        },
        "policies": {
            "raw_capture": CAPTURE_POLICY_VERSION,
            "note_normalization": NOTE_POLICY_VERSION,
            "transport_retry": "transport-retry-policy-v1",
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


def _preflight(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    remediation_paths = {
        "diagnosis_sha256": stage3a_dir / DIAGNOSIS_FILENAME,
        "repair_proposal_sha256": stage3a_dir / REPAIR_PROPOSAL_FILENAME,
        "stability_proof_sha256": stage3a_dir / STABILITY_FILENAME,
    }
    for field, path in remediation_paths.items():
        if _sha256_file(path) != EXPECTED_REMEDIATION_HASHES[field]:
            raise V3ExecutionError(f"E925 remediation binding changed: {field}")
    proposal, request_rows, existing = _validate_frozen_proposal(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        ledger_baseline=BASELINE_USAGE,
    )
    unit = next(
        row for row in proposal["execution_units"] if row["audit_unit_id"] == UNIT_ID
    )
    if (
        unit["request_contract"]["canonical_request_sha256"] != REQUEST_SHA
        or unit["request_contract"]["cache_key"] != CACHE_KEY
        or unit["request_contract"]["model_tier"] != "pro"
        or unit["request_contract"]["thinking_mode"] != "disabled"
    ):
        raise V3ExecutionError("E925 request identity changed")
    prior = _read_json(stage3a_dir / PRIOR_TRANSPORT_CHECKPOINT_FILENAME)
    history = (prior.get("attempt_history") or {}).get(UNIT_ID) or []
    if (
        prior.get("completed_execution_units")
        or prior.get("stopped_execution_unit") != UNIT_ID
        or "note bound exceeded" not in str(prior.get("stop_error") or "")
        or len(history) != 1
        or int((prior.get("transport_retry_pool") or {}).get("used") or 0) != 0
    ):
        raise V3ExecutionError("E925 prior note-overflow lineage changed")
    if (stage3a_dir / RESULTS_R2_FILENAME).exists():
        raise V3ExecutionError("R2 success results unexpectedly exist before replay")

    approval = _approval_payload(proposal)
    _write_once(stage4_dir / APPROVAL_FILENAME, approval)
    protected_hashes = {
        **existing["existing_artifact_hashes"],
        "prior_transport_checkpoint_sha256": _sha256_file(
            stage3a_dir / PRIOR_TRANSPORT_CHECKPOINT_FILENAME
        ),
    }
    preflight = {
        "version": "stage3a-r2-raw-capture-preflight-v1",
        "status": "valid",
        "document_id": DOCUMENT_ID,
        "approval_sha256": _sha256_file(stage4_dir / APPROVAL_FILENAME),
        "baseline_usage": BASELINE_USAGE,
        "caps": CAPS,
        "execution_unit_count": 29,
        "execution_unit_ids": proposal["remaining_execution_unit_ids"],
        "request_rows": request_rows,
        "protected_hashes": protected_hashes,
        "raw_capture_policy": CAPTURE_POLICY_VERSION,
        "note_normalization_policy": NOTE_POLICY_VERSION,
        "transport_retry_pool": {"used": 0, "limit": 3},
        "e925_replay_only_after_gate": True,
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / PREFLIGHT_FILENAME, preflight)
    return proposal, preflight


def _semantic_validator(
    *,
    response: CompletenessAuditResponse,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    _validate_completeness_response_projection(response, payload=payload)
    owned = unit["execution_output_scope"]["owned_targets"]
    if len(response.misses) > len(owned):
        raise V3ExecutionError(f"{unit['audit_unit_id']}: response item bound exceeded")
    if len(response.notes) > 1:
        raise V3ExecutionError(
            f"{unit['audit_unit_id']}: top-level notes item bound exceeded"
        )


def _write_success_cache(
    *,
    path: Path,
    content: str,
    response: CompletenessAuditResponse,
    provenance: list[Any],
    envelope: dict[str, Any],
) -> None:
    payload = {
        "content": content,
        "parsed_result": response.model_dump(mode="json"),
        "provider_provenance": [
            row.model_dump(mode="json") if hasattr(row, "model_dump") else row
            for row in provenance
        ],
        "execution_envelope": envelope,
    }
    _atomic_write_json(path, payload)


def _validate_or_normalize(
    *,
    stage3a_dir: Path,
    unit: dict[str, Any],
    payload: dict[str, Any],
    result: Any,
    capture: dict[str, Any],
) -> tuple[CompletenessAuditResponse, str, dict[str, Any]]:
    response = result.parsed_result
    if response is None:
        raise V3ExecutionError(f"{unit['audit_unit_id']}: parsed response missing")
    raw_artifact = load_verified_raw_capture(Path(capture["artifact_path"]))
    raw_content = str(raw_artifact["raw_final_content"])
    try:
        _validate_output_response(response=response, unit=unit, payload=payload)
        return response, raw_content, {
            "status": "provider_completed",
            "raw_capture": capture,
            "normalization_policy": None,
            "note_overflow": False,
            "semantic_fields_changed": False,
        }
    except V3ExecutionError as exc:
        if "note bound exceeded" not in str(exc):
            raise

    provenance = [
        row.model_dump(mode="json") if hasattr(row, "model_dump") else row
        for row in result.provider_provenance
    ]

    def validate(candidate: CompletenessAuditResponse) -> None:
        _semantic_validator(
            response=candidate,
            unit=unit,
            payload=payload,
        )

    runs = [
        salvage_nonsemantic_note_overflow(
            raw_content=raw_content,
            unit_id=str(unit["audit_unit_id"]),
            expected_unit_id=str(unit["audit_unit_id"]),
            original_cache_key=str(unit["request_contract"]["cache_key"]),
            validator_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
            note_limit=OUTPUT_NOTE_MAX_CHARS,
            provider_provenance=provenance,
            semantic_validator=validate,
        )
        for _ in range(3)
    ]
    response_hashes = {
        _canonical_json_hash(row[0].model_dump(mode="json")) for row in runs
    }
    artifact_hashes = {_canonical_json_hash(row[1]) for row in runs}
    if len(response_hashes) != 1 or len(artifact_hashes) != 1:
        raise NoteOverflowSalvageError("note normalization is not deterministic")
    canonical, artifact = runs[0]
    artifact["raw_capture"] = capture
    artifact["raw_capture_artifact_sha256"] = capture["artifact_sha256"]
    normalization_path = (
        stage3a_dir
        / NORMALIZATION_DIRNAME
        / f"{unit['audit_unit_id']}.json"
    )
    _write_once(normalization_path, artifact)
    canonical_content = json.dumps(
        canonical.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    overflow_rows = artifact["overflows"]
    return canonical, canonical_content, {
        "status": "provider_completed_with_nonsemantic_normalization",
        "raw_capture": capture,
        "normalization_artifact_path": normalization_path.as_posix(),
        "normalization_artifact_sha256": _sha256_file(normalization_path),
        "normalization_policy": NOTE_POLICY_VERSION,
        "note_overflow": True,
        "raw_response_sha256": artifact["raw_response_sha256"],
        "raw_note_sha256": [row["raw_note_sha256"] for row in overflow_rows],
        "raw_note_length": [row["raw_note_length"] for row in overflow_rows],
        "canonical_note_length": [
            row["canonical_note_length"] for row in overflow_rows
        ],
        "semantic_fields_changed": False,
        "normalization_stability_runs": 3,
    }


def _execute(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    proposal: dict[str, Any],
    preflight: dict[str, Any],
    network: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_path = stage3a_dir / CHECKPOINT_FILENAME
    if checkpoint_path.exists():
        raise V3ExecutionError("raw-capture recovery checkpoint already exists")
    checkpoint: dict[str, Any] = {
        "version": "stage3a-r2-raw-capture-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "preflight_sha256": _sha256_file(stage3a_dir / PREFLIGHT_FILENAME),
        "network_preflight_sha256": _sha256_file(
            stage3a_dir / NETWORK_PREFLIGHT_FILENAME
        ),
        "prior_transport_checkpoint_sha256": _sha256_file(
            stage3a_dir / PRIOR_TRANSPORT_CHECKPOINT_FILENAME
        ),
        "completed_execution_units": {},
        "attempt_history": {},
        "transport_retry_pool": {"used": 0, "limit": 3, "remaining": 3},
        "successful_provider_calls": 0,
        "raw_capture_count": 0,
        "note_salvage_count": 0,
        "usage_delta": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "cumulative_usage": BASELINE_USAGE,
    }
    _atomic_write_json(checkpoint_path, checkpoint)

    routed = _execution_settings(settings, stage3a_dir)
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=CAPS["provider_calls"] - BASELINE_USAGE["provider_calls"],
            max_input_tokens=CAPS["input_tokens"] - BASELINE_USAGE["input_tokens"],
            max_output_tokens=CAPS["output_tokens"] - BASELINE_USAGE["output_tokens"],
        ),
    )
    capturing = RawCapturingRoutedProvider(
        budgeted,
        capture_root=stage3a_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    executor = create_routed_executor(routed, provider=capturing)
    pool = TransportRetryPool(limit=GLOBAL_TRANSPORT_RETRY_LIMIT)
    units = {str(row["audit_unit_id"]): row for row in proposal["execution_units"]}
    payloads = proposal["execution_payloads"]
    ids = list(proposal["remaining_execution_unit_ids"])

    def persist_attempt(unit_id: str, row: dict[str, Any]) -> None:
        if capturing.last_capture is not None:
            row = {**row, "raw_capture": capturing.last_capture}
        checkpoint["attempt_history"].setdefault(unit_id, []).append(row)
        checkpoint["raw_capture_count"] = sum(
            1
            for rows in checkpoint["attempt_history"].values()
            for attempt in rows
            if attempt.get("raw_capture")
        )
        checkpoint["transport_retry_pool"] = {
            "used": pool.used,
            "limit": pool.limit,
            "remaining": pool.remaining,
        }
        checkpoint["usage_delta"] = budgeted.snapshot()
        checkpoint["cumulative_usage"] = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=BASELINE_USAGE,
            delta=budgeted.snapshot(),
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
                    f"{frozen_unit_id}: request changed before provider call"
                )
            _route_contract(executor, frozen_unit)
            return _identity(frozen_unit)

        def call_provider(
            frozen_context: Any = context,
            frozen_messages: list[dict[str, str]] = messages,
            frozen_unit: dict[str, Any] = unit,
            frozen_unit_id: str = unit_id,
            frozen_identity_value: RequestIdentity = frozen_identity,
            frozen_route: dict[str, Any] = route,
        ) -> Any:
            attempt_number = (
                len(checkpoint["attempt_history"].get(frozen_unit_id) or []) + 1
            )
            capturing.bind(
                RawCaptureContext(
                    document_id=DOCUMENT_ID,
                    execution_unit_id=frozen_unit_id,
                    attempt_id=(
                        f"{frozen_unit_id}-raw-capture-attempt-{attempt_number}"
                    ),
                    canonical_request_sha256=(
                        frozen_identity_value.canonical_request_sha256
                    ),
                    cache_key=frozen_identity_value.cache_key,
                    provider="deepseek",
                    model=frozen_identity_value.model_name,
                    route=frozen_route,
                    thinking={
                        "mode": frozen_identity_value.thinking_mode,
                        "reasoning_effort": frozen_identity_value.reasoning_effort,
                        "max_tokens": (
                            frozen_identity_value.configured_max_output_tokens
                        ),
                    },
                )
            )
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
                write_cache=False,
                parsed_result_validator=None,
            )
            if result.cache_hit or result.retry_count or result.fallback_used:
                raise V3ExecutionError(
                    f"{frozen_unit_id}: internal retry/cache/fallback prohibited"
                )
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
                usage_snapshot=budgeted.snapshot,
                on_attempt=record_attempt,
            )
        except TransportRetryStopped as exc:
            report = _failure_report(
                stage3a_dir=stage3a_dir,
                stage4_dir=stage4_dir,
                checkpoint=checkpoint,
                unit_id=unit_id,
                error=exc.cause,
                network=network,
            )
            return report

        result = recovered.value
        capture = capturing.last_capture
        if capture is None:
            raise V3ExecutionError(f"{unit_id}: raw capture missing after provider response")
        try:
            response, canonical_content, envelope = _validate_or_normalize(
                stage3a_dir=stage3a_dir,
                unit=unit,
                payload=payload,
                result=result,
                capture=capture,
            )
        except Exception as exc:
            checkpoint["attempt_history"][unit_id][-1][
                "post_capture_validation_error"
            ] = {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "raw_capture": capture,
            }
            _atomic_write_json(checkpoint_path, checkpoint)
            return _failure_report(
                stage3a_dir=stage3a_dir,
                stage4_dir=stage4_dir,
                checkpoint=checkpoint,
                unit_id=unit_id,
                error=exc,
                network=network,
            )

        _save_r2_result(
            path=stage3a_dir / RESULTS_R2_FILENAME,
            unit=unit,
            response=response,
            envelope={
                "execution_status": envelope["status"],
                "raw_capture": capture,
                "normalization": envelope,
            },
        )
        _write_success_cache(
            path=routed.deepseek_routing_cache_dir / f"{frozen_identity.cache_key}.json",
            content=canonical_content,
            response=response,
            provenance=result.provider_provenance,
            envelope=envelope,
        )
        attempts = recovered.attempts
        serialized = int(unit["request_contract"]["serialized_request_token_count"])
        input_tokens = sum(
            int(row["usage_delta"]["input_tokens"]) for row in attempts
        )
        output_tokens = sum(
            int(row["usage_delta"]["output_tokens"]) for row in attempts
        )
        checkpoint["completed_execution_units"][unit_id] = {
            "status": envelope["status"],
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
            "raw_capture": capture,
            "normalization": envelope,
            "cache_hit": False,
            "split_count": 0,
        }
        checkpoint["successful_provider_calls"] = len(
            checkpoint["completed_execution_units"]
        )
        if envelope["note_overflow"]:
            checkpoint["note_salvage_count"] += 1
        checkpoint["usage_delta"] = budgeted.snapshot()
        checkpoint["cumulative_usage"] = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=BASELINE_USAGE,
            delta=budgeted.snapshot(),
        )
        _atomic_write_json(checkpoint_path, checkpoint)
        print(
            json.dumps(
                {
                    "execution_unit": unit_id,
                    "index": index,
                    "total": len(ids),
                    "status": envelope["status"],
                    "attempts": len(attempts),
                    "transport_retries": len(attempts) - 1,
                    "raw_content_sha256": capture["raw_content_sha256"],
                    "note_overflow": envelope["note_overflow"],
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cumulative_usage": checkpoint["cumulative_usage"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if len(checkpoint["completed_execution_units"]) != 29:
        raise V3ExecutionError("raw-capture R2 execution did not finish all units")
    return {
        "status": "all_r2_execution_units_completed",
        "checkpoint": checkpoint,
        "cumulative_usage": checkpoint["cumulative_usage"],
    }


def _failure_report(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
    checkpoint: dict[str, Any],
    unit_id: str,
    error: Exception,
    network: dict[str, Any],
) -> dict[str, Any]:
    checkpoint["stopped_execution_unit"] = unit_id
    checkpoint["stop_error_type"] = type(error).__name__
    checkpoint["stop_error"] = str(error)
    checkpoint["usage_delta"] = checkpoint.get("usage_delta") or {
        "billable_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    _atomic_write_json(stage3a_dir / CHECKPOINT_FILENAME, checkpoint)
    attempts = checkpoint["attempt_history"].get(unit_id) or []
    raw_captures = [
        row["raw_capture"] for row in attempts if row.get("raw_capture")
    ]
    report = {
        "status": "provider_failed_closed",
        "document_id": DOCUMENT_ID,
        "failed_execution_unit": unit_id,
        "completed_execution_units": len(checkpoint["completed_execution_units"]),
        "transport_attempts": checkpoint["usage_delta"]["billable_calls"],
        "successful_provider_calls": checkpoint["successful_provider_calls"],
        "raw_capture_count": checkpoint["raw_capture_count"],
        "failed_response_raw_captures": raw_captures,
        "all_failed_responses_traceable": bool(raw_captures) or not attempts,
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": checkpoint["cumulative_usage"],
        "network_preflight": network,
        "error_type": type(error).__name__,
        "error": str(error),
        "duplicate_billing_risk": False,
        "downstream_started": False,
    }
    _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
    return report


def _effective_checkpoint(
    *,
    stage3a_dir: Path,
    checkpoint: dict[str, Any],
) -> Path:
    path = stage3a_dir / EFFECTIVE_CHECKPOINT_FILENAME
    payload = {
        "version": "stage3a-r2-raw-capture-effective-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed_execution_units": checkpoint["completed_execution_units"],
        "failed_execution_units": {},
        "raw_capture_checkpoint_sha256": _sha256_file(
            stage3a_dir / CHECKPOINT_FILENAME
        ),
        "prior_transport_checkpoint_sha256": _sha256_file(
            stage3a_dir / PRIOR_TRANSPORT_CHECKPOINT_FILENAME
        ),
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": checkpoint["cumulative_usage"],
    }
    _atomic_write_json(path, payload)
    return path


def execute_raw_capture_recovery(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("raw-capture replay approval is document-specific")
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
        network=network,
    )
    if execution["status"] != "all_r2_execution_units_completed":
        return execution

    reducer, _ = _materialize_output_reducers(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
    )
    effective = _effective_checkpoint(
        stage3a_dir=stage3a_dir,
        checkpoint=execution["checkpoint"],
    )
    combined = _combined_checkpoint(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
        r2_checkpoint_path=effective,
    )
    adjudication = _read_json(stage3a_dir / ADJUDICATION_FILENAME)
    final_reducer, merge_proposal = _reduce_and_materialize_adjudicated(
        stage3a_dir=stage3a_dir,
        runtime_r1=_read_json(
            stage3a_dir
            / "stage3a_completeness_audit_v3_execution_r1_proposal.json"
        ),
        adjudication=adjudication,
    )
    if merge_proposal is not None:
        report = {
            "status": "merge_repair_wave_requires_approval",
            "document_id": document_id,
            "provider_calls": execution["checkpoint"]["usage_delta"][
                "billable_calls"
            ],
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
    completed = checkpoint["completed_execution_units"]
    captures = [
        row["raw_capture"] for row in completed.values() if row.get("raw_capture")
    ]
    e925 = completed[UNIT_ID]
    report = {
        **finalization,
        "document_id": document_id,
        "provider_calls": checkpoint["usage_delta"]["billable_calls"],
        "transport_attempts": checkpoint["usage_delta"]["billable_calls"],
        "successful_provider_calls": checkpoint["successful_provider_calls"],
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": execution["cumulative_usage"],
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "raw_capture_count": len(captures),
        "raw_capture_coverage": {
            "captured": len(captures),
            "successful_provider_units": len(completed),
            "coverage_ratio": len(captures) / len(completed),
        },
        "all_failed_responses_traceable": True,
        "note_salvage_count": checkpoint["note_salvage_count"],
        "e925": {
            "status": e925["status"],
            "raw_response_sha256": e925["raw_capture"]["raw_content_sha256"],
            "normalization": e925["normalization"],
        },
        "output_reducer": reducer,
        "final_reducer": final_reducer,
        "combined_checkpoint": combined,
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
            "error": "run.lock exists before raw-capture replay",
        }
    else:
        try:
            with RunLock(lock_path, "stage3a-r2-raw-capture-recovery-v1"):
                report = execute_raw_capture_recovery(
                    settings=settings,
                    document_id=args.document_id,
                    preflight_only=args.preflight_only,
                )
        except Exception as exc:
            report = {
                "status": "preflight_failed_closed",
                "document_id": args.document_id,
                "provider_calls": 0,
                "current_usage": _ledger_usage(
                    stage4_dir / "billable_budget_ledger.json"
                ),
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
