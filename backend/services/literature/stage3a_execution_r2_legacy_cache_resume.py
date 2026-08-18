"""Resume the frozen R2 graph after deterministic legacy cache identity repair."""

from __future__ import annotations

import argparse
import hashlib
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
from backend.services.literature.legacy_cache_identity import (
    SIDECAR_FILENAME,
    VALIDATOR_FINGERPRINT,
    ResolvedCacheIdentity,
    materialize_legacy_cache_identity_sidecar,
    resolve_execution_cache_identity,
    validate_cache_identity_set,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
    load_verified_raw_capture,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    V3ExecutionError,
    _ledger_usage,
    _NoCallProvider,
    _persist_cumulative_ledger,
    _read_json,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r1_recovery import (
    ADJUDICATED_REDUCER_FILENAME,
    ADJUDICATION_FILENAME,
    _reduce_and_materialize_adjudicated,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_execution_r2_raw_capture_recovery import (
    CHECKPOINT_FILENAME as PRIOR_RAW_CHECKPOINT_FILENAME,
)
from backend.services.literature.stage3a_execution_r2_raw_capture_recovery import (
    UNIT_ID as E925_UNIT_ID,
)
from backend.services.literature.stage3a_execution_r2_raw_capture_recovery import (
    _validate_or_normalize,
    _write_success_cache,
)
from backend.services.literature.stage3a_execution_r2_runner import (
    DOCUMENT_ID,
    EXPECTED_HASHES,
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
    _validate_frozen_proposal,
)
from backend.services.literature.stage3a_output_exhaustion_r2 import (
    PROPOSAL_R2_FILENAME,
)
from backend.services.literature.stage3a_pipeline import (
    _atomic_write_json,
    _canonical_json_hash,
)
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportRetryPool,
    TransportRetryStopped,
    execute_with_transport_retry,
    network_transport_preflight,
)

SECOND_COMPLETED_UNIT_ID = "AUDIT-GRANDCHILD-8161544D7870193A6868"
COMPLETED_IDS = (E925_UNIT_ID, SECOND_COMPLETED_UNIT_ID)
FIRST_REMAINING_UNIT_ID = "AUDIT-CHILD-3A2802C38A7A657DB05F"
BASELINE_USAGE = {
    "provider_calls": 419,
    "input_tokens": 6_497_037,
    "output_tokens": 1_759_038,
    "cache_hits": 170,
}
CAPS = {
    "provider_calls": 449,
    "input_tokens": 7_400_000,
    "output_tokens": 2_150_000,
}
COMPLETION_USAGE = {
    "provider_calls": 446,
    "input_tokens": 7_160_905,
    "output_tokens": 1_805_520,
    "cache_hits": 170,
}
GLOBAL_TRANSPORT_RETRY_LIMIT = 3
APPROVAL_FILENAME = "budget_approval_stage3a_r2_legacy_cache_resume_v1.json"
PREFLIGHT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_legacy_cache_preflight.json"
)
STABILITY_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_legacy_cache_stability.json"
)
NETWORK_PREFLIGHT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_legacy_cache_network.json"
)
CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_legacy_cache_resume_checkpoint.json"
)
EFFECTIVE_CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_legacy_cache_effective_checkpoint.json"
)
REPORT_FILENAME = "stage3a_r2_legacy_cache_resume_report.json"


def _tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    if not path.exists():
        return digest.hexdigest()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(child.relative_to(path).as_posix().encode())
        digest.update(b"\0")
        digest.update(child.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _identity(
    *,
    unit: dict[str, Any],
    resolved: ResolvedCacheIdentity,
) -> RequestIdentity:
    contract = unit["request_contract"]
    return RequestIdentity(
        canonical_request_sha256=resolved.canonical_request_sha256,
        cache_key=resolved.cache_key,
        dependency_hash=str(unit["dependency_hash"]),
        model_name=str(contract["model_name"]),
        model_tier=str(contract["model_tier"]),
        thinking_mode=str(contract["thinking_mode"]),
        reasoning_effort=contract.get("reasoning_effort"),
        configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
    )


def _protected_hashes(stage3a_dir: Path, stage4_dir: Path) -> dict[str, str]:
    return {
        "proposal_sha256": _sha256_file(stage3a_dir / PROPOSAL_R2_FILENAME),
        "ledger_sha256": _sha256_file(stage4_dir / "billable_budget_ledger.json"),
        "routing_log_sha256": _sha256_file(stage3a_dir.parent / "routing_usage.csv"),
        "results_sha256": _sha256_file(stage3a_dir / RESULTS_R2_FILENAME),
        "prior_checkpoint_sha256": _sha256_file(
            stage3a_dir / PRIOR_RAW_CHECKPOINT_FILENAME
        ),
        "raw_response_tree_sha256": _tree_sha256(
            stage3a_dir / "raw_provider_responses"
        ),
    }


def _validate_existing_successes(
    *,
    stage3a_dir: Path,
    proposal: dict[str, Any],
    resolved: dict[str, ResolvedCacheIdentity],
) -> dict[str, Any]:
    results = _read_json(stage3a_dir / RESULTS_R2_FILENAME)
    rows = results.get("audit_results") or {}
    if set(rows) != set(COMPLETED_IDS):
        raise V3ExecutionError("existing raw-capture result membership changed")
    checkpoint = _read_json(stage3a_dir / PRIOR_RAW_CHECKPOINT_FILENAME)
    completed = checkpoint.get("completed_execution_units") or {}
    if (
        set(completed) != set(COMPLETED_IDS)
        or checkpoint.get("cumulative_usage") != BASELINE_USAGE
        or int((checkpoint.get("transport_retry_pool") or {}).get("used") or 0)
        != 0
    ):
        raise V3ExecutionError("existing raw-capture checkpoint changed")
    units = {
        str(unit["audit_unit_id"]): unit for unit in proposal["execution_units"]
    }
    payloads = proposal["execution_payloads"]
    identities: list[dict[str, str]] = []
    for unit_id in COMPLETED_IDS:
        saved = rows[unit_id]
        unit = units[unit_id]
        response = CompletenessAuditResponse.model_validate(saved["response"])
        _validate_output_response(
            response=response,
            unit=unit,
            payload=payloads[unit_id],
        )
        capture = saved.get("raw_capture") or {}
        artifact = load_verified_raw_capture(Path(capture["artifact_path"]))
        if (
            saved.get("execution_status") != "provider_completed"
            or response.misses
            or response.notes
            or (saved.get("normalization") or {}).get("note_overflow")
            or (saved.get("normalization") or {}).get("semantic_fields_changed")
            or capture.get("raw_content_sha256")
            != artifact.get("raw_content_sha256")
            or completed[unit_id].get("cache_key") != resolved[unit_id].cache_key
            or completed[unit_id].get("canonical_request_sha256")
            != resolved[unit_id].canonical_request_sha256
        ):
            raise V3ExecutionError(f"{unit_id}: existing success validation failed")
        identities.append(
            {
                "execution_unit_id": unit_id,
                "canonical_request_sha256": resolved[
                    unit_id
                ].canonical_request_sha256,
                "cache_key": resolved[unit_id].cache_key,
                "raw_content_sha256": str(capture["raw_content_sha256"]),
            }
        )
    if (
        len({row["execution_unit_id"] for row in identities}) != 2
        or len({row["canonical_request_sha256"] for row in identities}) != 2
        or len({row["cache_key"] for row in identities}) != 2
    ):
        raise V3ExecutionError("existing success cache identity collision")
    return {
        "status": "valid",
        "count": 2,
        "identities": identities,
        "same_raw_content_allowed": (
            len({row["raw_content_sha256"] for row in identities}) == 1
        ),
        "cache_identity_collision": False,
    }


def _preflight(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, ResolvedCacheIdentity],
]:
    before = _protected_hashes(stage3a_dir, stage4_dir)
    proposal, request_rows, _ = _validate_frozen_proposal(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        ledger_baseline=BASELINE_USAGE,
        allowed_r2_result_ids=frozenset(COMPLETED_IDS),
    )
    if _sha256_file(stage3a_dir / PROPOSAL_R2_FILENAME) != EXPECTED_HASHES[
        "active_r2_proposal_sha256"
    ]:
        raise V3ExecutionError("active R2 proposal hash changed")
    if proposal["remaining_execution_unit_ids"][:2] != list(COMPLETED_IDS):
        raise V3ExecutionError("completed R2 prefix changed")
    remaining_ids = list(proposal["remaining_execution_unit_ids"][2:])
    if len(remaining_ids) != 27 or remaining_ids[0] != FIRST_REMAINING_UNIT_ID:
        raise V3ExecutionError("remaining R2 execution order changed")

    routed = _execution_settings(settings, stage3a_dir)
    executor = create_routed_executor(routed, provider=_NoCallProvider())
    sidecar_path = stage3a_dir / SIDECAR_FILENAME
    runs: list[tuple[dict[str, Any], str]] = []
    for _ in range(3):
        runs.append(
            materialize_legacy_cache_identity_sidecar(
                path=sidecar_path,
                document_id=DOCUMENT_ID,
                proposal=proposal,
                executor=executor,
                settings=routed,
                source_proposal_sha256=EXPECTED_HASHES[
                    "active_r2_proposal_sha256"
                ],
            )
        )
    if len({row[1] for row in runs}) != 1:
        raise V3ExecutionError("legacy cache sidecar is not byte-stable")
    sidecar = runs[0][0]
    resolved_runs = [
        validate_cache_identity_set(
            proposal=proposal,
            sidecar=row[0],
            executor=executor,
            settings=routed,
        )
        for row in runs
    ]
    cache_sets = [
        [(key, value.cache_key) for key, value in rows.items()]
        for rows in resolved_runs
    ]
    if not all(rows == cache_sets[0] for rows in cache_sets[1:]):
        raise V3ExecutionError("legacy cache identities are not stable")
    resolved = resolved_runs[0]
    existing = _validate_existing_successes(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
        resolved=resolved,
    )
    after = _protected_hashes(stage3a_dir, stage4_dir)
    if before != after:
        raise V3ExecutionError("zero-call sidecar generation changed protected state")
    stability = {
        "version": "stage3a-r2-legacy-cache-stability-v1",
        "document_id": DOCUMENT_ID,
        "status": "valid",
        "runs": 3,
        "sidecar_sha256_runs": [row[1] for row in runs],
        "cache_key_set_sha256_runs": [
            _canonical_json_hash(rows) for rows in cache_sets
        ],
        "protected_hashes_before": before,
        "protected_hashes_after": after,
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / STABILITY_FILENAME, stability)
    approval = {
        "version": "stage3a-r2-legacy-cache-resume-approval-v1",
        "document_id": DOCUMENT_ID,
        "status": "approved",
        "baseline_usage": BASELINE_USAGE,
        "caps": CAPS,
        "frozen_hashes": EXPECTED_HASHES,
        "legacy_sidecar_sha256": runs[0][1],
        "remaining_execution_unit_ids": remaining_ids,
        "transport_retry_pool": {"used": 0, "limit": 3},
        "restrictions": {
            "rerun_completed": False,
            "dynamic_split": False,
            "route_change": False,
            "schema_repair": False,
            "mock": False,
            "fallback": False,
            "ocr": False,
            "downstream": False,
        },
    }
    _write_once(stage4_dir / APPROVAL_FILENAME, approval)
    preflight = {
        "version": "stage3a-r2-legacy-cache-preflight-v1",
        "document_id": DOCUMENT_ID,
        "status": "valid",
        "legacy_sidecar_sha256": runs[0][1],
        "legacy_identity_count": sidecar["legacy_unit_count"],
        "all_execution_identity_count": len(resolved),
        "remaining_execution_unit_count": len(remaining_ids),
        "remaining_execution_unit_ids": remaining_ids,
        "existing_success_validation": existing,
        "request_rows": request_rows,
        "normalization_validator_fingerprint": VALIDATOR_FINGERPRINT,
        "protected_hashes": after,
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / PREFLIGHT_FILENAME, preflight)
    return proposal, preflight, resolved


def _failure_report(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
    checkpoint: dict[str, Any],
    unit_id: str,
    error: Exception,
) -> dict[str, Any]:
    checkpoint["stopped_execution_unit"] = unit_id
    checkpoint["stop_error_type"] = type(error).__name__
    checkpoint["stop_error"] = str(error)
    _atomic_write_json(stage3a_dir / CHECKPOINT_FILENAME, checkpoint)
    report = {
        "status": "provider_failed_closed",
        "document_id": DOCUMENT_ID,
        "failed_execution_unit": unit_id,
        "error_type": type(error).__name__,
        "error": str(error),
        "new_completed_execution_units": len(
            checkpoint["new_completed_execution_units"]
        ),
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": checkpoint["cumulative_usage"],
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "raw_capture_count": checkpoint["raw_capture_count"],
        "downstream_started": False,
    }
    _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
    return report


def _execute(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    proposal: dict[str, Any],
    preflight: dict[str, Any],
    resolved: dict[str, ResolvedCacheIdentity],
) -> dict[str, Any]:
    checkpoint_path = stage3a_dir / CHECKPOINT_FILENAME
    if checkpoint_path.exists():
        raise V3ExecutionError("legacy-cache resume checkpoint already exists")
    prior = _read_json(stage3a_dir / PRIOR_RAW_CHECKPOINT_FILENAME)
    checkpoint: dict[str, Any] = {
        "version": "stage3a-r2-legacy-cache-resume-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "preflight_sha256": _sha256_file(stage3a_dir / PREFLIGHT_FILENAME),
        "legacy_sidecar_sha256": _sha256_file(stage3a_dir / SIDECAR_FILENAME),
        "prior_checkpoint_sha256": _sha256_file(
            stage3a_dir / PRIOR_RAW_CHECKPOINT_FILENAME
        ),
        "reused_completed_execution_units": prior["completed_execution_units"],
        "new_completed_execution_units": {},
        "attempt_history": {},
        "transport_retry_pool": {"used": 0, "limit": 3, "remaining": 3},
        "raw_capture_count": 2,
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
    sidecar = _read_json(stage3a_dir / SIDECAR_FILENAME)
    pool = TransportRetryPool(limit=GLOBAL_TRANSPORT_RETRY_LIMIT)
    units = {
        str(row["audit_unit_id"]): row for row in proposal["execution_units"]
    }
    payloads = proposal["execution_payloads"]
    ids = list(preflight["remaining_execution_unit_ids"])

    def persist_attempt(unit_id: str, row: dict[str, Any]) -> None:
        if capturing.last_capture is not None:
            row = {**row, "raw_capture": capturing.last_capture}
        checkpoint["attempt_history"].setdefault(unit_id, []).append(row)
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
        context = _r2_context(unit=unit)
        route = _route_contract(executor, unit)
        messages = _r2_messages(settings=routed, unit=unit, payload=payload)
        runtime_cache_key = executor.resolve_cache_key(
            context=context,
            messages=messages,
            prompt_version=str(unit["request_contract"]["prompt_version"]),
            schema_version=str(unit["request_contract"]["schema_version"]),
        )
        cache_identity = resolve_execution_cache_identity(
            execution_unit=unit,
            frozen_request_contract=unit["request_contract"],
            cache_identity_sidecar=sidecar,
            recomputed_cache_key=runtime_cache_key,
        )
        frozen_identity = _identity(unit=unit, resolved=cache_identity)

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
                    f"{frozen_unit_id}: frozen request changed before call"
                )
            frozen_context = _r2_context(unit=frozen_unit)
            frozen_messages = _r2_messages(
                settings=routed,
                unit=frozen_unit,
                payload=frozen_payload,
            )
            recomputed = executor.resolve_cache_key(
                context=frozen_context,
                messages=frozen_messages,
                prompt_version=str(contract["prompt_version"]),
                schema_version=str(contract["schema_version"]),
            )
            current = resolve_execution_cache_identity(
                execution_unit=frozen_unit,
                frozen_request_contract=contract,
                cache_identity_sidecar=sidecar,
                recomputed_cache_key=recomputed,
            )
            _route_contract(executor, frozen_unit)
            return _identity(unit=frozen_unit, resolved=current)

        def call_provider(
            frozen_context: Any = context,
            frozen_messages: list[dict[str, str]] = messages,
            frozen_unit: dict[str, Any] = unit,
            frozen_unit_id: str = unit_id,
            frozen_cache_identity: ResolvedCacheIdentity = cache_identity,
            frozen_route: dict[str, Any] = route,
        ) -> Any:
            attempt_number = (
                len(checkpoint["attempt_history"].get(frozen_unit_id) or []) + 1
            )
            capturing.bind(
                RawCaptureContext(
                    document_id=DOCUMENT_ID,
                    execution_unit_id=frozen_unit_id,
                    attempt_id=f"{frozen_unit_id}-legacy-resume-attempt-{attempt_number}",
                    canonical_request_sha256=(
                        frozen_cache_identity.canonical_request_sha256
                    ),
                    cache_key=frozen_cache_identity.cache_key,
                    provider="deepseek",
                    model=str(frozen_unit["request_contract"]["model_name"]),
                    route=frozen_route,
                    thinking={
                        "mode": frozen_unit["request_contract"]["thinking_mode"],
                        "reasoning_effort": frozen_unit["request_contract"].get(
                            "reasoning_effort"
                        ),
                        "max_tokens": frozen_unit["request_contract"][
                            "configured_max_output_tokens"
                        ],
                    },
                )
            )
            result = executor.execute(
                context=frozen_context,
                messages=frozen_messages,
                response_model=CompletenessAuditResponse,
                prompt_version=str(
                    frozen_unit["request_contract"]["prompt_version"]
                ),
                schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                allow_model_fallback=False,
                bypass_cache=True,
                write_cache=False,
                parsed_result_validator=None,
            )
            if result.cache_hit or result.retry_count or result.fallback_used:
                raise V3ExecutionError(
                    f"{frozen_unit_id}: internal cache/retry/fallback prohibited"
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
            return _failure_report(
                stage3a_dir=stage3a_dir,
                stage4_dir=stage4_dir,
                checkpoint=checkpoint,
                unit_id=unit_id,
                error=exc.cause,
            )
        result = recovered.value
        capture = capturing.last_capture
        if capture is None:
            return _failure_report(
                stage3a_dir=stage3a_dir,
                stage4_dir=stage4_dir,
                checkpoint=checkpoint,
                unit_id=unit_id,
                error=V3ExecutionError(f"{unit_id}: raw capture missing"),
            )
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
            )
        _save_r2_result(
            path=stage3a_dir / RESULTS_R2_FILENAME,
            unit=unit,
            response=response,
            envelope={
                "execution_status": envelope["status"],
                "raw_capture": capture,
                "normalization": envelope,
                "cache_identity": {
                    "cache_key": cache_identity.cache_key,
                    "source": cache_identity.source,
                    "builder_version": cache_identity.cache_key_builder_version,
                    "normalization_validator_fingerprint": (
                        cache_identity.normalization_validator_fingerprint
                    ),
                },
            },
        )
        _write_success_cache(
            path=routed.deepseek_routing_cache_dir
            / f"{cache_identity.cache_key}.json",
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
        checkpoint["new_completed_execution_units"][unit_id] = {
            "status": envelope["status"],
            "dependency_hash": unit["dependency_hash"],
            "canonical_request_sha256": (
                cache_identity.canonical_request_sha256
            ),
            "cache_key": cache_identity.cache_key,
            "cache_identity_source": cache_identity.source,
            "response_sha256": _canonical_json_hash(
                response.model_dump(mode="json")
            ),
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
        }
        if envelope["note_overflow"]:
            checkpoint["note_salvage_count"] += 1
        checkpoint["raw_capture_count"] = (
            2 + len(checkpoint["new_completed_execution_units"])
        )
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
                    "raw_content_sha256": capture["raw_content_sha256"],
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cumulative_usage": checkpoint["cumulative_usage"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if len(checkpoint["new_completed_execution_units"]) != 27:
        raise V3ExecutionError("legacy-cache resume did not complete 27 units")
    return {
        "status": "all_r2_execution_units_completed",
        "checkpoint": checkpoint,
    }


def _effective_checkpoint(stage3a_dir: Path, checkpoint: dict[str, Any]) -> Path:
    path = stage3a_dir / EFFECTIVE_CHECKPOINT_FILENAME
    completed = {
        **checkpoint["reused_completed_execution_units"],
        **checkpoint["new_completed_execution_units"],
    }
    payload = {
        "version": "stage3a-r2-legacy-cache-effective-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed_execution_units": completed,
        "failed_execution_units": {},
        "legacy_resume_checkpoint_sha256": _sha256_file(
            stage3a_dir / CHECKPOINT_FILENAME
        ),
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": checkpoint["cumulative_usage"],
    }
    _atomic_write_json(path, payload)
    return path


def execute_legacy_cache_resume(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("legacy cache approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    proposal, preflight, resolved = _preflight(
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
            "provider_calls": 0,
            "network_preflight": network,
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
        resolved=resolved,
    )
    if execution["status"] != "all_r2_execution_units_completed":
        return execution
    reducer, _ = _materialize_output_reducers(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
    )
    effective = _effective_checkpoint(stage3a_dir, execution["checkpoint"])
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
            "usage_delta": execution["checkpoint"]["usage_delta"],
            "cumulative_usage": execution["checkpoint"]["cumulative_usage"],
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
    report = {
        **finalization,
        "document_id": document_id,
        "legacy_sidecar_sha256": _sha256_file(stage3a_dir / SIDECAR_FILENAME),
        "legacy_cache_identity_count": 23,
        "existing_success_cache_collision": False,
        "remaining_execution_statuses": checkpoint[
            "new_completed_execution_units"
        ],
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": checkpoint["cumulative_usage"],
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "raw_capture_coverage": {
            "captured": checkpoint["raw_capture_count"],
            "provider_execution_units": 29,
            "coverage_ratio": checkpoint["raw_capture_count"] / 29,
        },
        "note_salvage_count": checkpoint["note_salvage_count"],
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


def finalize_completed_legacy_resume(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    """Finish reducers/artifacts after all 29 provider units are already saved."""

    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("legacy cache approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    if _ledger_usage(stage4_dir / "billable_budget_ledger.json") != COMPLETION_USAGE:
        raise V3ExecutionError("finalize-only ledger baseline changed")
    if _sha256_file(stage3a_dir / PROPOSAL_R2_FILENAME) != EXPECTED_HASHES[
        "active_r2_proposal_sha256"
    ]:
        raise V3ExecutionError("finalize-only R2 proposal hash changed")
    if _sha256_file(
        stage3a_dir / "stage3a_audit_input_snapshot.jsonl"
    ) != EXPECTED_HASHES["immutable_snapshot_sha256"]:
        raise V3ExecutionError("finalize-only immutable snapshot changed")
    proposal = _read_json(stage3a_dir / PROPOSAL_R2_FILENAME)
    if (
        proposal.get("canonical_request_set_sha256")
        != EXPECTED_HASHES["canonical_request_set_sha256"]
        or _canonical_json_hash(proposal.get("remaining_execution_unit_ids"))
        != EXPECTED_HASHES["execution_id_set_sha256"]
    ):
        raise V3ExecutionError("finalize-only frozen request set changed")
    checkpoint = _read_json(stage3a_dir / CHECKPOINT_FILENAME)
    if (
        len(checkpoint.get("reused_completed_execution_units") or {}) != 2
        or len(checkpoint.get("new_completed_execution_units") or {}) != 27
        or checkpoint.get("cumulative_usage") != COMPLETION_USAGE
        or int((checkpoint.get("transport_retry_pool") or {}).get("used") or 0)
        != 0
    ):
        raise V3ExecutionError("completed legacy-cache checkpoint changed")
    sidecar = _read_json(stage3a_dir / SIDECAR_FILENAME)
    units = {
        str(row["audit_unit_id"]): row for row in proposal["execution_units"]
    }
    payloads = proposal["execution_payloads"]
    sidecar_rows = {
        str(row["execution_unit_id"]): row
        for row in sidecar.get("cache_identities") or []
    }
    if len(sidecar_rows) != 23:
        raise V3ExecutionError("finalize-only legacy sidecar membership changed")
    cache_identities: dict[str, tuple[str, str]] = {}
    for unit_id, unit in units.items():
        contract = unit["request_contract"]
        if contract.get("cache_key") is not None:
            cache_key = str(contract["cache_key"])
        else:
            row = sidecar_rows.get(unit_id)
            if (
                row is None
                or row.get("canonical_request_sha256")
                != contract["canonical_request_sha256"]
                or row.get("dependency_hash") != unit["dependency_hash"]
            ):
                raise V3ExecutionError(
                    f"{unit_id}: finalize-only sidecar identity changed"
                )
            cache_key = str(row["derived_cache_key"])
        cache_identities[unit_id] = (
            str(contract["canonical_request_sha256"]),
            cache_key,
        )
    if len({value[1] for value in cache_identities.values()}) != 29:
        raise V3ExecutionError("finalize-only cache identity collision")
    results = _read_json(stage3a_dir / RESULTS_R2_FILENAME)
    rows = results.get("audit_results") or {}
    if set(rows) != set(proposal["remaining_execution_unit_ids"]):
        raise V3ExecutionError("completed R2 result membership changed")
    raw_capture_count = 0
    for unit_id, saved in rows.items():
        response = CompletenessAuditResponse.model_validate(saved["response"])
        _validate_output_response(
            response=response,
            unit=units[unit_id],
            payload=payloads[unit_id],
        )
        capture = saved.get("raw_capture") or {}
        raw = load_verified_raw_capture(Path(capture["artifact_path"]))
        request_sha, cache_key = cache_identities[unit_id]
        if (
            capture.get("raw_content_sha256") != raw.get("raw_content_sha256")
            or saved.get("canonical_request_sha256")
            != request_sha
            or raw.get("canonical_request_sha256") != request_sha
            or raw.get("cache_key") != cache_key
        ):
            raise V3ExecutionError(f"{unit_id}: completed result changed")
        raw_capture_count += 1
    if raw_capture_count != 29:
        raise V3ExecutionError("raw capture coverage is not 29/29")
    reducer, _ = _materialize_output_reducers(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
    )
    effective = _effective_checkpoint(stage3a_dir, checkpoint)
    combined = _combined_checkpoint(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
        r2_checkpoint_path=effective,
    )
    final_reducer = _read_json(stage3a_dir / ADJUDICATED_REDUCER_FILENAME)
    if (
        final_reducer.get("parent_count") != 28
        or final_reducer.get("split_parent_count") != 2
        or final_reducer.get("ambiguities")
        or final_reducer.get("provider_calls") != 0
    ):
        raise V3ExecutionError("existing adjudicated reducer changed")
    merge_proposal = None
    if merge_proposal is not None:
        report = {
            "status": "merge_repair_wave_requires_approval",
            "document_id": document_id,
            "provider_calls": 0,
            "cumulative_usage": COMPLETION_USAGE,
            "merge_proposal_path": merge_proposal.as_posix(),
            "downstream_started": False,
        }
        _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
        return report
    repair_waves = [
        path
        for path in sorted(
            stage3a_dir.glob("stage3a_completeness_audit_v3_repair_wave_*.json")
        )
        if (
            (payload := _read_json(path)).get("status")
            == "awaiting_explicit_budget_approval"
            and payload.get("parent_proposal_sha256")
            == "47819abc2b48bd47ca8c3fda355983e44cde9cbd05c1809a0bb90d698b055741"
        )
    ]
    if repair_waves:
        repair_path = repair_waves[-1]
        repair_payload = _read_json(repair_path)
        report = {
            "status": "provider_repair_wave_requires_approval",
            "document_id": document_id,
            "provider_calls": 0,
            "execution_provider_calls": 27,
            "execution_input_tokens": 663_868,
            "execution_output_tokens": 46_482,
            "cumulative_usage": COMPLETION_USAGE,
            "legacy_sidecar_sha256": _sha256_file(
                stage3a_dir / SIDECAR_FILENAME
            ),
            "legacy_cache_identity_count": 23,
            "raw_capture_coverage": {
                "captured": raw_capture_count,
                "provider_execution_units": 29,
                "coverage_ratio": 1.0,
            },
            "transport_retry_pool": checkpoint["transport_retry_pool"],
            "note_salvage_count": checkpoint["note_salvage_count"],
            "output_reducer": reducer,
            "final_reducer": final_reducer,
            "combined_checkpoint": combined,
            "repair_wave_path": repair_path.as_posix(),
            "repair_wave_sha256": _sha256_file(repair_path),
            "repair_count": len(repair_payload.get("proposed_repairs") or []),
            "stage3a_finalized": False,
            "stage3a_status": "failed",
            "resume_proof": None,
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
            "new_provider_repair_wave": True,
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
    report = {
        **finalization,
        "document_id": document_id,
        "provider_calls": 0,
        "execution_provider_calls": 27,
        "execution_input_tokens": 663_868,
        "execution_output_tokens": 46_482,
        "cumulative_usage": COMPLETION_USAGE,
        "legacy_sidecar_sha256": _sha256_file(stage3a_dir / SIDECAR_FILENAME),
        "legacy_cache_identity_count": 23,
        "raw_capture_coverage": {
            "captured": raw_capture_count,
            "provider_execution_units": 29,
            "coverage_ratio": 1.0,
        },
        "transport_retry_pool": checkpoint["transport_retry_pool"],
        "note_salvage_count": checkpoint["note_salvage_count"],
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
    parser.add_argument("--finalize-only", action="store_true")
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
            "error": "run.lock exists before legacy-cache resume",
        }
    else:
        try:
            with RunLock(lock_path, "stage3a-r2-legacy-cache-resume-v1"):
                if args.finalize_only:
                    report = finalize_completed_legacy_resume(
                        settings=settings,
                        document_id=args.document_id,
                    )
                else:
                    report = execute_legacy_cache_resume(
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
        "provider_repair_wave_requires_approval",
        "stage3a_completed",
    } else 1


if __name__ == "__main__":
    raise SystemExit(_main())
