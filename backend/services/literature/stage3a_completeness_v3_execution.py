"""Strict execution of one approved Stage 3A local-projection-v3 wave."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CandidateValidationStatus,
    CompletenessAuditResponse,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    request_token_contract,
)
from backend.llm.routing.models import (
    RiskLevel,
    TaskComplexity,
    TaskContext,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3 import (
    PLAN_VERSION,
    PROPOSAL_FILENAME,
    REUSE_VALIDATION_FILENAME,
    SNAPSHOT_FILENAME,
    _validate_saved_result,
    build_immutable_snapshot,
    record_audit_result,
    write_repair_wave_proposal,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_AUDIT_POLICY_VERSION,
    COMPLETENESS_PROMPT_VERSION,
    Stage3APipelineService,
    _atomic_write_json,
    _build_validation_context,
    _canonical_json_hash,
    _dedupe_and_conflict,
    _load_prompt,
    _load_stage2_artifacts,
    _projection_whitelist,
    _validate_completeness_response_projection,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage4b1_pipeline import (
    Stage4B1PipelineService,
)

APPROVAL_FILENAME = "budget_approval_stage3a_local_projection_v3.json"
APPROVAL_VERSION = "stage3a-local-projection-v3-execution-v1"
EXECUTION_CHECKPOINT_FILENAME = "stage3a_completeness_audit_v3_execution_checkpoint.json"
EXECUTION_PREFLIGHT_FILENAME = "stage3a_completeness_audit_v3_execution_preflight.json"
EXECUTION_REPORT_FILENAME = "stage3a_completeness_audit_v3_execution_report.json"
V3_PROGRESS_VERSION = "stage3a-completeness-progress-v3"


class V3ExecutionError(ValueError):
    """The approved V3 execution failed closed."""


class _NoCallProvider:
    """Provider sentinel for preflight and Python-only finalization."""

    last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(self, *_args: Any, **_kwargs: Any) -> str:
        raise V3ExecutionError("provider call prohibited in zero-call phase")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise V3ExecutionError(f"write-once execution artifact changed: {path.name}")
        return
    _atomic_write_bytes(path, data)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise V3ExecutionError(f"invalid JSON artifact: {path}") from exc
    if not isinstance(payload, dict):
        raise V3ExecutionError(f"JSON artifact must be an object: {path}")
    return payload


def _dependency_set_sha256(proposal: dict[str, Any]) -> str:
    rows = [
        {
            "audit_unit_id": row["audit_unit_id"],
            "dependency_hash": row["dependency_hash"],
        }
        for row in proposal.get("units") or []
    ]
    return hashlib.sha256(
        json.dumps(
            rows,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _ledger_usage(path: Path) -> dict[str, int]:
    payload = _read_json(path)
    return {
        key: int(payload.get(key) or 0)
        for key in (
            "provider_calls",
            "input_tokens",
            "output_tokens",
            "cache_hits",
        )
    }


def _persist_cumulative_ledger(
    *,
    path: Path,
    baseline: dict[str, int],
    delta: dict[str, int],
) -> dict[str, int]:
    payload = {
        "provider_calls": baseline["provider_calls"] + delta["billable_calls"],
        "input_tokens": baseline["input_tokens"] + delta["input_tokens"],
        "output_tokens": baseline["output_tokens"] + delta["output_tokens"],
        "cache_hits": baseline["cache_hits"],
    }
    _atomic_write_json(path, payload)
    return payload


def _task_context(
    *,
    document_id: str,
    unit: dict[str, Any],
) -> TaskContext:
    reasons = set(unit.get("reasons") or [])
    route_class = str(unit["route_class"])
    return TaskContext(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        complexity=(TaskComplexity.SIMPLE if route_class == "clear" else TaskComplexity.COMPLEX),
        document_id=document_id,
        input_token_estimate=int(unit.get("estimated_input_tokens") or 1),
        has_cross_page_context=route_class != "clear",
        has_cross_table_context="table_header_ambiguous" in reasons,
        has_multiple_candidate_links=("measurement_dependency_ambiguous" in reasons),
        has_conflicting_values=False,
        risk_level=(RiskLevel.LOW if route_class == "clear" else RiskLevel.MEDIUM),
        metadata={
            "recovery_branch": ("approved_completeness_v3_frozen_wave"),
            "audit_route_class": route_class,
            "audit_reasons": sorted(reasons),
            "strict_no_recovery": True,
        },
    )


def _route_summary(decision: Any) -> dict[str, Any]:
    return {
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_retries": decision.max_retries,
        "max_output_tokens": decision.max_output_tokens,
        "routing_policy_version": decision.routing_policy_version,
    }


def _messages(
    *,
    settings: Settings,
    payload: dict[str, Any],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": _load_prompt(settings.project_root, "completeness_audit"),
        },
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def _canonical_request_hash(
    *,
    executor: Any,
    context: TaskContext,
    messages: list[dict[str, str]],
) -> str:
    decision = executor.router.route(context)
    structured = _with_response_schema(messages, CompletenessAuditResponse)
    return _payload_hash(build_provider_request(decision, structured))


def build_completeness_execution_request_contract(
    *,
    settings: Settings,
    executor: Any,
    document_id: str,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and measure exactly the request that RoutedExecutor will send."""

    context = _task_context(document_id=document_id, unit=unit)
    decision = executor.router.route(context)
    messages = _messages(settings=settings, payload=payload)
    structured = _with_response_schema(
        messages,
        CompletenessAuditResponse,
    )
    request = build_provider_request(decision, structured)
    token_contract = request_token_contract(decision, request)
    prompt_text = _load_prompt(
        settings.project_root,
        "completeness_audit",
    )
    schema_payload = CompletenessAuditResponse.model_json_schema()
    route_payload = _route_summary(decision)
    contract = {
        "canonical_request_sha256": _payload_hash(request),
        **token_contract,
        "prompt_version": COMPLETENESS_PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "schema_sha256": _canonical_json_hash(schema_payload),
        "routing_policy_version": decision.routing_policy_version,
        "route_fingerprint_sha256": _canonical_json_hash(route_payload),
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "dependency_hash": unit["dependency_hash"],
        "route_class": unit["route_class"],
    }
    return contract, request


def _validate_route(
    *,
    executor: Any,
    context: TaskContext,
    unit: dict[str, Any],
) -> dict[str, Any]:
    decision = executor.router.route(context)
    actual = _route_summary(decision)
    expected = dict(unit.get("route_contract") or {})
    for key in (
        "model_name",
        "model_tier",
        "thinking_mode",
        "reasoning_effort",
    ):
        if actual.get(key) != expected.get(key):
            raise V3ExecutionError(f"{unit['audit_unit_id']}: route mismatch {key}")
    if actual["max_retries"] != 0:
        raise V3ExecutionError(f"{unit['audit_unit_id']}: retries must be zero")
    if actual["model_tier"] == "pro" and (actual["reasoning_effort"] != "medium"):
        raise V3ExecutionError(f"{unit['audit_unit_id']}: Pro route must be medium")
    return actual


def _validate_approval(
    *,
    approval: dict[str, Any],
    proposal: dict[str, Any],
    stage3a_dir: Path,
    output_dir: Path,
) -> None:
    expected = {
        "document_id": "THS-EF260825E03E",
        "approval_status": "approved",
        "budget_version": APPROVAL_VERSION,
        "approved_phase": "stage3a_completeness_v3_only",
        "plan_version": PLAN_VERSION,
    }
    if any(approval.get(key) != value for key, value in expected.items()):
        raise V3ExecutionError("V3 approval identity mismatch")
    hashes = {
        "proposal_sha256": stage3a_dir / PROPOSAL_FILENAME,
        "immutable_snapshot_sha256": stage3a_dir / SNAPSHOT_FILENAME,
        "reuse_validation_sha256": (stage3a_dir / REUSE_VALIDATION_FILENAME),
        "ledger_sha256": output_dir / "billable_budget_ledger.json",
        "routing_log_sha256": stage3a_dir.parent / "routing_usage.csv",
        "audit_progress_sha256": (stage3a_dir / "stage3a_completeness_audit_progress.json"),
    }
    for field, path in hashes.items():
        if not path.is_file() or approval.get(field) != _sha256_file(path):
            raise V3ExecutionError(f"approval hash mismatch: {field}")
    if approval.get("dependency_set_sha256") != _dependency_set_sha256(proposal):
        raise V3ExecutionError("dependency-set SHA mismatch")
    current = approval.get("current_spent_at_approval") or {}
    if {
        "provider_calls": int(current.get("provider_calls") or 0),
        "input_tokens": int(current.get("input_tokens") or 0),
        "output_tokens": int(current.get("output_tokens") or 0),
    } != {
        "provider_calls": 386,
        "input_tokens": 5_672_879,
        "output_tokens": 1_678_051,
    }:
        raise V3ExecutionError("approval baseline usage mismatch")
    caps = approval.get("approved_cumulative_cap") or {}
    if {
        "provider_calls": int(caps.get("provider_calls") or 0),
        "input_tokens": int(caps.get("input_tokens") or 0),
        "output_tokens": int(caps.get("output_tokens") or 0),
    } != {
        "provider_calls": 437,
        "input_tokens": 6_550_000,
        "output_tokens": 2_150_000,
    }:
        raise V3ExecutionError("approval cumulative caps mismatch")
    remaining_ids = list(proposal.get("remaining_provider_unit_ids") or [])
    if remaining_ids != list(approval.get("approved_provider_unit_ids") or []):
        raise V3ExecutionError("approved provider unit order mismatch")
    if len(remaining_ids) != 51:
        raise V3ExecutionError("approved provider unit count must be 51")


def _preflight(
    *,
    settings: Settings,
    approval: dict[str, Any],
    proposal: dict[str, Any],
    snapshot_rows: list[dict[str, Any]],
    stage3a_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    routed_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": stage3a_dir.parent / "cache",
            "deepseek_routing_usage_path": (stage3a_dir.parent / "routing_usage.csv"),
        }
    )
    policy = load_routing_policy(routed_settings)

    executor = create_routed_executor(routed_settings, provider=_NoCallProvider())
    payloads = {str(row["audit_unit_id"]): row for row in snapshot_rows}
    units = {str(row["audit_unit_id"]): row for row in proposal.get("units") or []}
    allowed = list(approval["approved_provider_unit_ids"])
    request_rows: list[dict[str, Any]] = []
    route_counts: dict[str, int] = {}
    for unit_id in allowed:
        unit = units.get(unit_id)
        payload = payloads.get(unit_id)
        if unit is None or payload is None:
            raise V3ExecutionError(f"approved unit missing from proposal/snapshot: {unit_id}")
        if _canonical_json_hash(payload) != unit["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: frozen dependency hash changed")
        context = _task_context(
            document_id=str(approval["document_id"]),
            unit=unit,
        )
        route = _validate_route(executor=executor, context=context, unit=unit)
        route_key = (
            f"{route['model_tier']}/{route['thinking_mode']}/{route['reasoning_effort'] or 'none'}"
        )
        route_counts[route_key] = route_counts.get(route_key, 0) + 1
        messages = _messages(settings=settings, payload=payload)
        request_rows.append(
            {
                "audit_unit_id": unit_id,
                "dependency_hash": unit["dependency_hash"],
                "canonical_request_hash": _canonical_request_hash(
                    executor=executor,
                    context=context,
                    messages=messages,
                ),
                "route": route,
                "projection_whitelist": _projection_whitelist(payload),
            }
        )
    if route_counts != {
        "flash/disabled/none": 4,
        "pro/enabled/medium": 47,
    }:
        raise V3ExecutionError(f"approved route distribution changed: {route_counts}")
    reuse = _read_json(stage3a_dir / REUSE_VALIDATION_FILENAME)
    reusable = [row for row in reuse.get("units") or [] if row.get("status") == "reusable"]
    if len(reusable) != 4:
        raise V3ExecutionError("exactly four migrated results required")
    progress = _read_json(stage3a_dir / "stage3a_completeness_audit_progress.json")
    saved_units = progress.get("completed_units") or {}
    payload_map = payloads
    for row in reusable:
        unit_id = str(row["audit_unit_id"])
        saved = saved_units.get(unit_id) or {}
        payload = payload_map[unit_id]
        migration = _validate_saved_result(
            saved=saved,
            payload=payload,
            route_class=str(units[unit_id]["route_class"]),
            routing_policy=policy,
        )
        if migration.get("status") != "reusable":
            raise V3ExecutionError(
                f"{unit_id}: migrated result is no longer reusable: "
                + ",".join(migration.get("reasons") or [])
            )
        if (
            saved.get("dependency_hash") != row.get("source_request_hash")
            or _canonical_json_hash(payload) != row.get("migrated_request_hash")
            or _canonical_json_hash(saved.get("response")) != row.get("migrated_response_hash")
            or migration.get("source_request_hash") != row.get("source_request_hash")
            or migration.get("migrated_request_hash") != row.get("migrated_request_hash")
            or migration.get("migrated_response_hash") != row.get("migrated_response_hash")
        ):
            raise V3ExecutionError(f"{unit_id}: migrated result canonical hash mismatch")
        response = CompletenessAuditResponse.model_validate(saved.get("response"))
        _validate_completeness_response_projection(response, payload=payload)
        route_contract = units[unit_id].get("route_contract") or {}
        for saved_key, expected_key in (
            ("model_name", "model_name"),
            ("thinking_mode", "thinking_mode"),
            ("reasoning_effort", "reasoning_effort"),
        ):
            if saved.get(saved_key) != route_contract.get(expected_key):
                raise V3ExecutionError(f"{unit_id}: migrated route contract mismatch")
    return {
        "version": "stage3a-completeness-v3-execution-preflight-v1",
        "document_id": approval["document_id"],
        "approval_sha256": _sha256_file(output_dir / APPROVAL_FILENAME),
        "proposal_sha256": _sha256_file(stage3a_dir / PROPOSAL_FILENAME),
        "snapshot_sha256": _sha256_file(stage3a_dir / SNAPSHOT_FILENAME),
        "dependency_set_sha256": _dependency_set_sha256(proposal),
        "canonical_request_set_sha256": _canonical_json_hash(request_rows),
        "approved_provider_unit_count": len(request_rows),
        "route_distribution": route_counts,
        "reusable_result_count": len(reusable),
        "provider_calls": 0,
        "routing_policy_version": policy.version,
        "units": request_rows,
    }


def _initial_checkpoint(
    *,
    approval: dict[str, Any],
    preflight: dict[str, Any],
) -> dict[str, Any]:
    return {
        "version": "stage3a-completeness-v3-execution-checkpoint-v1",
        "document_id": approval["document_id"],
        "approval_sha256": preflight["approval_sha256"],
        "proposal_sha256": preflight["proposal_sha256"],
        "snapshot_sha256": preflight["snapshot_sha256"],
        "canonical_request_set_sha256": preflight["canonical_request_set_sha256"],
        "completed_units": {},
        "failed_units": {},
        "usage_delta": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "provider_calls": 0,
    }


def _materialize_migrated_results(
    *,
    stage3a_dir: Path,
    proposal: dict[str, Any],
    checkpoint: dict[str, Any],
) -> None:
    reuse = _read_json(stage3a_dir / REUSE_VALIDATION_FILENAME)
    progress = _read_json(stage3a_dir / "stage3a_completeness_audit_progress.json")
    saved_units = progress.get("completed_units") or {}
    units = {str(row["audit_unit_id"]): row for row in proposal.get("units") or []}
    for row in reuse.get("units") or []:
        if row.get("status") != "reusable":
            continue
        unit_id = str(row["audit_unit_id"])
        saved = saved_units[unit_id]
        response = saved["response"]
        record_audit_result(
            output_dir=stage3a_dir,
            snapshot_sha256=str(proposal["snapshot_sha256"]),
            audit_unit_id=unit_id,
            dependency_hash=str(units[unit_id]["dependency_hash"]),
            response=response,
        )
        checkpoint["completed_units"][unit_id] = {
            "status": "migrated_v1",
            "dependency_hash": units[unit_id]["dependency_hash"],
            "response_sha256": _canonical_json_hash(response),
            "provider_attempts": 0,
            "route_contract": units[unit_id]["route_contract"],
        }


def _write_final_progress(
    *,
    stage3a_dir: Path,
    proposal: dict[str, Any],
    checkpoint: dict[str, Any],
    snapshot_rows: list[dict[str, Any]],
) -> None:
    result_payload = _read_json(stage3a_dir / "stage3a_completeness_audit_v3_results.json")
    results = result_payload.get("audit_results") or {}
    checkpoint_completed = checkpoint.get("completed_units") or {}
    payloads = {str(row["audit_unit_id"]): row for row in snapshot_rows}
    completed: dict[str, Any] = {}
    for unit in proposal.get("units") or []:
        unit_id = str(unit["audit_unit_id"])
        if unit["status"] == "python_covered":
            completed[unit_id] = {
                "pack_ids": [unit["context_pack_id"]],
                "status": "python_covered",
                "dependency_hash": unit["dependency_hash"],
                "route_class": "none",
                "record_count": 0,
                "audit_policy_version": (COMPLETENESS_AUDIT_POLICY_VERSION),
            }
            continue
        execution = checkpoint_completed.get(unit_id)
        result = results.get(unit_id)
        if execution is None or result is None:
            raise V3ExecutionError(f"provider result missing at final progress: {unit_id}")
        route = unit["route_contract"]
        response = CompletenessAuditResponse.model_validate(result["response"])
        _validate_completeness_response_projection(response, payload=payloads[unit_id])
        completed[unit_id] = {
            "pack_ids": [unit["context_pack_id"]],
            "status": "provider_completed",
            "dependency_hash": unit["dependency_hash"],
            "payload_hash": unit["dependency_hash"],
            "route_class": unit["route_class"],
            "record_count": len(response.misses),
            "prompt_version": COMPLETENESS_PROMPT_VERSION,
            "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
            "routing_policy_version": "ds-routing-v1.4",
            "audit_policy_version": COMPLETENESS_AUDIT_POLICY_VERSION,
            "model_name": route["model_name"],
            "thinking_mode": route["thinking_mode"],
            "reasoning_effort": route["reasoning_effort"],
            "split_count": 0,
            "response_artifact": ("stage3a_completeness_audit_v3_results.json"),
            "response_sha256": result["response_sha256"],
            "projection_whitelist": _projection_whitelist(payloads[unit_id]),
            "cache_migration": (
                {
                    "from_audit_policy_version": "local-projection-v1",
                    "response_revalidated": True,
                }
                if execution["status"] == "migrated_v1"
                else None
            ),
        }
    progress = {
        "version": V3_PROGRESS_VERSION,
        "document_id": proposal["document_id"],
        "snapshot_sha256": proposal["snapshot_sha256"],
        "planned_units": 155,
        "python_covered_units": 100,
        "provider_required_units": 55,
        "completed_unit_count": len(completed),
        "completed_units": completed,
    }
    if len(completed) != 155:
        raise V3ExecutionError("final V3 progress must contain 155 units")
    _atomic_write_json(
        stage3a_dir / "stage3a_completeness_audit_progress.json",
        progress,
    )


def _repair_wave_if_needed(
    *,
    settings: Settings,
    document_id: str,
    stage3a_dir: Path,
    proposal: dict[str, Any],
) -> Path | None:
    stage2_dir = settings.literature_v2_stage2_root / "real" / document_id
    artifacts = _load_stage2_artifacts(stage2_dir)
    ctx = _build_validation_context(document_id, artifacts)
    batch_progress = _read_json(stage3a_dir / "stage3a_batch_progress.json")
    state = Stage3APipelineService(settings)
    from backend.services.literature.stage3a_completeness_v3 import (
        _hydrate_checkpoint_only,
    )

    hydrated, _ = _hydrate_checkpoint_only(
        service=state,
        progress=batch_progress,
        document_id=document_id,
        ctx=ctx,
    )
    candidates = _dedupe_and_conflict(hydrated.candidates, hydrated.issues, document_id)
    dispositioned = {
        evidence_id
        for candidate in candidates
        if candidate.validation_status
        in {
            CandidateValidationStatus.VALIDATED,
            CandidateValidationStatus.UNMAPPED,
            CandidateValidationStatus.DROPPED,
            CandidateValidationStatus.QUARANTINED,
            CandidateValidationStatus.CONFLICT,
            CandidateValidationStatus.DUPLICATE,
        }
        for evidence_id in candidate.evidence_ids
    }
    results = (
        _read_json(stage3a_dir / "stage3a_completeness_audit_v3_results.json").get("audit_results")
        or {}
    )
    missing: dict[str, set[str]] = {}
    for result in results.values():
        response = CompletenessAuditResponse.model_validate(result["response"])
        for miss in response.misses:
            for evidence_id in miss.evidence_ids:
                if evidence_id in ctx.evidence and evidence_id not in dispositioned:
                    missing.setdefault(evidence_id, set()).add(miss.context_pack_id or "")
    if not missing:
        return None
    return write_repair_wave_proposal(
        output_dir=stage3a_dir,
        parent_proposal_sha256=_sha256_file(stage3a_dir / PROPOSAL_FILENAME),
        proposed_repairs=[
            {
                "evidence_id": evidence_id,
                "context_pack_ids": sorted(pack_id for pack_id in pack_ids if pack_id),
                "reason": "validated_completeness_miss",
            }
            for evidence_id, pack_ids in sorted(missing.items())
        ],
    )


def execute_approved_v3(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    if document_id != "THS-EF260825E03E":
        raise V3ExecutionError("V3 approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    output_dir = (
        settings.project_root / "data/real_data/literature/10_stage4b1/documents/real" / document_id
    )
    approval_path = output_dir / APPROVAL_FILENAME
    proposal_path = stage3a_dir / PROPOSAL_FILENAME
    approval = _read_json(approval_path)
    proposal = _read_json(proposal_path)
    _validate_approval(
        approval=approval,
        proposal=proposal,
        stage3a_dir=stage3a_dir,
        output_dir=output_dir,
    )
    snapshot, _, _, _ = build_immutable_snapshot(
        settings=settings,
        document_id=document_id,
        mode="real",
    )
    if snapshot.sha256 != approval["immutable_snapshot_sha256"]:
        raise V3ExecutionError("recomputed snapshot SHA mismatch")
    snapshot_rows = snapshot.rows()
    preflight = _preflight(
        settings=settings,
        approval=approval,
        proposal=proposal,
        snapshot_rows=snapshot_rows,
        stage3a_dir=stage3a_dir,
        output_dir=output_dir,
    )
    _write_once(
        stage3a_dir / EXECUTION_PREFLIGHT_FILENAME,
        preflight,
    )
    checkpoint_path = stage3a_dir / EXECUTION_CHECKPOINT_FILENAME
    if checkpoint_path.is_file():
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("failed_units"):
            raise V3ExecutionError("a prior provider attempt failed; new approval required")
        for key in (
            "approval_sha256",
            "proposal_sha256",
            "snapshot_sha256",
            "canonical_request_set_sha256",
        ):
            if checkpoint.get(key) != preflight.get(key):
                raise V3ExecutionError(f"execution checkpoint mismatch: {key}")
    else:
        checkpoint = _initial_checkpoint(approval=approval, preflight=preflight)
        _materialize_migrated_results(
            stage3a_dir=stage3a_dir,
            proposal=proposal,
            checkpoint=checkpoint,
        )
        _atomic_write_json(checkpoint_path, checkpoint)
    baseline = {
        **{key: int(value) for key, value in (approval["current_spent_at_approval"]).items()},
        "cache_hits": int(approval["current_spent_at_approval"].get("cache_hits", 170)),
    }
    usage_delta = checkpoint.get("usage_delta") or {}
    current_ledger = _ledger_usage(output_dir / "billable_budget_ledger.json")
    expected_ledger = {
        "provider_calls": baseline["provider_calls"] + int(usage_delta.get("billable_calls") or 0),
        "input_tokens": baseline["input_tokens"] + int(usage_delta.get("input_tokens") or 0),
        "output_tokens": baseline["output_tokens"] + int(usage_delta.get("output_tokens") or 0),
        "cache_hits": baseline["cache_hits"],
    }
    if current_ledger != expected_ledger:
        raise V3ExecutionError("cumulative ledger/checkpoint mismatch")
    caps = approval["approved_cumulative_cap"]
    remaining_budget = RealAPIBudget(
        max_billable_calls=int(caps["provider_calls"]) - baseline["provider_calls"],
        max_input_tokens=int(caps["input_tokens"]) - baseline["input_tokens"],
        max_output_tokens=int(caps["output_tokens"]) - baseline["output_tokens"],
    )
    routed_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": stage3a_dir.parent / "cache",
            "deepseek_routing_usage_path": (stage3a_dir.parent / "routing_usage.csv"),
        }
    )
    provider = BudgetedRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        remaining_budget,
    )
    provider.billable_calls = int(usage_delta.get("billable_calls") or 0)
    provider.input_tokens = int(usage_delta.get("input_tokens") or 0)
    provider.output_tokens = int(usage_delta.get("output_tokens") or 0)
    executor = create_routed_executor(routed_settings, provider=provider)
    payloads = {str(row["audit_unit_id"]): row for row in snapshot_rows}
    units = {str(row["audit_unit_id"]): row for row in proposal.get("units") or []}
    preflight_units = {str(row["audit_unit_id"]): row for row in preflight.get("units") or []}
    allowed = list(approval["approved_provider_unit_ids"])
    for index, unit_id in enumerate(allowed, start=1):
        if unit_id in checkpoint["completed_units"]:
            continue
        unit = units[unit_id]
        payload = payloads[unit_id]
        if _canonical_json_hash(payload) != unit["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: dependency changed before call")
        context = _task_context(document_id=document_id, unit=unit)
        route = _validate_route(executor=executor, context=context, unit=unit)
        messages = _messages(settings=settings, payload=payload)
        request_hash = _canonical_request_hash(
            executor=executor,
            context=context,
            messages=messages,
        )
        if request_hash != preflight_units[unit_id]["canonical_request_hash"]:
            raise V3ExecutionError(f"{unit_id}: canonical request changed before call")

        def validate_response(
            response: CompletenessAuditResponse,
            *,
            frozen_payload: dict[str, Any] = payload,
        ) -> None:
            _validate_completeness_response_projection(response, payload=frozen_payload)

        usage_before = provider.snapshot()
        try:
            result = executor.execute(
                context=context,
                messages=messages,
                response_model=CompletenessAuditResponse,
                prompt_version=COMPLETENESS_PROMPT_VERSION,
                schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                allow_model_fallback=False,
                bypass_cache=True,
                parsed_result_validator=validate_response,
            )
            if result.cache_hit:
                raise V3ExecutionError(f"{unit_id}: remaining unit cannot be a cache hit")
            if result.retry_count or result.fallback_used:
                raise V3ExecutionError(f"{unit_id}: retry/fallback prohibited")
            response = result.parsed_result
            if response is None:
                raise V3ExecutionError(f"{unit_id}: parsed response missing")
            record_audit_result(
                output_dir=stage3a_dir,
                snapshot_sha256=str(proposal["snapshot_sha256"]),
                audit_unit_id=unit_id,
                dependency_hash=str(unit["dependency_hash"]),
                response=response.model_dump(mode="json"),
            )
            checkpoint["completed_units"][unit_id] = {
                "status": "provider_completed",
                "dependency_hash": unit["dependency_hash"],
                "canonical_request_hash": request_hash,
                "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
                "provider_attempts": 1,
                "route_contract": route,
                "input_tokens": result.input_tokens or 0,
                "output_tokens": result.output_tokens or 0,
                "cache_hit": False,
                "retry_count": result.retry_count,
                "split_count": 0,
            }
        except Exception as exc:
            snapshot_usage = provider.snapshot()
            attempts = snapshot_usage["billable_calls"] - usage_before["billable_calls"]
            checkpoint["failed_units"][unit_id] = {
                "status": ("provider_failed" if attempts else "pre_provider_failed"),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "provider_attempts": attempts,
            }
            checkpoint["usage_delta"] = snapshot_usage
            checkpoint["provider_calls"] = snapshot_usage["billable_calls"]
            cumulative = _persist_cumulative_ledger(
                path=output_dir / "billable_budget_ledger.json",
                baseline=baseline,
                delta=snapshot_usage,
            )
            checkpoint["cumulative_usage"] = cumulative
            _atomic_write_json(checkpoint_path, checkpoint)
            report = {
                "status": "provider_failed_closed",
                "document_id": document_id,
                "failed_unit": unit_id,
                "completed_provider_units": sum(
                    1
                    for row in checkpoint["completed_units"].values()
                    if row["status"] == "provider_completed"
                ),
                "usage_delta": snapshot_usage,
                "cumulative_usage": cumulative,
                "provider_calls": snapshot_usage["billable_calls"],
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _atomic_write_json(output_dir / EXECUTION_REPORT_FILENAME, report)
            return report
        snapshot_usage = provider.snapshot()
        checkpoint["usage_delta"] = snapshot_usage
        checkpoint["provider_calls"] = snapshot_usage["billable_calls"]
        cumulative = _persist_cumulative_ledger(
            path=output_dir / "billable_budget_ledger.json",
            baseline=baseline,
            delta=snapshot_usage,
        )
        checkpoint["cumulative_usage"] = cumulative
        checkpoint["routing_log_sha256"] = _sha256_file(stage3a_dir.parent / "routing_usage.csv")
        _atomic_write_json(checkpoint_path, checkpoint)
        print(
            json.dumps(
                {
                    "unit": unit_id,
                    "index": index,
                    "total": len(allowed),
                    "status": "provider_completed",
                    "route": route,
                    "input_tokens": result.input_tokens or 0,
                    "output_tokens": result.output_tokens or 0,
                    "cumulative_usage": cumulative,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    provider_completed = sum(
        1
        for unit_id in allowed
        if (checkpoint["completed_units"].get(unit_id) or {}).get("status") == "provider_completed"
    )
    if provider_completed != 51:
        raise V3ExecutionError(f"expected 51 completed provider units, got {provider_completed}")
    _write_final_progress(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
        checkpoint=checkpoint,
        snapshot_rows=snapshot_rows,
    )
    repair_path = _repair_wave_if_needed(
        settings=settings,
        document_id=document_id,
        stage3a_dir=stage3a_dir,
        proposal=proposal,
    )
    cumulative = _ledger_usage(output_dir / "billable_budget_ledger.json")
    if repair_path is not None:
        report = {
            "status": "repair_wave_requires_approval",
            "document_id": document_id,
            "repair_wave_path": repair_path.as_posix(),
            "provider_calls": checkpoint["usage_delta"]["billable_calls"],
            "usage_delta": checkpoint["usage_delta"],
            "cumulative_usage": cumulative,
            "stage3a_finalized": False,
        }
        _atomic_write_json(output_dir / EXECUTION_REPORT_FILENAME, report)
        return report
    approval_sha = _sha256_file(approval_path)
    final_budget = RealAPIBudget(
        max_billable_calls=1,
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    zero_call_settings = settings.model_copy(
        update={
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": stage3a_dir.parent / "cache",
            "deepseek_routing_usage_path": (stage3a_dir.parent / "routing_usage.csv"),
        }
    )
    stage3a_service = Stage3APipelineService(
        settings,
        executor=create_routed_executor(
            zero_call_settings,
            provider=_NoCallProvider(),
        ),
    )
    final_result = stage3a_service.run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=final_budget,
        budget_approval_hash=approval_sha,
        allow_completeness_repair=False,
        approved_completeness_provider_units=55,
        approved_completeness_plan_sha256=str(approval["proposal_sha256"]),
        approved_remaining_provider_units=0,
        approved_remaining_python_writes=0,
        approved_completeness_plan_path=proposal_path,
        strict_completeness_provider_once=False,
    )
    if final_result.report.status not in {"extracted", "planned"}:
        raise V3ExecutionError(f"Stage 3A finalization failed: {final_result.report.status}")
    validation = validate_stage3a_artifact_set(stage3a_dir)
    if not validation.get("valid"):
        raise V3ExecutionError(
            "Stage 3A artifact validation failed: " + "; ".join(validation.get("issues") or [])
        )
    protected_paths = [
        output_dir / "billable_budget_ledger.json",
        stage3a_dir.parent / "routing_usage.csv",
        stage3a_dir / "stage3a_completeness_audit_progress.json",
        stage3a_dir / "extraction_candidates.jsonl",
        stage3a_dir / "extraction_issues.jsonl",
        stage3a_dir / "extraction_coverage.json",
        stage3a_dir / "usage_report.json",
        stage3a_dir / "stage3a_report.json",
        stage3a_dir / "stage3a_checkpoint.json",
    ]
    before_resume = {path.as_posix(): _sha256_file(path) for path in protected_paths}
    resumed_result = Stage3APipelineService(
        settings,
        executor=create_routed_executor(
            zero_call_settings,
            provider=_NoCallProvider(),
        ),
    ).run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=final_budget,
        budget_approval_hash=approval_sha,
        allow_completeness_repair=False,
        approved_completeness_provider_units=55,
        approved_completeness_plan_sha256=str(approval["proposal_sha256"]),
        approved_remaining_provider_units=0,
        approved_remaining_python_writes=0,
        approved_completeness_plan_path=proposal_path,
        strict_completeness_provider_once=False,
    )
    after_resume = {path.as_posix(): _sha256_file(path) for path in protected_paths}
    resume_proof = {
        "resumed": resumed_result.resumed,
        "new_billable_calls": 0,
        "hashes_unchanged": before_resume == after_resume,
        "before": before_resume,
        "after": after_resume,
    }
    if not resumed_result.resumed or before_resume != after_resume:
        raise V3ExecutionError("Stage 3A idempotent resume failed")
    stage4b1 = Stage4B1PipelineService(settings)
    downstream_plan = stage4b1._downstream_budget_plan(
        document_id=document_id,
        usage_total=cumulative,
        budget=RealAPIBudget(
            max_billable_calls=int(approval["approved_cumulative_cap"]["provider_calls"]),
            max_input_tokens=int(approval["approved_cumulative_cap"]["input_tokens"]),
            max_output_tokens=int(approval["approved_cumulative_cap"]["output_tokens"]),
        ),
        approval_hash=approval_sha,
    )
    _atomic_write_json(
        output_dir / "downstream_budget_plan_v3.json",
        downstream_plan,
    )
    dependency_status = stage4b1._dependency_status(document_id, output_dir)
    report = {
        "status": "stage3a_completed",
        "document_id": document_id,
        "provider_calls": checkpoint["usage_delta"]["billable_calls"],
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": cumulative,
        "stage3a_artifact_validation": validation,
        "resume_proof": resume_proof,
        "repair_wave_path": None,
        "downstream_provider_calls": 0,
        "downstream_budget_plan": downstream_plan,
        "dependency_status": dependency_status,
    }
    _atomic_write_json(output_dir / EXECUTION_REPORT_FILENAME, report)
    return report


def _main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--json-output", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / args.document_id
    )
    run_id = "stage3a-completeness-v3-approved"
    try:
        with RunLock(stage4_dir / "run.lock", run_id):
            if args.preflight_only:
                stage3a_dir = settings.literature_v2_stage3a_root / "real" / args.document_id
                approval = _read_json(stage4_dir / APPROVAL_FILENAME)
                proposal = _read_json(stage3a_dir / PROPOSAL_FILENAME)
                _validate_approval(
                    approval=approval,
                    proposal=proposal,
                    stage3a_dir=stage3a_dir,
                    output_dir=stage4_dir,
                )
                snapshot, _, _, _ = build_immutable_snapshot(
                    settings=settings,
                    document_id=args.document_id,
                    mode="real",
                )
                if snapshot.sha256 != approval["immutable_snapshot_sha256"]:
                    raise V3ExecutionError("recomputed snapshot SHA mismatch")
                report = _preflight(
                    settings=settings,
                    approval=approval,
                    proposal=proposal,
                    snapshot_rows=snapshot.rows(),
                    stage3a_dir=stage3a_dir,
                    output_dir=stage4_dir,
                )
                report["status"] = "preflight_valid"
            else:
                report = execute_approved_v3(
                    settings=settings,
                    document_id=args.document_id,
                )
    except Exception as exc:
        ledger_path = stage4_dir / "billable_budget_ledger.json"
        current_usage = _ledger_usage(ledger_path) if ledger_path.is_file() else {}
        report = {
            "status": "preflight_failed_closed",
            "document_id": args.document_id,
            "provider_calls": max(
                0,
                int(current_usage.get("provider_calls") or 0) - 386,
            ),
            "current_usage": current_usage,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _atomic_write_json(stage4_dir / EXECUTION_REPORT_FILENAME, report)
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"status={report['status']} provider_calls={report.get('provider_calls', 0)}")
    return 0 if report["status"] in {"stage3a_completed", "preflight_valid"} else 1


if __name__ == "__main__":
    raise SystemExit(_main())
