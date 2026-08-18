"""Execute the approved Stage 3A completeness V3 execution-R2 revision1 graph."""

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
    _messages,
    _NoCallProvider,
    _persist_cumulative_ledger,
    _read_json,
    _sha256_file,
    _task_context,
    build_completeness_execution_request_contract,
)
from backend.services.literature.stage3a_execution_feasibility import (
    PARENT_CHILD_FILENAME,
    PROPOSAL_R1_FILENAME,
    reduce_child_results,
)
from backend.services.literature.stage3a_execution_r1_recovery import (
    ADJUDICATION_FILENAME,
    RECOVERY_CHECKPOINT_FILENAME,
    _reconstruct_runtime_r1,
    _reduce_and_materialize_adjudicated,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    R1_CHECKPOINT_FILENAME,
    R1_RESULTS_FILENAME,
    _execution_settings,
    _save_r1_result,
    _validate_existing_27,
)
from backend.services.literature.stage3a_output_exhaustion_r2 import (
    ADJUDICATION_SHA256,
    BASELINE_USAGE,
    CANONICAL_PARENT_RESPONSE_SHA256,
    IMMUTABLE_SNAPSHOT_SHA256,
    OUTPUT_DIAGNOSIS_FILENAME,
    OUTPUT_FEASIBILITY_FILENAME,
    OUTPUT_NOTE_MAX_CHARS,
    OUTPUT_NOTES_MAX_ITEMS,
    OUTPUT_WRAPPER,
    PARENT_CHILD_R2_FILENAME,
    PROPOSAL_R2_FILENAME,
    RECOVERY_PROMPT_VERSION,
    REUSE_R2_FILENAME,
    STABILITY_R2_FILENAME,
    SUPERSEDED_R2_PROPOSAL_SHA256,
    _build_artifacts,
    _canonical_bytes,
    _recovery_request_contract,
    output_parent_completed,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    Stage3APipelineService,
    _atomic_write_json,
    _canonical_json_hash,
    _validate_completeness_response_projection,
    validate_stage3a_artifact_set,
)

DOCUMENT_ID = "THS-EF260825E03E"
APPROVAL_FILENAME = "budget_approval_stage3a_execution_r2_revision1.json"
APPROVAL_VERSION = "stage3a-completeness-v3-execution-r2-revision1-approval-v1"
PREFLIGHT_FILENAME = "stage3a_completeness_audit_v3_execution_r2_preflight.json"
CHECKPOINT_FILENAME = "stage3a_completeness_audit_v3_execution_r2_checkpoint.json"
RESULTS_R2_FILENAME = "stage3a_completeness_audit_v3_execution_r2_results.json"
REDUCER_R2_FILENAME = "stage3a_completeness_audit_v3_execution_r2_reducer.json"
COMBINED_CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_combined_checkpoint.json"
)
REPORT_FILENAME = "stage3a_completeness_audit_v3_execution_r2_report.json"
EXPECTED_HASHES = {
    "active_r2_proposal_sha256": (
        "a5d1cea63d4ac286db0aeb8970359cc1cdb2565861eb715bcea416beef9d8f47"
    ),
    "output_diagnosis_sha256": (
        "44f55b2d22908e9ad109f8e04a3af08afaf1329440d4a2e1b65acf01cf63953c"
    ),
    "output_feasibility_sha256": (
        "e04a801b4d59f1acc25e5572e4d59d5f3df07b54713293bcbbdc97e9e1603c1f"
    ),
    "parent_child_map_sha256": (
        "3eb997deed219914069d05eb135ae7620f50af93243dfa716e0403e77268a04b"
    ),
    "reuse_validation_sha256": (
        "7674f1a41046a0ef5ef3aaa213976d3bd739db5ac057ae18d2696a1a13be7e8d"
    ),
    "stability_proof_sha256": (
        "c8f74313faf664f108bfa3ba4d86a8d3c8483e079c0722e7e85c1f368c679faa"
    ),
    "canonical_request_set_sha256": (
        "ef023683aca0b21b02fa300d1e6d2ab026d81c546b5ddbb9eff2ab737dd3f591"
    ),
    "execution_id_set_sha256": (
        "c92e351ce61295391488655515bd9c37171dd0084f226224cead332b74f63276"
    ),
    "immutable_snapshot_sha256": IMMUTABLE_SNAPSHOT_SHA256,
    "ctx_7de_adjudication_sha256": ADJUDICATION_SHA256,
    "ctx_7de_parent_response_sha256": CANONICAL_PARENT_RESPONSE_SHA256,
}
CAPS = {
    "provider_calls": 444,
    "input_tokens": 7_159_059,
    "output_tokens": 2_150_000,
}
REPLACED_IDS = {
    "AUDIT-CHILD-8A1DD747E84FF847875B",
    "AUDIT-CTX-B9599353E69C2EB2975D",
    "AUDIT-CTX-D8385B006E20F6879C00",
}


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise V3ExecutionError(f"write-once R2 execution artifact changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _paths(stage3a_dir: Path, stage4_dir: Path) -> dict[str, Path]:
    return {
        "active_r2_proposal_sha256": stage3a_dir / PROPOSAL_R2_FILENAME,
        "output_diagnosis_sha256": stage3a_dir / OUTPUT_DIAGNOSIS_FILENAME,
        "output_feasibility_sha256": stage3a_dir / OUTPUT_FEASIBILITY_FILENAME,
        "parent_child_map_sha256": stage3a_dir / PARENT_CHILD_R2_FILENAME,
        "reuse_validation_sha256": stage3a_dir / REUSE_R2_FILENAME,
        "stability_proof_sha256": stage3a_dir / STABILITY_R2_FILENAME,
        "immutable_snapshot_sha256": (
            stage3a_dir / "stage3a_audit_input_snapshot.jsonl"
        ),
        "ctx_7de_adjudication_sha256": stage3a_dir / ADJUDICATION_FILENAME,
        "lineage_proposal": (
            stage3a_dir / "stage3a_completeness_audit_v3_execution_r2_proposal.json"
        ),
        "ledger": stage4_dir / "billable_budget_ledger.json",
        "routing_log": stage3a_dir.parent / "routing_usage.csv",
        "r1_results": stage3a_dir / R1_RESULTS_FILENAME,
        "r1_checkpoint": stage3a_dir / R1_CHECKPOINT_FILENAME,
        "recovery_checkpoint": stage3a_dir / RECOVERY_CHECKPOINT_FILENAME,
        "semantic_results": stage3a_dir / RESULTS_FILENAME,
        "semantic_checkpoint": stage3a_dir / EXECUTION_CHECKPOINT_FILENAME,
        "original_proposal": stage3a_dir / PROPOSAL_FILENAME,
        "r1_proposal": stage3a_dir / PROPOSAL_R1_FILENAME,
        "r1_parent_child": stage3a_dir / PARENT_CHILD_FILENAME,
        "approval": stage4_dir / APPROVAL_FILENAME,
    }


def _approval_payload(proposal: dict[str, Any]) -> dict[str, Any]:
    return {
        "approval_version": APPROVAL_VERSION,
        "approval_status": "approved",
        "document_id": DOCUMENT_ID,
        "approved_phase": "stage3a_completeness_v3_execution_r2_revision1_only",
        **EXPECTED_HASHES,
        "lineage_proposal_sha256": SUPERSEDED_R2_PROPOSAL_SHA256,
        "current_spent_at_approval": BASELINE_USAGE,
        "approved_cumulative_cap": CAPS,
        "approved_execution_unit_ids": proposal["remaining_execution_unit_ids"],
        "approved_route_distribution": proposal["route_distribution"],
        "restrictions": {
            "retry": False,
            "dynamic_split": False,
            "route_change": False,
            "provider_repair": False,
            "mock": False,
            "fallback": False,
            "ocr": False,
            "downstream": False,
        },
    }


def _r2_context(*, unit: dict[str, Any]) -> Any:
    context = _task_context(document_id=DOCUMENT_ID, unit=unit)
    if unit.get("parent_execution_unit_id"):
        metadata = {
            **context.metadata,
            "explicit_thinking_mode": "disabled",
            "recovery_branch": "output_exhaustion_r2_thinking_disabled",
            "strict_no_recovery": True,
        }
        context = context.model_copy(update={"metadata": metadata})
    return context


def _r2_messages(
    *,
    settings: Settings,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> list[dict[str, str]]:
    messages = _messages(settings=settings, payload=payload)
    if unit.get("parent_execution_unit_id"):
        messages[-1]["content"] += "\n\n" + OUTPUT_WRAPPER
    return messages


def _request_contract(
    *,
    settings: Settings,
    executor: Any,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    if unit.get("parent_execution_unit_id"):
        return _recovery_request_contract(
            settings=settings,
            executor=executor,
            unit=unit,
            payload=payload,
        )
    contract, _ = build_completeness_execution_request_contract(
        settings=settings,
        executor=executor,
        document_id=DOCUMENT_ID,
        unit=unit,
        payload=payload,
    )
    return contract


def _route_contract(executor: Any, unit: dict[str, Any]) -> dict[str, Any]:
    decision = executor.router.route(_r2_context(unit=unit))
    actual = {
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_output_tokens": decision.max_output_tokens,
        "max_retries": decision.max_retries,
        "routing_policy_version": decision.routing_policy_version,
    }
    expected = unit["route_contract"]
    for key in ("model_name", "model_tier", "thinking_mode", "reasoning_effort"):
        if actual[key] != expected.get(key):
            raise V3ExecutionError(f"{unit['audit_unit_id']}: route mismatch {key}")
    if actual["max_retries"] != 0:
        raise V3ExecutionError(f"{unit['audit_unit_id']}: retries must be zero")
    return actual


def _validate_output_response(
    *,
    response: CompletenessAuditResponse,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    _validate_completeness_response_projection(response, payload=payload)
    if not unit.get("parent_execution_unit_id"):
        return
    owned = unit["execution_output_scope"]["owned_targets"]
    if len(response.misses) > len(owned):
        raise V3ExecutionError(f"{unit['audit_unit_id']}: response item bound exceeded")
    if len(response.notes) > OUTPUT_NOTES_MAX_ITEMS:
        raise V3ExecutionError(f"{unit['audit_unit_id']}: top-level notes bound exceeded")
    if any(len(miss.note) > OUTPUT_NOTE_MAX_CHARS for miss in response.misses):
        raise V3ExecutionError(f"{unit['audit_unit_id']}: miss note bound exceeded")
    if any(len(note) > OUTPUT_NOTE_MAX_CHARS for note in response.notes):
        raise V3ExecutionError(f"{unit['audit_unit_id']}: note bound exceeded")


def _save_r2_result(
    *,
    path: Path,
    unit: dict[str, Any],
    response: CompletenessAuditResponse,
    envelope: dict[str, Any] | None = None,
) -> None:
    payload = (
        _read_json(path)
        if path.is_file()
        else {
            "version": "stage3a-completeness-v3-execution-r2-results-v1",
            "document_id": DOCUMENT_ID,
            "audit_results": {},
            "count": 0,
        }
    )
    raw_rows = payload.get("audit_results") or {}
    if not isinstance(raw_rows, dict):
        raise V3ExecutionError("R2 result artifact audit_results must be an object")
    rows: dict[str, Any] = raw_rows
    response_payload = response.model_dump(mode="json")
    record = {
        "execution_unit_id": unit["audit_unit_id"],
        "dependency_hash": unit["dependency_hash"],
        "canonical_request_sha256": unit["request_contract"]["canonical_request_sha256"],
        "response": response_payload,
        "response_sha256": _canonical_json_hash(response_payload),
        **(envelope or {}),
    }
    existing = rows.get(unit["audit_unit_id"])
    if existing is not None and existing != record:
        raise V3ExecutionError(f"{unit['audit_unit_id']}: R2 result payload conflict")
    rows[unit["audit_unit_id"]] = record
    payload["audit_results"] = dict(sorted(rows.items()))
    payload["count"] = len(rows)
    _atomic_write_json(path, payload)


def _preflight(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = _paths(stage3a_dir, stage4_dir)
    missing = [name for name, path in paths.items() if name != "approval" and not path.is_file()]
    if missing:
        raise V3ExecutionError("R2 gate artifacts missing: " + ",".join(missing))
    for field, expected in EXPECTED_HASHES.items():
        if field in {
            "canonical_request_set_sha256",
            "execution_id_set_sha256",
            "ctx_7de_parent_response_sha256",
        }:
            continue
        path = paths[field]
        if _sha256_file(path) != expected:
            raise V3ExecutionError(f"R2 frozen artifact changed: {field}")
    if _sha256_file(paths["lineage_proposal"]) != SUPERSEDED_R2_PROPOSAL_SHA256:
        raise V3ExecutionError("R2 lineage proposal changed")
    if _ledger_usage(paths["ledger"]) != BASELINE_USAGE:
        raise V3ExecutionError("R2 ledger baseline changed")
    persisted_proposal = _read_json(paths["active_r2_proposal_sha256"])
    runtime_proposal = _build_artifacts(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )[PROPOSAL_R2_FILENAME]
    if _canonical_bytes(runtime_proposal) != _canonical_bytes(persisted_proposal):
        raise V3ExecutionError("runtime R2 plan bytes differ from write-once proposal")
    proposal = copy.deepcopy(runtime_proposal)
    runtime_r1 = _reconstruct_runtime_r1(
        settings=settings,
        stage3a_dir=stage3a_dir,
    )
    runtime_r1_payloads = runtime_r1["execution_payloads"]
    for unit in proposal["execution_units"]:
        unit_id = str(unit["audit_unit_id"])
        if not unit.get("parent_execution_unit_id"):
            proposal["execution_payloads"][unit_id] = runtime_r1_payloads[unit_id]
    approval = _approval_payload(persisted_proposal)
    _write_once(paths["approval"], approval)
    if _read_json(paths["approval"]) != approval:
        raise V3ExecutionError("R2 approval artifact mismatch")
    if proposal["canonical_request_set_sha256"] != EXPECTED_HASHES[
        "canonical_request_set_sha256"
    ]:
        raise V3ExecutionError("R2 canonical request-set binding mismatch")
    ids = list(proposal["remaining_execution_unit_ids"])
    if (
        len(ids) != 29
        or _canonical_json_hash(ids) != EXPECTED_HASHES["execution_id_set_sha256"]
    ):
        raise V3ExecutionError("R2 execution ID set changed")
    if REPLACED_IDS & set(ids):
        raise V3ExecutionError("replaced R1 request remains executable")
    units = {str(row["audit_unit_id"]): row for row in proposal["execution_units"]}
    payloads = proposal["execution_payloads"]
    if set(units) != set(ids) or set(payloads) != set(ids):
        raise V3ExecutionError("R2 unit/payload membership mismatch")
    routed = _execution_settings(settings, stage3a_dir)
    executor = create_routed_executor(routed, provider=_NoCallProvider())
    request_rows: list[dict[str, Any]] = []
    route_counts: Counter[tuple[str, str, str]] = Counter()
    changed = 0
    for unit_id in ids:
        unit = units[unit_id]
        payload = payloads[unit_id]
        contract = _request_contract(
            settings=routed,
            executor=executor,
            unit=unit,
            payload=payload,
        )
        if contract != unit["request_contract"]:
            raise V3ExecutionError(f"{unit_id}: canonical request contract changed")
        if not contract["within_effective_limit"]:
            raise V3ExecutionError(f"{unit_id}: input feasibility changed")
        output = unit["output_feasibility"]
        if (
            not output["provider_ready"]
            or int(output["worst_case_json_tokens"]) > 6_000
        ):
            raise V3ExecutionError(f"{unit_id}: output feasibility changed")
        route = _route_contract(executor, unit)
        route_counts[
            (
                str(route["model_tier"]),
                str(route["thinking_mode"]),
                str(route["reasoning_effort"] or "none"),
            )
        ] += 1
        if unit.get("parent_execution_unit_id"):
            changed += 1
        request_rows.append(
            {
                "execution_unit_id": unit_id,
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "serialized_request_token_count": contract["serialized_request_token_count"],
                "worst_case_json_tokens": output["worst_case_json_tokens"],
            }
        )
    if route_counts != Counter(
        {
            ("flash", "disabled", "none"): 4,
            ("pro", "disabled", "none"): 6,
            ("pro", "enabled", "medium"): 19,
        }
    ):
        raise V3ExecutionError(f"R2 route distribution changed: {route_counts}")
    if changed != 6:
        raise V3ExecutionError("R2 must contain exactly six output children")
    if _canonical_json_hash(request_rows) != EXPECTED_HASHES[
        "canonical_request_set_sha256"
    ]:
        raise V3ExecutionError("R2 rebuilt canonical request set changed")
    parent_map = _read_json(paths["parent_child_map_sha256"])
    for mapping in parent_map["parents"]:
        children = mapping["children"]
        flattened = [
            target for child in children for target in child["owned_targets"]
        ]
        if (
            len(flattened) != int(mapping["target_count"])
            or len(flattened) != len(set(flattened))
            or mapping["missing_targets"]
            or mapping["duplicate_non_shared_targets"]
        ):
            raise V3ExecutionError(
                f"{mapping['parent_execution_unit_id']}: output coverage changed"
            )
    original = _read_json(paths["original_proposal"])
    existing = _validate_existing_27(stage3a_dir=stage3a_dir, original=original)
    adjudication = _read_json(paths["ctx_7de_adjudication_sha256"])
    if (
        not adjudication.get("parent_completed")
        or adjudication.get("canonical_parent_response_sha256")
        != CANONICAL_PARENT_RESPONSE_SHA256
    ):
        raise V3ExecutionError("CTX-7DE reducer no longer valid")
    r1_results = _read_json(paths["r1_results"]).get("audit_results") or {}
    r1_proposal = _read_json(paths["r1_proposal"])
    r1_units = {str(row["audit_unit_id"]): row for row in r1_proposal["execution_units"]}
    r1_payloads = r1_proposal["execution_payloads"]
    if len(r1_results) != 4:
        raise V3ExecutionError("expected four materialized R1 execution results")
    for unit_id, saved in r1_results.items():
        response = CompletenessAuditResponse.model_validate(saved["response"])
        _validate_completeness_response_projection(response, payload=r1_payloads[unit_id])
        if saved["dependency_hash"] != r1_units[unit_id]["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: existing execution dependency changed")
        if saved["response_sha256"] != _canonical_json_hash(response.model_dump(mode="json")):
            raise V3ExecutionError(f"{unit_id}: existing execution response changed")
    preflight = {
        "version": "stage3a-completeness-v3-execution-r2-preflight-v1",
        "status": "valid",
        "document_id": DOCUMENT_ID,
        "approval_sha256": _sha256_file(paths["approval"]),
        "frozen_hashes": EXPECTED_HASHES,
        "lineage_proposal_sha256": SUPERSEDED_R2_PROPOSAL_SHA256,
        "baseline_usage": BASELINE_USAGE,
        "caps": CAPS,
        "execution_unit_count": len(ids),
        "execution_unit_ids": ids,
        "route_distribution": [
            {
                "model_tier": key[0],
                "thinking_mode": key[1],
                "reasoning_effort": key[2],
                "count": count,
            }
            for key, count in sorted(route_counts.items())
        ],
        "existing_semantic_results": existing,
        "existing_r1_execution_result_count": len(r1_results),
        "ctx_7de_parent_completed": True,
        "replaced_requests_excluded": True,
        "all_input_feasible": True,
        "all_output_feasible": True,
        "provider_calls": 0,
        "requests": request_rows,
    }
    _write_once(stage3a_dir / PREFLIGHT_FILENAME, preflight)
    return proposal, preflight


def _initial_checkpoint(*, preflight: dict[str, Any], approval_sha: str) -> dict[str, Any]:
    return {
        "version": "stage3a-completeness-v3-execution-r2-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "approval_sha256": approval_sha,
        "preflight_sha256": _canonical_json_hash(preflight),
        "completed_execution_units": {},
        "failed_execution_units": {},
        "usage_delta": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "cumulative_usage": BASELINE_USAGE,
    }


def _execute(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    proposal: dict[str, Any],
    preflight: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_path = stage3a_dir / CHECKPOINT_FILENAME
    if checkpoint_path.is_file():
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("failed_execution_units"):
            raise V3ExecutionError("prior R2 execution failed; new approval required")
    else:
        checkpoint = _initial_checkpoint(
            preflight=preflight,
            approval_sha=_sha256_file(stage4_dir / APPROVAL_FILENAME),
        )
        _atomic_write_json(checkpoint_path, checkpoint)
    if checkpoint["preflight_sha256"] != _canonical_json_hash(preflight):
        raise V3ExecutionError("R2 checkpoint/preflight mismatch")
    routed = _execution_settings(settings, stage3a_dir)
    provider = BudgetedRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=CAPS["provider_calls"] - BASELINE_USAGE["provider_calls"],
            max_input_tokens=CAPS["input_tokens"] - BASELINE_USAGE["input_tokens"],
            max_output_tokens=CAPS["output_tokens"] - BASELINE_USAGE["output_tokens"],
        ),
    )
    delta = checkpoint.get("usage_delta") or {}
    provider.billable_calls = int(delta.get("billable_calls") or 0)
    provider.input_tokens = int(delta.get("input_tokens") or 0)
    provider.output_tokens = int(delta.get("output_tokens") or 0)
    executor = create_routed_executor(routed, provider=provider)
    units = {str(row["audit_unit_id"]): row for row in proposal["execution_units"]}
    payloads = proposal["execution_payloads"]
    ids = list(proposal["remaining_execution_unit_ids"])
    for index, unit_id in enumerate(ids, start=1):
        if unit_id in checkpoint["completed_execution_units"]:
            continue
        unit = units[unit_id]
        payload = payloads[unit_id]
        contract = _request_contract(
            settings=routed,
            executor=executor,
            unit=unit,
            payload=payload,
        )
        if contract != unit["request_contract"]:
            raise V3ExecutionError(f"{unit_id}: request changed before provider call")
        context = _r2_context(unit=unit)
        route = _route_contract(executor, unit)
        messages = _r2_messages(settings=routed, unit=unit, payload=payload)

        def validate_response(
            response: CompletenessAuditResponse,
            *,
            frozen_unit: dict[str, Any] = unit,
            frozen_payload: dict[str, Any] = payload,
        ) -> None:
            _validate_output_response(
                response=response,
                unit=frozen_unit,
                payload=frozen_payload,
            )

        usage_before = provider.snapshot()
        try:
            result = executor.execute(
                context=context,
                messages=messages,
                response_model=CompletenessAuditResponse,
                prompt_version=(
                    RECOVERY_PROMPT_VERSION
                    if unit.get("parent_execution_unit_id")
                    else COMPLETENESS_PROMPT_VERSION
                ),
                schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                allow_model_fallback=False,
                bypass_cache=True,
                parsed_result_validator=validate_response,
            )
            if result.cache_hit or result.retry_count or result.fallback_used:
                raise V3ExecutionError(f"{unit_id}: cache/retry/fallback prohibited")
            response = result.parsed_result
            if response is None:
                raise V3ExecutionError(f"{unit_id}: parsed response missing")
            _save_r2_result(
                path=stage3a_dir / RESULTS_R2_FILENAME,
                unit=unit,
                response=response,
            )
            serialized = int(contract["serialized_request_token_count"])
            billed_input = int(result.input_tokens or 0)
            checkpoint["completed_execution_units"][unit_id] = {
                "status": "provider_completed",
                "dependency_hash": unit["dependency_hash"],
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
                "provider_attempts": 1,
                "route_contract": route,
                "serialized_request_tokens": serialized,
                "input_tokens": billed_input,
                "output_tokens": int(result.output_tokens or 0),
                "input_inflation_ratio": (
                    billed_input / serialized if serialized else None
                ),
                "cache_hit": False,
                "retry_count": 0,
                "split_count": 0,
            }
        except Exception as exc:
            snapshot = provider.snapshot()
            attempts = snapshot["billable_calls"] - usage_before["billable_calls"]
            checkpoint["failed_execution_units"][unit_id] = {
                "status": "provider_failed" if attempts else "pre_provider_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "provider_attempts": attempts,
            }
            checkpoint["usage_delta"] = snapshot
            cumulative = _persist_cumulative_ledger(
                path=stage4_dir / "billable_budget_ledger.json",
                baseline=BASELINE_USAGE,
                delta=snapshot,
            )
            checkpoint["cumulative_usage"] = cumulative
            _atomic_write_json(checkpoint_path, checkpoint)
            report = {
                "status": "provider_failed_closed",
                "document_id": DOCUMENT_ID,
                "failed_execution_unit": unit_id,
                "completed_execution_units": len(
                    checkpoint["completed_execution_units"]
                ),
                "usage_delta": snapshot,
                "cumulative_usage": cumulative,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "provider_calls": snapshot["billable_calls"],
                "downstream_started": False,
            }
            _atomic_write_json(stage4_dir / REPORT_FILENAME, report)
            return report
        snapshot = provider.snapshot()
        checkpoint["usage_delta"] = snapshot
        cumulative = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=BASELINE_USAGE,
            delta=snapshot,
        )
        checkpoint["cumulative_usage"] = cumulative
        checkpoint["routing_log_sha256"] = _sha256_file(
            stage3a_dir.parent / "routing_usage.csv"
        )
        _atomic_write_json(checkpoint_path, checkpoint)
        print(
            json.dumps(
                {
                    "execution_unit": unit_id,
                    "index": index,
                    "total": len(ids),
                    "status": "provider_completed",
                    "model_tier": route["model_tier"],
                    "thinking_mode": route["thinking_mode"],
                    "reasoning_effort": route["reasoning_effort"],
                    "serialized_request_tokens": serialized,
                    "input_tokens": billed_input,
                    "output_tokens": int(result.output_tokens or 0),
                    "cumulative_usage": cumulative,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if len(checkpoint["completed_execution_units"]) != len(ids):
        raise V3ExecutionError("R2 execution did not complete all frozen units")
    return {
        "status": "all_r2_execution_units_completed",
        "checkpoint": checkpoint,
        "cumulative_usage": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
    }


def _materialize_output_reducers(
    *,
    stage3a_dir: Path,
    proposal: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    results = _read_json(stage3a_dir / RESULTS_R2_FILENAME).get("audit_results") or {}
    if len(results) != 29:
        raise V3ExecutionError("R2 reducer requires all 29 results")
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_R2_FILENAME)
    r1 = _read_json(stage3a_dir / PROPOSAL_R1_FILENAME)
    r1_units = {str(row["audit_unit_id"]): row for row in r1["execution_units"]}
    r1_payloads = r1["execution_payloads"]
    r2_payloads = proposal["execution_payloads"]
    reduced_parent_ids: set[str] = set()
    reducer_rows: list[dict[str, Any]] = []
    for mapping in parent_map["parents"]:
        parent_id = str(mapping["parent_execution_unit_id"])
        child_ids = [str(row["execution_unit_id"]) for row in mapping["children"]]
        child_status = {
            child_id: {"status": "provider_completed"} for child_id in child_ids
        }
        if not output_parent_completed(child_ids, child_status):
            raise V3ExecutionError(f"{parent_id}: incomplete output children")
        reduced = reduce_child_results(
            parent_audit_unit_id=parent_id,
            child_ids=child_ids,
            child_payloads={child_id: r2_payloads[child_id] for child_id in child_ids},
            child_responses={child_id: results[child_id]["response"] for child_id in child_ids},
        )
        response = CompletenessAuditResponse.model_validate(
            {"misses": reduced["misses"], "notes": reduced["notes"]}
        )
        _validate_completeness_response_projection(
            response,
            payload=r1_payloads[parent_id],
        )
        _save_r1_result(
            path=stage3a_dir / R1_RESULTS_FILENAME,
            unit=r1_units[parent_id],
            response=response,
        )
        reduced_parent_ids.add(parent_id)
        reducer_rows.append(
            {
                **reduced,
                "status": "output_children_reduced",
                "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
            }
        )
    for unit_id, record in results.items():
        if unit_id in {
            child_id
            for mapping in parent_map["parents"]
            for child_id in mapping["execution_unit_ids"]
        }:
            continue
        if unit_id not in r1_units:
            raise V3ExecutionError(f"{unit_id}: R2 result has no R1 execution unit")
        response = CompletenessAuditResponse.model_validate(record["response"])
        _validate_completeness_response_projection(response, payload=r1_payloads[unit_id])
        _save_r1_result(
            path=stage3a_dir / R1_RESULTS_FILENAME,
            unit=r1_units[unit_id],
            response=response,
        )
    materialized = _read_json(stage3a_dir / R1_RESULTS_FILENAME)
    if materialized.get("count") != 30:
        raise V3ExecutionError("materialized R1 result count must be 30")
    reducer = {
        "version": "stage3a-completeness-v3-execution-r2-output-reducer-v1",
        "document_id": DOCUMENT_ID,
        "parent_count": len(reducer_rows),
        "parents": reducer_rows,
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / REDUCER_R2_FILENAME, reducer)
    return reducer, materialized


def _combined_checkpoint(
    *,
    stage3a_dir: Path,
    proposal: dict[str, Any],
    r2_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    first = _read_json(stage3a_dir / R1_CHECKPOINT_FILENAME)
    recovery = _read_json(stage3a_dir / RECOVERY_CHECKPOINT_FILENAME)
    effective_r2_checkpoint = r2_checkpoint_path or (stage3a_dir / CHECKPOINT_FILENAME)
    r2 = _read_json(effective_r2_checkpoint)
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_R2_FILENAME)
    r1 = _read_json(stage3a_dir / PROPOSAL_R1_FILENAME)
    r1_units = {str(row["audit_unit_id"]): row for row in r1["execution_units"]}
    materialized = _read_json(stage3a_dir / R1_RESULTS_FILENAME)["audit_results"]
    combined = dict(first.get("completed_units") or {})
    combined.update(recovery.get("completed_execution_units") or {})
    output_children = {
        child_id
        for mapping in parent_map["parents"]
        for child_id in mapping["execution_unit_ids"]
    }
    for unit_id, row in (r2.get("completed_execution_units") or {}).items():
        if unit_id not in output_children:
            combined[unit_id] = row
    for mapping in parent_map["parents"]:
        parent_id = str(mapping["parent_execution_unit_id"])
        child_ids = [str(value) for value in mapping["execution_unit_ids"]]
        combined[parent_id] = {
            "status": "provider_completed_reduced",
            "dependency_hash": r1_units[parent_id]["dependency_hash"],
            "response_sha256": materialized[parent_id]["response_sha256"],
            "provider_attempts": len(child_ids),
            "execution_unit_ids": child_ids,
            "route_contract": r1_units[parent_id]["route_contract"],
        }
    if len(combined) != 30:
        raise V3ExecutionError(f"combined execution result count must be 30, got {len(combined)}")
    artifact = {
        "version": "stage3a-completeness-v3-execution-r2-combined-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed_execution_units": dict(sorted(combined.items())),
        "failed_execution_units": {},
        "r1_checkpoint_sha256": _sha256_file(stage3a_dir / R1_CHECKPOINT_FILENAME),
        "r1_recovery_checkpoint_sha256": _sha256_file(
            stage3a_dir / RECOVERY_CHECKPOINT_FILENAME
        ),
        "r2_checkpoint_sha256": _sha256_file(effective_r2_checkpoint),
        "provider_calls": 0,
    }
    _atomic_write_json(stage3a_dir / COMBINED_CHECKPOINT_FILENAME, artifact)
    return artifact


def _finalize_stage3a(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    approval_filename: str = APPROVAL_FILENAME,
) -> dict[str, Any]:
    routed = _execution_settings(settings, stage3a_dir)
    zero_budget = RealAPIBudget(
        max_billable_calls=1,
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    approval_hash = _sha256_file(stage4_dir / approval_filename)

    def run_zero_call() -> Any:
        return Stage3APipelineService(
            settings,
            executor=create_routed_executor(routed, provider=_NoCallProvider()),
        ).run(
            document_id=DOCUMENT_ID,
            mode="real",
            resume=True,
            allow_real_api=True,
            budget=zero_budget,
            budget_approval_hash=approval_hash,
            allow_completeness_repair=False,
            approved_completeness_provider_units=55,
            approved_completeness_plan_sha256=_sha256_file(
                stage3a_dir / PROPOSAL_FILENAME
            ),
            approved_remaining_provider_units=0,
            approved_remaining_python_writes=0,
            approved_completeness_plan_path=stage3a_dir / PROPOSAL_FILENAME,
            strict_completeness_provider_once=False,
            frozen_completeness_finalization=True,
        )

    result = run_zero_call()
    if result.report.status not in {"extracted", "planned"}:
        raise V3ExecutionError(f"Stage 3A finalization failed: {result.report.status}")
    validation = validate_stage3a_artifact_set(stage3a_dir)
    if not validation.get("valid"):
        raise V3ExecutionError(
            "Stage 3A artifact validation failed: "
            + "; ".join(validation.get("issues") or [])
        )
    protected = [
        stage4_dir / "billable_budget_ledger.json",
        stage3a_dir.parent / "routing_usage.csv",
        stage3a_dir / CHECKPOINT_FILENAME,
        stage3a_dir / RESULTS_R2_FILENAME,
        stage3a_dir / "stage3a_completeness_audit_progress.json",
        stage3a_dir / "extraction_candidates.jsonl",
        stage3a_dir / "extraction_issues.jsonl",
        stage3a_dir / "extraction_coverage.json",
        stage3a_dir / "usage_report.json",
        stage3a_dir / "stage3a_report.json",
        stage3a_dir / "stage3a_checkpoint.json",
    ]
    before = {path.as_posix(): _sha256_file(path) for path in protected}
    resumed = run_zero_call()
    after = {path.as_posix(): _sha256_file(path) for path in protected}
    proof = {
        "resumed": resumed.resumed,
        "new_billable_calls": 0,
        "hashes_unchanged": before == after,
        "before": before,
        "after": after,
    }
    if not resumed.resumed or before != after:
        raise V3ExecutionError("Stage3A-only resume proof failed")
    return {
        "status": "stage3a_completed",
        "stage3a_artifact_validation": validation,
        "resume_proof": proof,
        "provider_calls": 0,
    }


def execute_r2(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("R2 approval is document-specific")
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
    execution = _execute(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        proposal=proposal,
        preflight=preflight,
    )
    if execution["status"] != "all_r2_execution_units_completed":
        return execution
    reducer, _ = _materialize_output_reducers(
        stage3a_dir=stage3a_dir,
        proposal=proposal,
    )
    combined = _combined_checkpoint(stage3a_dir=stage3a_dir, proposal=proposal)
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
            "provider_calls": execution["checkpoint"]["usage_delta"]["billable_calls"],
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
    candidate_status = Counter(str(row.get("disposition") or "unresolved") for row in candidates)
    formal_orphans = sum(
        row.get("candidate_type") == "measurement"
        and row.get("disposition") == "promoted"
        and not row.get("depends_on_candidate_ids")
        for row in candidates
    )
    report = {
        **finalization,
        "document_id": document_id,
        "provider_calls": checkpoint["usage_delta"]["billable_calls"],
        "usage_delta": checkpoint["usage_delta"],
        "cumulative_usage": execution["cumulative_usage"],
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
        "empty_completion_count": 0,
        "output_exhausted_count": 0,
        "cache_hits": 0,
        "retry_count": 0,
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
            "error": "run.lock exists before R2 execution",
        }
    else:
        try:
            with RunLock(lock_path, "stage3a-completeness-v3-execution-r2-revision1"):
                report = execute_r2(
                    settings=settings,
                    document_id=args.document_id,
                    preflight_only=args.preflight_only,
                )
        except Exception as exc:
            ledger_path = stage4_dir / "billable_budget_ledger.json"
            usage = _ledger_usage(ledger_path) if ledger_path.is_file() else {}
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
        "provider_failed_closed",
        "merge_repair_wave_requires_approval",
        "stage3a_completed",
    } else 1


if __name__ == "__main__":
    raise SystemExit(_main())
