"""Execute the approved Stage 3A completeness V3 execution-R1 graph.

The R1 graph is an execution-only revision of the immutable V3 semantic
snapshot.  New execution results are kept separate from the 27 previously
validated semantic results until every approved execution unit succeeds.
"""

from __future__ import annotations

import argparse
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
    SNAPSHOT_FILENAME,
)
from backend.services.literature.stage3a_completeness_v3_execution import (
    EXECUTION_CHECKPOINT_FILENAME,
    V3ExecutionError,
    _dependency_set_sha256,
    _ledger_usage,
    _messages,
    _NoCallProvider,
    _persist_cumulative_ledger,
    _read_json,
    _repair_wave_if_needed,
    _sha256_file,
    _task_context,
    _validate_route,
    _write_final_progress,
    build_completeness_execution_request_contract,
)
from backend.services.literature.stage3a_execution_feasibility import (
    FEASIBILITY_FILENAME,
    PARENT_CHILD_FILENAME,
    PROPOSAL_R1_FILENAME,
    REUSE_R1_FILENAME,
    STABILITY_FILENAME,
    _build_artifacts,
    reduce_child_results,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    Stage3APipelineService,
    _atomic_write_json,
    _canonical_json_hash,
    _projection_whitelist,
    _validate_completeness_response_projection,
    validate_stage3a_artifact_set,
)

DOCUMENT_ID = "THS-EF260825E03E"
APPROVAL_FILENAME = "budget_approval_stage3a_execution_r1.json"
APPROVAL_VERSION = "stage3a-completeness-v3-execution-r1-approval-v1"
R1_CHECKPOINT_FILENAME = "stage3a_completeness_audit_v3_execution_r1_checkpoint.json"
R1_PREFLIGHT_FILENAME = "stage3a_completeness_audit_v3_execution_r1_preflight.json"
R1_RESULTS_FILENAME = "stage3a_completeness_audit_v3_execution_r1_results.json"
R1_REDUCER_FILENAME = "stage3a_completeness_audit_v3_execution_r1_reducer.json"
R1_REPORT_FILENAME = "stage3a_completeness_audit_v3_execution_r1_report.json"
R1_MERGE_PROPOSAL_FILENAME = "stage3a_completeness_audit_v3_execution_r1_merge_repair_proposal.json"

EXPECTED_HASHES = {
    "r1_execution_proposal_sha256": (
        "6e50b56a0d71047fa33dd8fbaa0ae56d0e9c579451d00349721db43479950f43"
    ),
    "feasibility_sha256": ("52ecb93dbc762d6c6bad5d36e49f88c66015318478ea51989f5df48427c31cdd"),
    "parent_child_map_sha256": ("18b2c880da4cdab96b36bfc5adc6adbfe4e7ea1cf318c1b9d02550904f8efa77"),
    "reuse_validation_sha256": ("12d94b408b760a4c90b494fa1bca4440f75c9fe21c64414c08c9c2102ea7895e"),
    "stability_proof_sha256": ("36a21cb8b606af59c0100ecfdabcea16e04c3b7f2149bec57ae8a9023716b8e7"),
    "canonical_request_set_sha256": (
        "2438e595c39653847c4863299e96c5059d4e6c90b3c962333eaa4dce7c8106b1"
    ),
    "original_proposal_sha256": (
        "47819abc2b48bd47ca8c3fda355983e44cde9cbd05c1809a0bb90d698b055741"
    ),
    "immutable_snapshot_sha256": (
        "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
    ),
    "original_dependency_set_sha256": (
        "ff269b6c73a945621739b2d153e13ecb38b2bc8788d5711d89ead24c67d50f90"
    ),
}
BASELINE_USAGE = {
    "provider_calls": 409,
    "input_tokens": 6_147_300,
    "output_tokens": 1_732_076,
    "cache_hits": 170,
}
CAPS = {
    "provider_calls": 439,
    "input_tokens": 6_846_529,
    "output_tokens": 2_150_000,
}
BASELINE_HASHES = {
    "audit_progress": "8dc38eab82e69e506dfeee9bfb61bd03c7fc50b0f8fa03b5db9515811015fb82",
    "audit_results": "ab1d565ea805a5d1fa823121c872d5775c0ec69064a8a07550144e99656d05c6",
    "execution_checkpoint": ("3600e8db9b67c32516d6ef781912297f668660e5c1027d38d51c60656a696934"),
    "ledger": "011c8e69f7a212417e34e3e93f08d793ecee7339704c7a8cbf019a5c1f99de92",
    "routing_log": "c8d29e90761399ecb2d48b6f667f1edd180dbf0305fe5fca0913aa3d62fee187",
}
CHILD_TOKEN_LIMITS = {
    "AUDIT-CHILD-72EB34F21FEE9679ECBE": 45_529,
    "AUDIT-CHILD-2C414AFC3E3B080D1B68": 45_876,
    "AUDIT-CHILD-8A1DD747E84FF847875B": 28_629,
    "AUDIT-CHILD-3A2802C38A7A657DB05F": 35_102,
}


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _write_once(path: Path, payload: dict[str, Any]) -> None:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise V3ExecutionError(f"write-once R1 artifact changed: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _execution_settings(settings: Settings, stage3a_dir: Path) -> Settings:
    return settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": stage3a_dir.parent / "cache",
            "deepseek_routing_usage_path": stage3a_dir.parent / "routing_usage.csv",
        }
    )


def _artifact_paths(stage3a_dir: Path, stage4_dir: Path) -> dict[str, Path]:
    return {
        "r1_execution_proposal_sha256": stage3a_dir / PROPOSAL_R1_FILENAME,
        "feasibility_sha256": stage3a_dir / FEASIBILITY_FILENAME,
        "parent_child_map_sha256": stage3a_dir / PARENT_CHILD_FILENAME,
        "reuse_validation_sha256": stage3a_dir / REUSE_R1_FILENAME,
        "stability_proof_sha256": stage3a_dir / STABILITY_FILENAME,
        "original_proposal_sha256": stage3a_dir / PROPOSAL_FILENAME,
        "immutable_snapshot_sha256": stage3a_dir / SNAPSHOT_FILENAME,
        "approval": stage4_dir / APPROVAL_FILENAME,
        "old_results": stage3a_dir / RESULTS_FILENAME,
        "old_checkpoint": stage3a_dir / EXECUTION_CHECKPOINT_FILENAME,
        "old_progress": stage3a_dir / "stage3a_completeness_audit_progress.json",
        "ledger": stage4_dir / "billable_budget_ledger.json",
        "routing_log": stage3a_dir.parent / "routing_usage.csv",
    }


def _validate_static_gate(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    paths = _artifact_paths(stage3a_dir, stage4_dir)
    missing = [key for key, path in paths.items() if not path.is_file()]
    if missing:
        raise V3ExecutionError("R1 gate artifacts missing: " + ",".join(missing))
    approval = _read_json(paths["approval"])
    if (
        approval.get("approval_status") != "approved"
        or approval.get("approval_version") != APPROVAL_VERSION
        or approval.get("document_id") != DOCUMENT_ID
        or approval.get("approved_phase") != "stage3a_completeness_v3_execution_r1_only"
    ):
        raise V3ExecutionError("R1 approval identity mismatch")
    for key, expected in EXPECTED_HASHES.items():
        if key == "canonical_request_set_sha256":
            if approval.get(key) != expected:
                raise V3ExecutionError(f"approval binding mismatch: {key}")
            continue
        if approval.get(key) != expected:
            raise V3ExecutionError(f"approval binding mismatch: {key}")
        path = paths.get(key)
        if path is not None and _sha256_file(path) != expected:
            raise V3ExecutionError(f"frozen artifact hash changed: {key}")
    if approval.get("current_spent_at_approval") != BASELINE_USAGE:
        raise V3ExecutionError("R1 approval baseline usage mismatch")
    if approval.get("approved_cumulative_cap") != {
        "provider_calls": CAPS["provider_calls"],
        "input_tokens": CAPS["input_tokens"],
        "output_tokens": CAPS["output_tokens"],
    }:
        raise V3ExecutionError("R1 approval cumulative caps mismatch")
    old_hashes = {
        "audit_progress": _sha256_file(paths["old_progress"]),
        "audit_results": _sha256_file(paths["old_results"]),
        "execution_checkpoint": _sha256_file(paths["old_checkpoint"]),
    }
    for key, actual in old_hashes.items():
        if actual != BASELINE_HASHES[key]:
            raise V3ExecutionError(f"old validated artifact changed: {key}")
    original = _read_json(paths["original_proposal_sha256"])
    if _dependency_set_sha256(original) != EXPECTED_HASHES["original_dependency_set_sha256"]:
        raise V3ExecutionError("original V3 dependency set changed")
    r1 = _read_json(paths["r1_execution_proposal_sha256"])
    stability = _read_json(paths["stability_proof_sha256"])
    parent_map = _read_json(paths["parent_child_map_sha256"])
    return (
        approval,
        original,
        r1,
        {
            "stability": stability,
            "parent_map": parent_map,
            "paths": paths,
        },
    )


def _validate_existing_27(
    *,
    stage3a_dir: Path,
    original: dict[str, Any],
) -> dict[str, int]:
    reuse = _read_json(stage3a_dir / REUSE_R1_FILENAME)
    results = _read_json(stage3a_dir / RESULTS_FILENAME).get("audit_results") or {}
    checkpoint = _read_json(stage3a_dir / EXECUTION_CHECKPOINT_FILENAME)
    completed = checkpoint.get("completed_units") or {}
    if len(results) != 27 or set(results) != set(completed):
        raise V3ExecutionError("old independent result membership changed")
    units = {str(row["audit_unit_id"]): row for row in original.get("units") or []}
    snapshot_rows = {
        str(row["audit_unit_id"]): row
        for row in map(
            json.loads,
            (stage3a_dir / SNAPSHOT_FILENAME).read_text(encoding="utf-8").splitlines(),
        )
    }
    listed = [
        *(reuse.get("completed_provider_results") or []),
        *(reuse.get("migrated_results") or []),
    ]
    if len(listed) != 27 or {str(row["audit_unit_id"]) for row in listed} != set(results):
        raise V3ExecutionError("R1 reuse validation membership changed")
    status_counts: Counter[str] = Counter()
    for row in listed:
        unit_id = str(row["audit_unit_id"])
        if row.get("status") != "reusable":
            raise V3ExecutionError(f"{unit_id}: old result no longer reusable")
        saved = results[unit_id]
        response = CompletenessAuditResponse.model_validate(saved.get("response"))
        _validate_completeness_response_projection(response, payload=snapshot_rows[unit_id])
        if saved.get("dependency_hash") != units[unit_id]["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: old result dependency mismatch")
        if saved.get("response_sha256") != _canonical_json_hash(response.model_dump(mode="json")):
            raise V3ExecutionError(f"{unit_id}: old response hash mismatch")
        status_counts[str(completed[unit_id]["status"])] += 1
    expected = Counter({"provider_completed": 23, "migrated_v1": 4})
    if status_counts != expected:
        raise V3ExecutionError(f"old result status distribution changed: {status_counts}")
    return dict(status_counts)


def _preflight(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    runtime_r1: dict[str, Any],
) -> dict[str, Any]:
    approval, original, persisted_r1, auxiliary = _validate_static_gate(
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    if _canonical_bytes(runtime_r1) != _canonical_bytes(persisted_r1):
        raise V3ExecutionError("runtime R1 plan bytes differ from write-once proposal")
    # Request hashes were frozen from the planner's in-memory payload order.
    # The write-once JSON is key-sorted, so reconstruct that byte-identical
    # planner state before serializing the actual request.
    r1 = runtime_r1
    allowed = list(approval["approved_provider_unit_ids"])
    if allowed != list(r1.get("remaining_execution_unit_ids") or []) or len(allowed) != 30:
        raise V3ExecutionError("approved R1 execution set/order mismatch")
    units = {str(row["audit_unit_id"]): row for row in r1.get("execution_units") or []}
    payloads = r1.get("execution_payloads") or {}
    if set(units) != set(allowed) or set(payloads) != set(allowed):
        raise V3ExecutionError("R1 execution unit/payload membership mismatch")
    routed_settings = _execution_settings(settings, stage3a_dir)
    executor = create_routed_executor(routed_settings, provider=_NoCallProvider())
    rows: list[dict[str, Any]] = []
    route_counts: Counter[str] = Counter()
    for unit_id in allowed:
        unit = units[unit_id]
        payload = payloads[unit_id]
        if _canonical_json_hash(payload) != unit["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: dependency hash changed")
        contract, _ = build_completeness_execution_request_contract(
            settings=routed_settings,
            executor=executor,
            document_id=DOCUMENT_ID,
            unit=unit,
            payload=payload,
        )
        if contract != unit.get("request_contract"):
            raise V3ExecutionError(f"{unit_id}: canonical execution contract changed")
        if int(contract["serialized_request_token_count"]) > 54_067:
            raise V3ExecutionError(f"{unit_id}: request exceeds approved effective limit")
        if not contract["within_effective_limit"] or not contract["within_planning_target"]:
            raise V3ExecutionError(f"{unit_id}: provider-ready feasibility changed")
        if (
            unit_id in CHILD_TOKEN_LIMITS
            and int(contract["serialized_request_token_count"]) != CHILD_TOKEN_LIMITS[unit_id]
        ):
            raise V3ExecutionError(f"{unit_id}: frozen child token count changed")
        route = _validate_route(
            executor=executor,
            context=_task_context(document_id=DOCUMENT_ID, unit=unit),
            unit=unit,
        )
        key = (
            f"{route['model_tier']}/{route['thinking_mode']}/{route['reasoning_effort'] or 'none'}"
        )
        route_counts[key] += 1
        rows.append(
            {
                "execution_unit_id": unit_id,
                "parent_audit_unit_id": unit.get("parent_audit_unit_id"),
                "dependency_hash": unit["dependency_hash"],
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "serialized_request_token_count": contract["serialized_request_token_count"],
                "effective_input_limit": contract["effective_input_limit"],
                "route": route,
                "projection_whitelist": _projection_whitelist(payload),
            }
        )
    if route_counts != Counter({"flash/disabled/none": 4, "pro/enabled/medium": 26}):
        raise V3ExecutionError(f"R1 route distribution changed: {route_counts}")
    canonical_set = _canonical_json_hash(
        [
            {
                "execution_unit_id": row["execution_unit_id"],
                "canonical_request_sha256": row["canonical_request_sha256"],
                "serialized_request_token_count": row["serialized_request_token_count"],
            }
            for row in rows
        ]
    )
    if canonical_set != EXPECTED_HASHES["canonical_request_set_sha256"]:
        raise V3ExecutionError("R1 canonical request set changed")
    stability = auxiliary["stability"]
    if not stability.get("all_three_identical") or any(
        row.get("canonical_request_set_sha256") != canonical_set
        for row in stability.get("runs") or []
    ):
        raise V3ExecutionError("R1 stability proof no longer binds request set")
    split_expected = {
        "AUDIT-CTX-7DE62241F5E3B205B51C": 172,
        "AUDIT-CTX-911C7A89B84CFD8B4E62": 114,
    }
    split_actual: dict[str, int] = {}
    for row in auxiliary["parent_map"].get("parents") or []:
        if not row.get("split"):
            continue
        coverage = row.get("coverage") or {}
        parent_id = str(row["parent_audit_unit_id"])
        if coverage.get("missing_targets") or coverage.get("duplicate_non_shared_targets"):
            raise V3ExecutionError(f"{parent_id}: invalid parent-child target coverage")
        if coverage.get("target_count") != coverage.get("owned_target_count"):
            raise V3ExecutionError(f"{parent_id}: incomplete parent-child ownership")
        split_actual[parent_id] = int(coverage["target_count"])
    if split_actual != split_expected:
        raise V3ExecutionError(f"split parent coverage changed: {split_actual}")
    old_counts = _validate_existing_27(stage3a_dir=stage3a_dir, original=original)
    checkpoint_path = stage3a_dir / R1_CHECKPOINT_FILENAME
    if checkpoint_path.is_file():
        checkpoint = _read_json(checkpoint_path)
        usage_delta = checkpoint.get("usage_delta") or {}
        expected_ledger = {
            "provider_calls": BASELINE_USAGE["provider_calls"]
            + int(usage_delta.get("billable_calls") or 0),
            "input_tokens": BASELINE_USAGE["input_tokens"]
            + int(usage_delta.get("input_tokens") or 0),
            "output_tokens": BASELINE_USAGE["output_tokens"]
            + int(usage_delta.get("output_tokens") or 0),
            "cache_hits": BASELINE_USAGE["cache_hits"],
        }
        if checkpoint.get("failed_units"):
            raise V3ExecutionError("prior R1 attempt failed; new approval required")
    else:
        expected_ledger = BASELINE_USAGE
        if _sha256_file(auxiliary["paths"]["ledger"]) != BASELINE_HASHES["ledger"]:
            raise V3ExecutionError("initial cumulative ledger SHA changed")
        if _sha256_file(auxiliary["paths"]["routing_log"]) != BASELINE_HASHES["routing_log"]:
            raise V3ExecutionError("initial routing log SHA changed")
    if _ledger_usage(auxiliary["paths"]["ledger"]) != expected_ledger:
        raise V3ExecutionError("R1 ledger/checkpoint mismatch")
    return {
        "version": "stage3a-completeness-v3-execution-r1-preflight-v1",
        "status": "valid",
        "document_id": DOCUMENT_ID,
        "approval_sha256": _sha256_file(auxiliary["paths"]["approval"]),
        **EXPECTED_HASHES,
        "approved_execution_unit_count": len(rows),
        "route_distribution": dict(route_counts),
        "existing_result_validation": old_counts,
        "parent_target_coverage": split_actual,
        "planned_serialized_input_tokens": sum(
            int(row["serialized_request_token_count"]) for row in rows
        ),
        "planned_configured_output_tokens": sum(
            int(units[row["execution_unit_id"]]["request_contract"]["configured_max_output_tokens"])
            for row in rows
        ),
        "provider_calls": 0,
        "units": rows,
    }


def _initial_checkpoint(preflight: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": "stage3a-completeness-v3-execution-r1-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "preflight_sha256": _canonical_json_hash(preflight),
        "approval_sha256": preflight["approval_sha256"],
        "r1_execution_proposal_sha256": EXPECTED_HASHES["r1_execution_proposal_sha256"],
        "canonical_request_set_sha256": EXPECTED_HASHES["canonical_request_set_sha256"],
        "completed_units": {},
        "failed_units": {},
        "usage_delta": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "provider_calls": 0,
    }


def _save_r1_result(
    *,
    path: Path,
    unit: dict[str, Any],
    response: CompletenessAuditResponse,
) -> None:
    if path.is_file():
        payload = _read_json(path)
    else:
        payload = {
            "version": "stage3a-completeness-audit-v3-execution-r1-results-v1",
            "document_id": DOCUMENT_ID,
            "immutable_snapshot_sha256": EXPECTED_HASHES["immutable_snapshot_sha256"],
            "r1_execution_proposal_sha256": EXPECTED_HASHES["r1_execution_proposal_sha256"],
            "audit_results": {},
        }
    rows = payload.get("audit_results") or {}
    unit_id = str(unit["audit_unit_id"])
    response_payload = response.model_dump(mode="json")
    record = {
        "execution_unit_id": unit_id,
        "parent_audit_unit_id": unit.get("parent_audit_unit_id"),
        "dependency_hash": unit["dependency_hash"],
        "canonical_request_sha256": unit["request_contract"]["canonical_request_sha256"],
        "response": response_payload,
        "response_sha256": _canonical_json_hash(response_payload),
    }
    if unit_id in rows and rows[unit_id] != record:
        raise V3ExecutionError(f"{unit_id}: same execution ID has different R1 payload")
    rows[unit_id] = record
    payload["audit_results"] = dict(sorted(rows.items()))
    payload["count"] = len(rows)
    _atomic_write_json(path, payload)


def _execute_units(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    preflight: dict[str, Any],
    runtime_r1: dict[str, Any],
) -> dict[str, Any]:
    r1 = runtime_r1
    units = {str(row["audit_unit_id"]): row for row in r1["execution_units"]}
    payloads = r1["execution_payloads"]
    allowed = list(r1["remaining_execution_unit_ids"])
    preflight_rows = {str(row["execution_unit_id"]): row for row in preflight["units"]}
    checkpoint_path = stage3a_dir / R1_CHECKPOINT_FILENAME
    if checkpoint_path.is_file():
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("preflight_sha256") != _canonical_json_hash(preflight):
            raise V3ExecutionError("R1 checkpoint/preflight mismatch")
    else:
        checkpoint = _initial_checkpoint(preflight)
        _atomic_write_json(checkpoint_path, checkpoint)
    routed_settings = _execution_settings(settings, stage3a_dir)
    remaining_budget = RealAPIBudget(
        max_billable_calls=CAPS["provider_calls"] - BASELINE_USAGE["provider_calls"],
        max_input_tokens=CAPS["input_tokens"] - BASELINE_USAGE["input_tokens"],
        max_output_tokens=CAPS["output_tokens"] - BASELINE_USAGE["output_tokens"],
    )
    provider = BudgetedRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        remaining_budget,
    )
    usage_delta = checkpoint.get("usage_delta") or {}
    provider.billable_calls = int(usage_delta.get("billable_calls") or 0)
    provider.input_tokens = int(usage_delta.get("input_tokens") or 0)
    provider.output_tokens = int(usage_delta.get("output_tokens") or 0)
    executor = create_routed_executor(routed_settings, provider=provider)
    result_path = stage3a_dir / R1_RESULTS_FILENAME
    for index, unit_id in enumerate(allowed, start=1):
        if unit_id in checkpoint["completed_units"]:
            continue
        unit = units[unit_id]
        payload = payloads[unit_id]
        contract, _ = build_completeness_execution_request_contract(
            settings=routed_settings,
            executor=executor,
            document_id=DOCUMENT_ID,
            unit=unit,
            payload=payload,
        )
        expected_contract = unit["request_contract"]
        if contract != expected_contract:
            raise V3ExecutionError(f"{unit_id}: request contract changed before call")
        if (
            contract["canonical_request_sha256"]
            != preflight_rows[unit_id]["canonical_request_sha256"]
        ):
            raise V3ExecutionError(f"{unit_id}: preflight request hash changed")
        context = _task_context(document_id=DOCUMENT_ID, unit=unit)
        route = _validate_route(executor=executor, context=context, unit=unit)
        messages = _messages(settings=routed_settings, payload=payload)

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
            if result.cache_hit or result.retry_count or result.fallback_used:
                raise V3ExecutionError(f"{unit_id}: cache/retry/fallback prohibited")
            response = result.parsed_result
            if response is None:
                raise V3ExecutionError(f"{unit_id}: parsed response missing")
            _save_r1_result(path=result_path, unit=unit, response=response)
            checkpoint["completed_units"][unit_id] = {
                "status": "provider_completed",
                "dependency_hash": unit["dependency_hash"],
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
                "provider_attempts": 1,
                "route_contract": route,
                "input_tokens": int(result.input_tokens or 0),
                "output_tokens": int(result.output_tokens or 0),
                "cache_hit": False,
                "retry_count": int(result.retry_count or 0),
                "split_count": 0,
            }
        except Exception as exc:
            snapshot_usage = provider.snapshot()
            attempts = snapshot_usage["billable_calls"] - usage_before["billable_calls"]
            checkpoint["failed_units"][unit_id] = {
                "status": "provider_failed" if attempts else "pre_provider_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "provider_attempts": attempts,
            }
            checkpoint["usage_delta"] = snapshot_usage
            checkpoint["provider_calls"] = snapshot_usage["billable_calls"]
            cumulative = _persist_cumulative_ledger(
                path=stage4_dir / "billable_budget_ledger.json",
                baseline=BASELINE_USAGE,
                delta=snapshot_usage,
            )
            checkpoint["cumulative_usage"] = cumulative
            _atomic_write_json(checkpoint_path, checkpoint)
            report = {
                "status": "provider_failed_closed",
                "document_id": DOCUMENT_ID,
                "failed_execution_unit": unit_id,
                "completed_execution_units": len(checkpoint["completed_units"]),
                "usage_delta": snapshot_usage,
                "cumulative_usage": cumulative,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _atomic_write_json(stage4_dir / R1_REPORT_FILENAME, report)
            return report
        snapshot_usage = provider.snapshot()
        checkpoint["usage_delta"] = snapshot_usage
        checkpoint["provider_calls"] = snapshot_usage["billable_calls"]
        cumulative = _persist_cumulative_ledger(
            path=stage4_dir / "billable_budget_ledger.json",
            baseline=BASELINE_USAGE,
            delta=snapshot_usage,
        )
        checkpoint["cumulative_usage"] = cumulative
        checkpoint["routing_log_sha256"] = _sha256_file(stage3a_dir.parent / "routing_usage.csv")
        _atomic_write_json(checkpoint_path, checkpoint)
        print(
            json.dumps(
                {
                    "execution_unit": unit_id,
                    "index": index,
                    "total": len(allowed),
                    "status": "provider_completed",
                    "model_tier": route["model_tier"],
                    "thinking_mode": route["thinking_mode"],
                    "reasoning_effort": route["reasoning_effort"],
                    "input_tokens": int(result.input_tokens or 0),
                    "output_tokens": int(result.output_tokens or 0),
                    "cumulative_usage": cumulative,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if len(checkpoint["completed_units"]) != 30:
        raise V3ExecutionError("R1 execution ended without all 30 units")
    return {
        "status": "all_execution_units_completed",
        "checkpoint": checkpoint,
        "cumulative_usage": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
    }


def _reduce_and_materialize(
    *,
    stage3a_dir: Path,
) -> tuple[dict[str, Any], Path | None]:
    r1 = _read_json(stage3a_dir / PROPOSAL_R1_FILENAME)
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_FILENAME)
    child_results = _read_json(stage3a_dir / R1_RESULTS_FILENAME).get("audit_results") or {}
    if len(child_results) != 30:
        raise V3ExecutionError("R1 reducer requires all 30 execution results")
    original = _read_json(stage3a_dir / PROPOSAL_FILENAME)
    original_units = {str(row["audit_unit_id"]): row for row in original.get("units") or []}
    original_payloads = {
        str(row["audit_unit_id"]): row
        for row in map(
            json.loads,
            (stage3a_dir / SNAPSHOT_FILENAME).read_text(encoding="utf-8").splitlines(),
        )
    }
    execution_payloads = r1["execution_payloads"]
    parent_responses: dict[str, dict[str, Any]] = {}
    reducer_rows: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []
    for mapping in parent_map.get("parents") or []:
        parent_id = str(mapping["parent_audit_unit_id"])
        child_ids = [str(value) for value in mapping["execution_unit_ids"]]
        if mapping.get("split"):
            reduced = reduce_child_results(
                parent_audit_unit_id=parent_id,
                child_ids=child_ids,
                child_payloads={child_id: execution_payloads[child_id] for child_id in child_ids},
                child_responses={
                    child_id: child_results[child_id]["response"] for child_id in child_ids
                },
            )
            response_payload = {
                "misses": reduced["misses"],
                "notes": reduced["notes"],
            }
            seen: dict[tuple[Any, ...], set[str]] = {}
            for miss in reduced["misses"]:
                key = (
                    tuple(sorted(miss.get("evidence_ids") or [])),
                    miss.get("context_pack_id"),
                    miss.get("table_id"),
                    miss.get("row_index"),
                )
                seen.setdefault(key, set()).add(str(miss.get("note") or ""))
            conflicting = [
                {"locator": list(key), "notes": sorted(notes)}
                for key, notes in seen.items()
                if len(notes) > 1
            ]
            if conflicting:
                ambiguities.append({"parent_audit_unit_id": parent_id, "conflicts": conflicting})
            reducer_rows.append(
                {
                    **reduced,
                    "response_sha256": _canonical_json_hash(response_payload),
                    "cross_child_ambiguity_count": len(conflicting),
                }
            )
        else:
            response_payload = child_results[child_ids[0]]["response"]
        response = CompletenessAuditResponse.model_validate(response_payload)
        _validate_completeness_response_projection(
            response,
            payload=original_payloads[parent_id],
        )
        parent_responses[parent_id] = response.model_dump(mode="json")
    reducer_payload = {
        "version": "stage3a-completeness-v3-execution-r1-reducer-v1",
        "document_id": DOCUMENT_ID,
        "parent_count": len(parent_responses),
        "split_parent_count": len(reducer_rows),
        "ambiguities": ambiguities,
        "parents": reducer_rows,
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / R1_REDUCER_FILENAME, reducer_payload)
    if ambiguities:
        merge_path = stage3a_dir / R1_MERGE_PROPOSAL_FILENAME
        _write_once(
            merge_path,
            {
                "version": "stage3a-completeness-v3-execution-r1-merge-proposal-v1",
                "status": "awaiting_explicit_approval",
                "document_id": DOCUMENT_ID,
                "r1_execution_proposal_sha256": EXPECTED_HASHES["r1_execution_proposal_sha256"],
                "immutable_snapshot_sha256": EXPECTED_HASHES["immutable_snapshot_sha256"],
                "ambiguities": ambiguities,
                "provider_calls": 0,
            },
        )
        return reducer_payload, merge_path
    old_path = stage3a_dir / RESULTS_FILENAME
    old_bytes = old_path.read_bytes()
    old = _read_json(old_path)
    combined = dict(old.get("audit_results") or {})
    if len(combined) != 27:
        raise V3ExecutionError("old result set changed before reconciliation")
    for parent_id, response_payload in parent_responses.items():
        unit = original_units[parent_id]
        response_hash = _canonical_json_hash(response_payload)
        record = {
            "audit_unit_id": parent_id,
            "dependency_hash": unit["dependency_hash"],
            "response": response_payload,
            "response_sha256": response_hash,
        }
        if parent_id in combined and combined[parent_id] != record:
            raise V3ExecutionError(f"{parent_id}: existing semantic result differs")
        combined[parent_id] = record
    old["audit_results"] = dict(sorted(combined.items()))
    old["count"] = len(combined)
    _atomic_write_json(old_path, old)
    if len(combined) != 55:
        old_path.write_bytes(old_bytes)
        raise V3ExecutionError(f"combined semantic result count must be 55, got {len(combined)}")
    return reducer_payload, None


def _finalize_stage3a(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    original = _read_json(stage3a_dir / PROPOSAL_FILENAME)
    old_checkpoint = _read_json(stage3a_dir / EXECUTION_CHECKPOINT_FILENAME)
    combined_checkpoint = {
        **old_checkpoint,
        "failed_units": {},
        "completed_units": dict(old_checkpoint.get("completed_units") or {}),
    }
    r1_checkpoint = _read_json(stage3a_dir / R1_CHECKPOINT_FILENAME)
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_FILENAME)
    semantic_results = _read_json(stage3a_dir / RESULTS_FILENAME)["audit_results"]
    for mapping in parent_map.get("parents") or []:
        parent_id = str(mapping["parent_audit_unit_id"])
        child_ids = [str(value) for value in mapping["execution_unit_ids"]]
        combined_checkpoint["completed_units"][parent_id] = {
            "status": "provider_completed",
            "dependency_hash": next(
                row["dependency_hash"]
                for row in original["units"]
                if row["audit_unit_id"] == parent_id
            ),
            "response_sha256": semantic_results[parent_id]["response_sha256"],
            "provider_attempts": sum(
                int(r1_checkpoint["completed_units"][child_id]["provider_attempts"])
                for child_id in child_ids
            ),
            "execution_unit_ids": child_ids,
            "route_contract": next(
                row["route_contract"]
                for row in original["units"]
                if row["audit_unit_id"] == parent_id
            ),
        }
    if len(combined_checkpoint["completed_units"]) != 55:
        raise V3ExecutionError("combined semantic checkpoint must contain 55 provider units")
    snapshot_rows = [
        json.loads(line)
        for line in (stage3a_dir / SNAPSHOT_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    _write_final_progress(
        stage3a_dir=stage3a_dir,
        proposal=original,
        checkpoint=combined_checkpoint,
        snapshot_rows=snapshot_rows,
    )
    repair_path = _repair_wave_if_needed(
        settings=settings,
        document_id=DOCUMENT_ID,
        stage3a_dir=stage3a_dir,
        proposal=original,
    )
    if repair_path is not None:
        return {
            "status": "repair_wave_requires_approval",
            "repair_wave_path": repair_path.as_posix(),
            "stage3a_finalized": False,
            "provider_calls": 0,
        }
    approval_path = stage4_dir / APPROVAL_FILENAME
    routed_settings = _execution_settings(settings, stage3a_dir)
    zero_provider = _NoCallProvider()
    zero_executor = create_routed_executor(routed_settings, provider=zero_provider)
    zero_budget = RealAPIBudget(
        max_billable_calls=1,
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    service = Stage3APipelineService(settings, executor=zero_executor)
    result = service.run(
        document_id=DOCUMENT_ID,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=zero_budget,
        budget_approval_hash=_sha256_file(approval_path),
        allow_completeness_repair=False,
        approved_completeness_provider_units=55,
        approved_completeness_plan_sha256=EXPECTED_HASHES["original_proposal_sha256"],
        approved_remaining_provider_units=0,
        approved_remaining_python_writes=0,
        approved_completeness_plan_path=stage3a_dir / PROPOSAL_FILENAME,
        strict_completeness_provider_once=False,
    )
    if result.report.status not in {"extracted", "planned"}:
        raise V3ExecutionError(f"Stage 3A finalization failed: {result.report.status}")
    validation = validate_stage3a_artifact_set(stage3a_dir)
    if not validation.get("valid"):
        raise V3ExecutionError(
            "Stage 3A artifact validation failed: " + "; ".join(validation.get("issues") or [])
        )
    protected = [
        stage4_dir / "billable_budget_ledger.json",
        stage3a_dir.parent / "routing_usage.csv",
        stage3a_dir / R1_CHECKPOINT_FILENAME,
        stage3a_dir / R1_RESULTS_FILENAME,
        stage3a_dir / "stage3a_completeness_audit_progress.json",
        stage3a_dir / "extraction_candidates.jsonl",
        stage3a_dir / "extraction_issues.jsonl",
        stage3a_dir / "extraction_coverage.json",
        stage3a_dir / "usage_report.json",
        stage3a_dir / "stage3a_report.json",
        stage3a_dir / "stage3a_checkpoint.json",
    ]
    before = {path.as_posix(): _sha256_file(path) for path in protected}
    resumed = Stage3APipelineService(
        settings,
        executor=create_routed_executor(routed_settings, provider=_NoCallProvider()),
    ).run(
        document_id=DOCUMENT_ID,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=zero_budget,
        budget_approval_hash=_sha256_file(approval_path),
        allow_completeness_repair=False,
        approved_completeness_provider_units=55,
        approved_completeness_plan_sha256=EXPECTED_HASHES["original_proposal_sha256"],
        approved_remaining_provider_units=0,
        approved_remaining_python_writes=0,
        approved_completeness_plan_path=stage3a_dir / PROPOSAL_FILENAME,
        strict_completeness_provider_once=False,
    )
    after = {path.as_posix(): _sha256_file(path) for path in protected}
    proof = {
        "resumed": resumed.resumed,
        "new_billable_calls": 0,
        "hashes_unchanged": before == after,
        "before": before,
        "after": after,
    }
    if not resumed.resumed or before != after:
        raise V3ExecutionError("Stage3A-only idempotent resume proof failed")
    return {
        "status": "stage3a_completed",
        "stage3a_finalized": True,
        "stage3a_artifact_validation": validation,
        "resume_proof": proof,
        "provider_calls": 0,
        "preflight_sha256": _canonical_json_hash(preflight),
    }


def execute_r1(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("R1 approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root / "data/real_data/literature/10_stage4b1/documents/real" / document_id
    )
    runtime_r1 = _build_artifacts(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )[PROPOSAL_R1_FILENAME]
    preflight = _preflight(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        runtime_r1=runtime_r1,
    )
    _write_once(stage3a_dir / R1_PREFLIGHT_FILENAME, preflight)
    if preflight_only:
        return {
            "status": "preflight_valid",
            "document_id": document_id,
            "provider_calls": 0,
            "preflight": preflight,
        }
    execution = _execute_units(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        preflight=preflight,
        runtime_r1=runtime_r1,
    )
    if execution["status"] != "all_execution_units_completed":
        return execution
    reducer, merge_proposal = _reduce_and_materialize(stage3a_dir=stage3a_dir)
    if merge_proposal is not None:
        report = {
            "status": "merge_repair_wave_requires_approval",
            "document_id": document_id,
            "provider_calls": execution["checkpoint"]["usage_delta"]["billable_calls"],
            "usage_delta": execution["checkpoint"]["usage_delta"],
            "cumulative_usage": execution["cumulative_usage"],
            "reducer": reducer,
            "merge_proposal_path": merge_proposal.as_posix(),
            "stage3a_finalized": False,
        }
        _atomic_write_json(stage4_dir / R1_REPORT_FILENAME, report)
        return report
    finalization = _finalize_stage3a(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        preflight=preflight,
    )
    report = {
        **finalization,
        "document_id": document_id,
        "provider_calls": execution["checkpoint"]["usage_delta"]["billable_calls"],
        "usage_delta": execution["checkpoint"]["usage_delta"],
        "cumulative_usage": execution["cumulative_usage"],
        "reducer": reducer,
        "cache_hits": 0,
        "retry_count": 0,
        "split_count": 2,
        "repair_count": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "downstream_started": False,
    }
    _atomic_write_json(stage4_dir / R1_REPORT_FILENAME, report)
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
    try:
        with RunLock(stage4_dir / "run.lock", "stage3a-completeness-v3-execution-r1"):
            report = execute_r1(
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
                0, int(usage.get("provider_calls") or 0) - BASELINE_USAGE["provider_calls"]
            ),
            "current_usage": usage,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _atomic_write_json(stage4_dir / R1_REPORT_FILENAME, report)
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"status={report['status']} provider_calls={report.get('provider_calls', 0)}")
    return 0 if report["status"] in {"preflight_valid", "stage3a_completed"} else 1


if __name__ == "__main__":
    raise SystemExit(_main())
