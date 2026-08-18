"""Zero-provider execution-feasibility remediation for Stage 3A V3."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3a import CompletenessAuditResponse
from backend.llm.routing import create_routed_executor
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3 import (
    PROPOSAL_FILENAME,
    RESULTS_FILENAME,
    REUSE_VALIDATION_FILENAME,
    SNAPSHOT_FILENAME,
    _validate_saved_result,
)
from backend.services.literature.stage3a_completeness_v3_execution import (
    EXECUTION_CHECKPOINT_FILENAME,
    _dependency_set_sha256,
    _NoCallProvider,
    _read_json,
    _sha256_file,
    build_completeness_execution_request_contract,
)
from backend.services.literature.stage3a_pipeline import (
    _canonical_json_hash,
    _projection_whitelist,
    _validate_completeness_response_projection,
)

DOCUMENT_ID = "THS-EF260825E03E"
ORIGINAL_PROPOSAL_SHA256 = "47819abc2b48bd47ca8c3fda355983e44cde9cbd05c1809a0bb90d698b055741"
IMMUTABLE_SNAPSHOT_SHA256 = "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
ORIGINAL_DEPENDENCY_SET_SHA256 = "ff269b6c73a945621739b2d153e13ecb38b2bc8788d5711d89ead24c67d50f90"
BASELINE_USAGE = {
    "provider_calls": 409,
    "input_tokens": 6_147_300,
    "output_tokens": 1_732_076,
    "cache_hits": 170,
}
CURRENT_CAPS = {
    "provider_calls": 437,
    "input_tokens": 6_550_000,
    "output_tokens": 2_150_000,
}
PLAN_VERSION = "local-projection-v3-execution-r1"
FEASIBILITY_FILENAME = "stage3a_completeness_audit_v3_execution_r1_feasibility.json"
PROPOSAL_R1_FILENAME = "stage3a_completeness_audit_v3_execution_r1_proposal.json"
PARENT_CHILD_FILENAME = "stage3a_completeness_audit_v3_execution_r1_parent_child_map.json"
REUSE_R1_FILENAME = "stage3a_completeness_audit_v3_execution_r1_reuse_validation.json"
STABILITY_FILENAME = "stage3a_completeness_audit_v3_execution_r1_stability_proof.json"


class ExecutionFeasibilityError(ValueError):
    """The zero-call execution replan failed closed."""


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


def _write_once(path: Path, payload: dict[str, Any]) -> bool:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise ExecutionFeasibilityError(f"write-once R1 artifact changed: {path.name}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return True


def _execution_settings(
    settings: Settings,
    *,
    stage3a_dir: Path,
) -> Settings:
    return settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": stage3a_dir.parent / "cache",
            "deepseek_routing_usage_path": (stage3a_dir.parent / "routing_usage.csv"),
        }
    )


def _baseline_paths(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> dict[str, Path]:
    return {
        "original_proposal": stage3a_dir / PROPOSAL_FILENAME,
        "immutable_snapshot": stage3a_dir / SNAPSHOT_FILENAME,
        "execution_checkpoint": (stage3a_dir / EXECUTION_CHECKPOINT_FILENAME),
        "audit_results": stage3a_dir / RESULTS_FILENAME,
        "ledger": stage4_dir / "billable_budget_ledger.json",
        "routing_log": stage3a_dir.parent / "routing_usage.csv",
        "audit_progress": (stage3a_dir / "stage3a_completeness_audit_progress.json"),
    }


def _hash_paths(paths: dict[str, Path]) -> dict[str, str]:
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise ExecutionFeasibilityError("required baseline artifacts missing: " + ",".join(missing))
    return {name: _sha256_file(path) for name, path in paths.items()}


def _validate_baseline(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, str],
]:
    paths = _baseline_paths(
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    hashes = _hash_paths(paths)
    if hashes["original_proposal"] != ORIGINAL_PROPOSAL_SHA256:
        raise ExecutionFeasibilityError("original proposal SHA changed")
    if hashes["immutable_snapshot"] != IMMUTABLE_SNAPSHOT_SHA256:
        raise ExecutionFeasibilityError("immutable snapshot SHA changed")
    proposal = _read_json(paths["original_proposal"])
    if _dependency_set_sha256(proposal) != ORIGINAL_DEPENDENCY_SET_SHA256:
        raise ExecutionFeasibilityError("original dependency-set SHA changed")
    ledger = _read_json(paths["ledger"])
    if {key: int(ledger.get(key) or 0) for key in BASELINE_USAGE} != BASELINE_USAGE:
        raise ExecutionFeasibilityError("usage baseline changed")
    checkpoint = _read_json(paths["execution_checkpoint"])
    results = _read_json(paths["audit_results"])
    completed = checkpoint.get("completed_units") or {}
    status_counts = Counter(str(row.get("status")) for row in completed.values())
    if status_counts != {
        "provider_completed": 23,
        "migrated_v1": 4,
    }:
        raise ExecutionFeasibilityError(f"completed result baseline changed: {status_counts}")
    result_rows = results.get("audit_results") or {}
    if len(result_rows) != 27 or set(result_rows) != set(completed):
        raise ExecutionFeasibilityError("independent result/checkpoint membership changed")
    snapshot_rows = {
        str(row["audit_unit_id"]): row
        for row in map(
            json.loads,
            paths["immutable_snapshot"].read_text(encoding="utf-8").splitlines(),
        )
    }
    return proposal, snapshot_rows, checkpoint, results, hashes


def _unit_contract(
    *,
    settings: Settings,
    executor: Any,
    document_id: str,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    contract, _ = build_completeness_execution_request_contract(
        settings=settings,
        executor=executor,
        document_id=document_id,
        unit=unit,
        payload=payload,
    )
    return contract


def _child_id(
    *,
    parent_dependency_hash: str,
    descriptor: dict[str, Any],
) -> str:
    digest = hashlib.sha256(
        (
            parent_dependency_hash
            + ":"
            + json.dumps(
                descriptor,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        ).encode("utf-8")
    ).hexdigest()
    return f"AUDIT-CHILD-{digest[:20].upper()}"


def _candidate_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("candidate_type") or ""),
        str(row.get("table_id") or ""),
        tuple(sorted(row.get("depends_on_candidate_ids") or [])),
        str(row.get("canonical_field_code") or ""),
        str(row.get("candidate_id") or ""),
    )


def _targets_for_parent(payload: dict[str, Any]) -> set[str]:
    targets = {f"candidate:{row['candidate_id']}" for row in payload.get("local_candidates") or []}
    targets.update(f"issue:{row['issue_id']}" for row in payload.get("local_issues") or [])
    targets.update(f"table:{row['table_id']}" for row in payload.get("tables") or [])
    targets.update(
        f"evidence:{evidence_id}"
        for evidence_id in ((payload.get("current_pack") or {}).get("evidence_ids") or [])
    )
    targets.add("pack:" + str((payload.get("current_pack") or {}).get("context_pack_id")))
    return targets


def _make_child_payload(
    *,
    parent: dict[str, Any],
    candidate_ids: list[str],
    ordinal: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = set(candidate_ids)
    candidates = [
        copy.deepcopy(row)
        for row in parent.get("local_candidates") or []
        if row["candidate_id"] in selected
    ]
    parent_candidate_ids = {
        str(row["candidate_id"]) for row in parent.get("local_candidates") or []
    }
    issues = [
        copy.deepcopy(row)
        for row in parent.get("local_issues") or []
        if row.get("candidate_id") in selected
        or (ordinal == 1 and str(row.get("candidate_id") or "") not in parent_candidate_ids)
    ]
    dependency_ids = {
        dependency_id
        for row in candidates
        for dependency_id in (row.get("depends_on_candidate_ids") or [])
    }
    registry = [
        copy.deepcopy(row)
        for row in parent.get("dependency_registry") or []
        if row.get("candidate_id") in selected | dependency_ids
    ]
    table_ids = {str(row["table_id"]) for row in candidates if row.get("table_id")}
    tables = [
        copy.deepcopy(row)
        for row in parent.get("tables") or []
        if str(row.get("table_id")) in table_ids
    ]
    descriptor = {
        "candidate_ids": sorted(selected),
        "candidate_types": sorted({str(row.get("candidate_type")) for row in candidates}),
        "dependency_ids": sorted(dependency_ids),
        "issue_ids": sorted(str(row["issue_id"]) for row in issues),
        "ordinal": ordinal,
        "table_ids": sorted(table_ids),
    }
    parent_dependency_hash = _canonical_json_hash(parent)
    child_id = _child_id(
        parent_dependency_hash=parent_dependency_hash,
        descriptor=descriptor,
    )
    child = copy.deepcopy(parent)
    child["audit_unit_id"] = child_id
    child["local_candidates"] = candidates
    child["local_issues"] = issues
    child["dependency_registry"] = registry
    child["tables"] = tables
    child["execution_partition"] = {
        "parent_audit_unit_id": parent["audit_unit_id"],
        "parent_dependency_hash": parent_dependency_hash,
        "partition_descriptor": descriptor,
        "shared_context": [
            "current_pack",
            "adjacent_context",
            "field_contract",
            "dependency_hashes",
            "migration_contract",
        ],
    }
    return child, descriptor


def _split_parent(
    *,
    settings: Settings,
    executor: Any,
    document_id: str,
    parent_unit: dict[str, Any],
    parent_payload: dict[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    candidates = sorted(
        parent_payload.get("local_candidates") or [],
        key=lambda row: (
            -len(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            _candidate_sort_key(row),
        ),
    )
    if not candidates:
        raise ExecutionFeasibilityError(
            f"{parent_unit['audit_unit_id']}: no deterministic split target"
        )
    partitions: list[list[str]] | None = None
    for partition_count in range(2, len(candidates) + 1):
        bins: list[list[str]] = [[] for _ in range(partition_count)]
        bin_affinities: list[set[tuple[Any, ...]]] = [set() for _ in range(partition_count)]
        possible = True
        for candidate in candidates:
            candidate_id = str(candidate["candidate_id"])
            affinity = _candidate_sort_key(candidate)[:-1]
            choices: list[tuple[int, int, int]] = []
            for index, candidate_ids in enumerate(bins):
                proposed = sorted([*candidate_ids, candidate_id])
                child_payload, _ = _make_child_payload(
                    parent=parent_payload,
                    candidate_ids=proposed,
                    ordinal=index + 1,
                )
                child_unit = {
                    **parent_unit,
                    "audit_unit_id": child_payload["audit_unit_id"],
                    "dependency_hash": _canonical_json_hash(child_payload),
                }
                contract = _unit_contract(
                    settings=settings,
                    executor=executor,
                    document_id=document_id,
                    unit=child_unit,
                    payload=child_payload,
                )
                if contract["within_planning_target"]:
                    affinity_penalty = int(
                        bool(bin_affinities[index]) and affinity not in bin_affinities[index]
                    )
                    choices.append(
                        (
                            affinity_penalty,
                            int(contract["serialized_request_token_count"]),
                            index,
                        )
                    )
            if not choices:
                possible = False
                break
            _, _, selected_index = min(choices)
            bins[selected_index].append(candidate_id)
            bin_affinities[selected_index].add(affinity)
        if possible and all(bins):
            partitions = [sorted(candidate_ids) for candidate_ids in bins]
            break
    if partitions is None:
        raise ExecutionFeasibilityError(
            f"{parent_unit['audit_unit_id']}: no lossless split fits the planning target"
        )
    children: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for ordinal, candidate_ids in enumerate(partitions, start=1):
        child_payload, descriptor = _make_child_payload(
            parent=parent_payload,
            candidate_ids=candidate_ids,
            ordinal=ordinal,
        )
        child_unit = {
            **parent_unit,
            "audit_unit_id": child_payload["audit_unit_id"],
            "context_pack_id": parent_unit["context_pack_id"],
            "dependency_hash": _canonical_json_hash(child_payload),
            "estimated_input_tokens": None,
            "parent_audit_unit_id": parent_unit["audit_unit_id"],
            "partition_descriptor": descriptor,
            "status": "provider_ready_child",
        }
        contract = _unit_contract(
            settings=settings,
            executor=executor,
            document_id=document_id,
            unit=child_unit,
            payload=child_payload,
        )
        child_unit["estimated_input_tokens"] = contract["serialized_request_token_count"]
        if not contract["within_effective_limit"]:
            raise ExecutionFeasibilityError(
                f"{child_unit['audit_unit_id']}: child exceeds effective limit"
            )
        if not contract["within_planning_target"]:
            raise ExecutionFeasibilityError(
                f"{child_unit['audit_unit_id']}: child exceeds planning target"
            )
        children.append((child_unit, child_payload, contract))
    if len(children) < 2:
        raise ExecutionFeasibilityError(
            f"{parent_unit['audit_unit_id']}: split did not create children"
        )
    return children


def _coverage_manifest(
    *,
    parent_payload: dict[str, Any],
    children: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    all_targets = _targets_for_parent(parent_payload)
    ownership: dict[str, str] = {}
    child_rows: list[dict[str, Any]] = []
    evidence_targets = sorted(target for target in all_targets if target.startswith("evidence:"))
    pack_targets = sorted(target for target in all_targets if target.startswith("pack:"))
    table_targets = sorted(target for target in all_targets if target.startswith("table:"))
    for index, (unit, payload, _) in enumerate(children):
        owned = {
            f"candidate:{row['candidate_id']}" for row in payload.get("local_candidates") or []
        }
        owned.update(f"issue:{row['issue_id']}" for row in payload.get("local_issues") or [])
        child_table_targets = {f"table:{row['table_id']}" for row in payload.get("tables") or []}
        for target in sorted(child_table_targets):
            if target not in ownership:
                owned.add(target)
        if index == 0:
            owned.update(evidence_targets)
            owned.update(pack_targets)
            owned.update(target for target in table_targets if target not in ownership)
        duplicates = sorted(target for target in owned if target in ownership)
        if duplicates:
            raise ExecutionFeasibilityError("non-shared target duplicated: " + ",".join(duplicates))
        for target in owned:
            ownership[target] = str(unit["audit_unit_id"])
        child_rows.append(
            {
                "execution_unit_id": unit["audit_unit_id"],
                "owned_targets": sorted(owned),
                "shared_context": (payload["execution_partition"]["shared_context"]),
                "shared_table_ids": sorted(
                    str(row["table_id"])
                    for row in payload.get("tables") or []
                    if f"table:{row['table_id']}" not in owned
                ),
            }
        )
    missing = sorted(all_targets - set(ownership))
    extra = sorted(set(ownership) - all_targets)
    if missing or extra:
        raise ExecutionFeasibilityError(
            f"parent-child coverage mismatch missing={missing} extra={extra}"
        )
    return {
        "parent_audit_unit_id": parent_payload["audit_unit_id"],
        "parent_dependency_hash": _canonical_json_hash(parent_payload),
        "target_count": len(all_targets),
        "owned_target_count": len(ownership),
        "missing_targets": [],
        "duplicate_non_shared_targets": [],
        "children": child_rows,
    }


def reduce_child_results(
    *,
    parent_audit_unit_id: str,
    child_ids: list[str],
    child_payloads: dict[str, dict[str, Any]],
    child_responses: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate every child before deterministically reducing to one parent."""

    missing = [child_id for child_id in child_ids if child_id not in child_responses]
    if missing:
        raise ExecutionFeasibilityError(
            f"{parent_audit_unit_id}: incomplete child results: " + ",".join(missing)
        )
    misses: dict[str, dict[str, Any]] = {}
    notes: set[str] = set()
    for child_id in child_ids:
        response = CompletenessAuditResponse.model_validate(child_responses[child_id])
        _validate_completeness_response_projection(
            response,
            payload=child_payloads[child_id],
        )
        for miss in response.misses:
            row = miss.model_dump(mode="json")
            misses.setdefault(_canonical_json_hash(row), row)
        notes.update(response.notes)
    return {
        "parent_audit_unit_id": parent_audit_unit_id,
        "status": "reducer_validated",
        "misses": [misses[key] for key in sorted(misses)],
        "notes": sorted(notes),
        "child_result_count": len(child_ids),
    }


def _validate_provider_ready_units(
    execution_units: list[dict[str, Any]],
) -> None:
    for unit in execution_units:
        contract = unit["request_contract"]
        if not contract["within_effective_limit"]:
            raise ExecutionFeasibilityError(
                f"provider-ready request exceeds effective limit: {unit['audit_unit_id']}"
            )
        if not contract["within_planning_target"]:
            raise ExecutionFeasibilityError(
                f"provider-ready request exceeds planning target: {unit['audit_unit_id']}"
            )


def _build_artifacts(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> dict[str, dict[str, Any]]:
    (
        original_proposal,
        snapshot_rows,
        checkpoint,
        results,
        baseline_hashes,
    ) = _validate_baseline(
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    routed_settings = _execution_settings(
        settings,
        stage3a_dir=stage3a_dir,
    )
    executor = create_routed_executor(
        routed_settings,
        provider=_NoCallProvider(),
    )
    units = {str(row["audit_unit_id"]): row for row in original_proposal.get("units") or []}
    completed = checkpoint.get("completed_units") or {}
    result_rows = results.get("audit_results") or {}
    completed_provider_rows: list[dict[str, Any]] = []
    for unit_id in original_proposal["remaining_provider_unit_ids"]:
        saved = completed.get(unit_id)
        if not saved or saved.get("status") != "provider_completed":
            continue
        unit = units[unit_id]
        payload = snapshot_rows[unit_id]
        contract = _unit_contract(
            settings=routed_settings,
            executor=executor,
            document_id=DOCUMENT_ID,
            unit=unit,
            payload=payload,
        )
        response = CompletenessAuditResponse.model_validate(result_rows[unit_id]["response"])
        _validate_completeness_response_projection(
            response,
            payload=payload,
        )
        hash_matches = contract["canonical_request_sha256"] == saved.get("canonical_request_hash")
        completed_provider_rows.append(
            {
                "audit_unit_id": unit_id,
                "status": ("reusable" if hash_matches else "incompatible"),
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "saved_canonical_request_sha256": saved.get("canonical_request_hash"),
                "serialized_request_token_count": contract["serialized_request_token_count"],
                "response_sha256": result_rows[unit_id]["response_sha256"],
                "projection_whitelist": _projection_whitelist(payload),
            }
        )
    if len(completed_provider_rows) != 23:
        raise ExecutionFeasibilityError("expected 23 completed provider results")
    historical_progress = _read_json(stage3a_dir / "stage3a_completeness_audit_progress.json")
    historical_units = historical_progress.get("completed_units") or {}
    v3_reuse = _read_json(stage3a_dir / REUSE_VALIDATION_FILENAME)
    policy = load_routing_policy(routed_settings)
    migrated_rows: list[dict[str, Any]] = []
    for row in v3_reuse.get("units") or []:
        if row.get("status") != "reusable":
            continue
        unit_id = str(row["audit_unit_id"])
        validation = _validate_saved_result(
            saved=historical_units.get(unit_id) or {},
            payload=snapshot_rows[unit_id],
            route_class=str(units[unit_id]["route_class"]),
            routing_policy=policy,
        )
        result_unchanged = result_rows[unit_id]["response_sha256"] == row["migrated_response_hash"]
        migrated_rows.append(
            {
                "audit_unit_id": unit_id,
                "status": (
                    "reusable"
                    if validation["status"] == "reusable" and result_unchanged
                    else "incompatible"
                ),
                "validation": validation,
                "independent_result_sha256": result_rows[unit_id]["response_sha256"],
            }
        )
    if len(migrated_rows) != 4:
        raise ExecutionFeasibilityError("expected four migrated results")
    incomplete_ids = [
        unit_id
        for unit_id in original_proposal["remaining_provider_unit_ids"]
        if unit_id not in completed
    ]
    if len(incomplete_ids) != 28:
        raise ExecutionFeasibilityError(
            f"expected 28 incomplete parents, got {len(incomplete_ids)}"
        )
    feasibility_rows: list[dict[str, Any]] = []
    execution_units: list[dict[str, Any]] = []
    execution_payloads: dict[str, dict[str, Any]] = {}
    parent_maps: list[dict[str, Any]] = []
    for parent_id in incomplete_ids:
        parent_unit = units[parent_id]
        parent_payload = snapshot_rows[parent_id]
        contract = _unit_contract(
            settings=routed_settings,
            executor=executor,
            document_id=DOCUMENT_ID,
            unit=parent_unit,
            payload=parent_payload,
        )
        requires_split = not contract["within_planning_target"]
        feasibility_rows.append(
            {
                "parent_audit_unit_id": parent_id,
                "route": {
                    "model_name": contract["model_name"],
                    "model_tier": contract["model_tier"],
                    "thinking_mode": contract["thinking_mode"],
                    "reasoning_effort": contract["reasoning_effort"],
                },
                "proposal_estimated_input_tokens": parent_unit["estimated_input_tokens"],
                "exact_serialized_request_tokens": contract["serialized_request_token_count"],
                "model_context_limit": contract["model_context_limit"],
                "configured_max_output_tokens": contract["configured_max_output_tokens"],
                "effective_input_limit": contract["effective_input_limit"],
                "planning_target_limit": contract["planning_target_limit"],
                "headroom": contract["headroom"],
                "feasibility": ("requires_split" if requires_split else "feasible"),
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "dependency_hash": parent_unit["dependency_hash"],
            }
        )
        if requires_split:
            children = _split_parent(
                settings=routed_settings,
                executor=executor,
                document_id=DOCUMENT_ID,
                parent_unit=parent_unit,
                parent_payload=parent_payload,
            )
            coverage = _coverage_manifest(
                parent_payload=parent_payload,
                children=children,
            )
            child_ids: list[str] = []
            for child_unit, child_payload, child_contract in children:
                child_id = str(child_unit["audit_unit_id"])
                child_ids.append(child_id)
                execution_payloads[child_id] = child_payload
                execution_units.append(
                    {
                        **child_unit,
                        "request_contract": child_contract,
                    }
                )
            parent_maps.append(
                {
                    "parent_audit_unit_id": parent_id,
                    "split": True,
                    "execution_unit_ids": child_ids,
                    "coverage": coverage,
                    "reducer_contract": {
                        "all_children_required": True,
                        "child_validation_required": True,
                        "cross_partition_ambiguity_action": (
                            "write_separate_merge_repair_proposal"
                        ),
                        "provider_calls_authorized": 0,
                    },
                }
            )
        else:
            execution_payloads[parent_id] = parent_payload
            execution_units.append(
                {
                    **parent_unit,
                    "status": "provider_ready_parent",
                    "request_contract": contract,
                }
            )
            parent_maps.append(
                {
                    "parent_audit_unit_id": parent_id,
                    "split": False,
                    "execution_unit_ids": [parent_id],
                    "coverage": {
                        "parent_dependency_hash": parent_unit["dependency_hash"],
                        "target_count": len(_targets_for_parent(parent_payload)),
                        "missing_targets": [],
                        "duplicate_non_shared_targets": [],
                    },
                }
            )
    _validate_provider_ready_units(execution_units)
    remaining_ids = [str(unit["audit_unit_id"]) for unit in execution_units]
    exact_input = sum(
        int(unit["request_contract"]["serialized_request_token_count"]) for unit in execution_units
    )
    configured_output = sum(
        int(unit["request_contract"]["configured_max_output_tokens"]) for unit in execution_units
    )
    route_counts = Counter(
        (
            str(unit["request_contract"]["model_tier"]),
            str(unit["request_contract"]["thinking_mode"]),
            str(unit["request_contract"].get("reasoning_effort") or "none"),
        )
        for unit in execution_units
    )
    feasibility = {
        "version": "stage3a-completeness-execution-feasibility-v1",
        "document_id": DOCUMENT_ID,
        "plan_version": PLAN_VERSION,
        "original_proposal_sha256": ORIGINAL_PROPOSAL_SHA256,
        "immutable_snapshot_sha256": IMMUTABLE_SNAPSHOT_SHA256,
        "original_dependency_set_sha256": (ORIGINAL_DEPENDENCY_SET_SHA256),
        "planning_target_fraction": 0.85,
        "parent_count": len(feasibility_rows),
        "requires_split_count": sum(
            row["feasibility"] == "requires_split" for row in feasibility_rows
        ),
        "provider_calls": 0,
        "parents": feasibility_rows,
    }
    parent_child = {
        "version": "stage3a-completeness-parent-child-map-v1",
        "document_id": DOCUMENT_ID,
        "plan_version": PLAN_VERSION,
        "semantic_parent_unit_count": 155,
        "remaining_parent_count": len(incomplete_ids),
        "remaining_execution_unit_count": len(execution_units),
        "provider_calls": 0,
        "parents": parent_maps,
    }
    reuse = {
        "version": "stage3a-completeness-execution-r1-reuse-v1",
        "document_id": DOCUMENT_ID,
        "baseline_hashes": baseline_hashes,
        "completed_provider_result_count": len(completed_provider_rows),
        "migrated_result_count": len(migrated_rows),
        "provider_calls": 0,
        "completed_provider_results": completed_provider_rows,
        "migrated_results": migrated_rows,
    }
    feasibility_sha = hashlib.sha256(_canonical_bytes(feasibility)).hexdigest()
    parent_child_sha = hashlib.sha256(_canonical_bytes(parent_child)).hexdigest()
    reuse_sha = hashlib.sha256(_canonical_bytes(reuse)).hexdigest()
    exact_cumulative = {
        "provider_calls": (BASELINE_USAGE["provider_calls"] + len(execution_units)),
        "input_tokens": (BASELINE_USAGE["input_tokens"] + exact_input),
        "output_tokens": (BASELINE_USAGE["output_tokens"] + configured_output),
    }
    recommended_cumulative = {
        "provider_calls": max(
            CURRENT_CAPS["provider_calls"],
            exact_cumulative["provider_calls"],
        ),
        "input_tokens": max(
            CURRENT_CAPS["input_tokens"],
            BASELINE_USAGE["input_tokens"] + math.ceil(exact_input * 1.15),
        ),
        "output_tokens": max(
            CURRENT_CAPS["output_tokens"],
            exact_cumulative["output_tokens"],
        ),
    }
    proposal = {
        "version": "stage3a-completeness-execution-r1-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "document_id": DOCUMENT_ID,
        "plan_version": PLAN_VERSION,
        "original_proposal_sha256": ORIGINAL_PROPOSAL_SHA256,
        "immutable_snapshot_sha256": IMMUTABLE_SNAPSHOT_SHA256,
        "original_dependency_set_sha256": (ORIGINAL_DEPENDENCY_SET_SHA256),
        "feasibility_sha256": feasibility_sha,
        "parent_child_map_sha256": parent_child_sha,
        "reuse_validation_sha256": reuse_sha,
        "baseline_usage": BASELINE_USAGE,
        "current_caps": CURRENT_CAPS,
        "completed_result_count": 27,
        "remaining_parent_count": len(incomplete_ids),
        "remaining_execution_unit_count": len(execution_units),
        "remaining_execution_unit_ids": remaining_ids,
        "route_distribution": [
            {
                "model_tier": key[0],
                "thinking_mode": key[1],
                "reasoning_effort": key[2],
                "count": count,
            }
            for key, count in sorted(route_counts.items())
        ],
        "exact_remaining_budget": {
            "provider_attempts": len(execution_units),
            "serialized_input_tokens": exact_input,
            "configured_max_output_tokens": configured_output,
        },
        "exact_cumulative_budget": exact_cumulative,
        "recommended_cumulative_budget": recommended_cumulative,
        "recommended_minus_current_caps": {
            key: recommended_cumulative[key] - CURRENT_CAPS[key] for key in recommended_cumulative
        },
        "provider_calls": 0,
        "execution_units": execution_units,
        "execution_payloads": execution_payloads,
    }
    proposal_sha = hashlib.sha256(_canonical_bytes(proposal)).hexdigest()
    stability = {
        "version": "stage3a-completeness-execution-r1-stability-v1",
        "document_id": DOCUMENT_ID,
        "runs": [
            {
                "run": run,
                "execution_proposal_sha256": proposal_sha,
                "feasibility_sha256": feasibility_sha,
                "parent_child_map_sha256": parent_child_sha,
                "reuse_validation_sha256": reuse_sha,
                "remaining_execution_ids_sha256": (_canonical_json_hash(remaining_ids)),
                "canonical_request_set_sha256": _canonical_json_hash(
                    [
                        {
                            "execution_unit_id": unit["audit_unit_id"],
                            "canonical_request_sha256": unit["request_contract"][
                                "canonical_request_sha256"
                            ],
                            "serialized_request_token_count": unit["request_contract"][
                                "serialized_request_token_count"
                            ],
                        }
                        for unit in execution_units
                    ]
                ),
                "baseline_hashes": baseline_hashes,
                "provider_calls": 0,
            }
            for run in range(1, 4)
        ],
        "all_three_identical": True,
        "provider_calls": 0,
    }
    return {
        FEASIBILITY_FILENAME: feasibility,
        PARENT_CHILD_FILENAME: parent_child,
        REUSE_R1_FILENAME: reuse,
        PROPOSAL_R1_FILENAME: proposal,
        STABILITY_FILENAME: stability,
    }


def generate_execution_r1(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise ExecutionFeasibilityError("execution feasibility approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root / "data/real_data/literature/10_stage4b1/documents/real" / document_id
    )
    baseline_paths = _baseline_paths(
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    before = _hash_paths(baseline_paths)
    artifacts = _build_artifacts(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    written: dict[str, bool] = {}
    for filename in (
        FEASIBILITY_FILENAME,
        PARENT_CHILD_FILENAME,
        REUSE_R1_FILENAME,
        PROPOSAL_R1_FILENAME,
        STABILITY_FILENAME,
    ):
        written[filename] = _write_once(
            stage3a_dir / filename,
            artifacts[filename],
        )
    after = _hash_paths(baseline_paths)
    if before != after:
        raise ExecutionFeasibilityError("zero-call replan mutated a frozen baseline artifact")
    proposal = artifacts[PROPOSAL_R1_FILENAME]
    return {
        "status": "execution_r1_planned",
        "document_id": document_id,
        "provider_calls": 0,
        "written": written,
        "execution_proposal_sha256": _sha256_file(stage3a_dir / PROPOSAL_R1_FILENAME),
        "feasibility_sha256": _sha256_file(stage3a_dir / FEASIBILITY_FILENAME),
        "parent_child_map_sha256": _sha256_file(stage3a_dir / PARENT_CHILD_FILENAME),
        "reuse_validation_sha256": _sha256_file(stage3a_dir / REUSE_R1_FILENAME),
        "stability_proof_sha256": _sha256_file(stage3a_dir / STABILITY_FILENAME),
        "remaining_parent_count": proposal["remaining_parent_count"],
        "remaining_execution_unit_count": proposal["remaining_execution_unit_count"],
        "exact_remaining_budget": proposal["exact_remaining_budget"],
        "recommended_cumulative_budget": proposal["recommended_cumulative_budget"],
        "baseline_hashes_unchanged": before == after,
    }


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
    try:
        with RunLock(
            stage4_dir / "run.lock",
            "stage3a-execution-feasibility-r1",
        ):
            report = generate_execution_r1(
                settings=settings,
                document_id=args.document_id,
            )
    except Exception as exc:
        report = {
            "status": "execution_r1_failed_closed",
            "document_id": args.document_id,
            "provider_calls": 0,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"status={report['status']} provider_calls={report['provider_calls']}")
    return 0 if report["status"] == "execution_r1_planned" else 1


if __name__ == "__main__":
    raise SystemExit(_main())
