"""Resume the explicitly approved Stage 3A V3 execution-R1 graph."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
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
from backend.services.literature.same_locator_reducer import (
    POLICY_VERSION,
    adjudicate_same_locator,
    parent_completed,
    semantic_identity_payload,
)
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
from backend.services.literature.stage3a_execution_r1_runner import (
    CHILD_TOKEN_LIMITS,
    EXPECTED_HASHES,
    R1_CHECKPOINT_FILENAME,
    R1_RESULTS_FILENAME,
    _execution_settings,
    _save_r1_result,
    _validate_existing_27,
    _write_once,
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
APPROVAL_FILENAME = "budget_approval_stage3a_execution_r1_adjudication_r2.json"
APPROVAL_VERSION = "stage3a-completeness-v3-execution-r1-adjudication-r2"
RECOVERY_PREFLIGHT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r1_adjudication_r2_preflight.json"
)
ADJUDICATION_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r1_same_locator_adjudication_v1.json"
)
ADJUDICATED_REDUCER_FILENAME = "stage3a_completeness_audit_v3_execution_r1_adjudicated_reducer.json"
FINAL_MERGE_PROPOSAL_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r1_final_merge_proposal.json"
)
PRE_PROVIDER_REDUCER_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r1_reducer_7de_pre_resume.json"
)
PRE_PROVIDER_MERGE_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r1_reducer_7de_merge_proposal.json"
)
RECOVERY_CHECKPOINT_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r1_recovery_r1_checkpoint.json"
)
RECOVERY_REPORT_FILENAME = "stage3a_completeness_audit_v3_execution_r1_recovery_r1_report.json"
COMBINED_CHECKPOINT_FILENAME = "stage3a_completeness_audit_v3_execution_r1_combined_checkpoint.json"

RECOVERY_UNIT_ID = "AUDIT-CTX-8C1599DD0AFD3020B416"
PRE_REDUCER_PARENT_ID = "AUDIT-CTX-7DE62241F5E3B205B51C"
BASELINE_USAGE = {
    "provider_calls": 412,
    "input_tokens": 6_285_833,
    "output_tokens": 1_745_816,
    "cache_hits": 170,
}
CAPS = {
    "provider_calls": 440,
    "input_tokens": 7_050_000,
    "output_tokens": 2_150_000,
}
RECOVERY_BASELINE_HASHES = {
    "ledger": "870bda48808393c9005bb8c100fb9633835b46692db254faa7c79f8bec8c591a",
    "routing_log": "226db274143100c99e4fcfc4e1c0f66e5df85af365cb142af4bb1b9a85c62d82",
    "r1_checkpoint": "edf9918740ec3b641dc2a485feb94eea82982bd2140344ac3ed774bc0e6f34fc",
    "r1_results": "ce018cb66b6ca6fb2ca0f2e675dc48acc27bd002e88d19f5dc0301ba18dada98",
    "r1_preflight": "928b501e235e0e165d25953c8fd0bfbdcd76bc2ada7ff56cdc111684e3c962d8",
}
OLD_SEMANTIC_HASHES = {
    "results": "ab1d565ea805a5d1fa823121c872d5775c0ec69064a8a07550144e99656d05c6",
    "checkpoint": "3600e8db9b67c32516d6ef781912297f668660e5c1027d38d51c60656a696934",
    "progress": "8dc38eab82e69e506dfeee9bfb61bd03c7fc50b0f8fa03b5db9515811015fb82",
}


def _paths(stage3a_dir: Path, stage4_dir: Path) -> dict[str, Path]:
    return {
        "approval": stage4_dir / APPROVAL_FILENAME,
        "proposal_r1": stage3a_dir / PROPOSAL_R1_FILENAME,
        "feasibility": stage3a_dir / FEASIBILITY_FILENAME,
        "parent_child": stage3a_dir / PARENT_CHILD_FILENAME,
        "reuse": stage3a_dir / REUSE_R1_FILENAME,
        "stability": stage3a_dir / STABILITY_FILENAME,
        "original_proposal": stage3a_dir / PROPOSAL_FILENAME,
        "snapshot": stage3a_dir / SNAPSHOT_FILENAME,
        "old_results": stage3a_dir / RESULTS_FILENAME,
        "old_checkpoint": stage3a_dir / EXECUTION_CHECKPOINT_FILENAME,
        "old_progress": stage3a_dir / "stage3a_completeness_audit_progress.json",
        "r1_checkpoint": stage3a_dir / R1_CHECKPOINT_FILENAME,
        "r1_results": stage3a_dir / R1_RESULTS_FILENAME,
        "r1_preflight": stage3a_dir / "stage3a_completeness_audit_v3_execution_r1_preflight.json",
        "ledger": stage4_dir / "billable_budget_ledger.json",
        "routing_log": stage3a_dir.parent / "routing_usage.csv",
    }


def _reconstruct_runtime_r1(
    *,
    settings: Settings,
    stage3a_dir: Path,
) -> dict[str, Any]:
    """Rebuild planner payload insertion order without touching frozen artifacts."""

    with tempfile.TemporaryDirectory(prefix="stage3a-r1-recovery-") as temporary:
        temporary_dir = Path(temporary)
        _atomic_write_json(
            temporary_dir / "billable_budget_ledger.json",
            {
                "provider_calls": 409,
                "input_tokens": 6_147_300,
                "output_tokens": 1_732_076,
                "cache_hits": 170,
            },
        )
        artifacts = _build_artifacts(
            settings=settings,
            stage3a_dir=stage3a_dir,
            stage4_dir=temporary_dir,
        )
    return artifacts[PROPOSAL_R1_FILENAME]


def _validate_approval_and_baseline(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    paths = _paths(stage3a_dir, stage4_dir)
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise V3ExecutionError("recovery gate artifacts missing: " + ",".join(missing))
    approval = _read_json(paths["approval"])
    if (
        approval.get("approval_status") != "approved"
        or approval.get("approval_version") != APPROVAL_VERSION
        or approval.get("document_id") != DOCUMENT_ID
        or approval.get("approved_recovery_unit_id") != RECOVERY_UNIT_ID
    ):
        raise V3ExecutionError("recovery approval identity mismatch")
    expected_files = {
        "r1_execution_proposal_sha256": paths["proposal_r1"],
        "feasibility_sha256": paths["feasibility"],
        "parent_child_map_sha256": paths["parent_child"],
        "reuse_validation_sha256": paths["reuse"],
        "stability_proof_sha256": paths["stability"],
        "original_proposal_sha256": paths["original_proposal"],
        "immutable_snapshot_sha256": paths["snapshot"],
    }
    for field, path in expected_files.items():
        expected = EXPECTED_HASHES[field]
        if approval.get(field) != expected or _sha256_file(path) != expected:
            raise V3ExecutionError(f"recovery frozen SHA mismatch: {field}")
    original = _read_json(paths["original_proposal"])
    if (
        approval.get("original_dependency_set_sha256")
        != EXPECTED_HASHES["original_dependency_set_sha256"]
        or _dependency_set_sha256(original) != EXPECTED_HASHES["original_dependency_set_sha256"]
    ):
        raise V3ExecutionError("recovery dependency-set SHA mismatch")
    if (
        approval.get("canonical_request_set_sha256")
        != EXPECTED_HASHES["canonical_request_set_sha256"]
    ):
        raise V3ExecutionError("recovery canonical request-set approval mismatch")
    if approval.get("current_spent_at_approval") != BASELINE_USAGE:
        raise V3ExecutionError("recovery approval baseline usage mismatch")
    if approval.get("approved_cumulative_cap") != {
        "provider_calls": CAPS["provider_calls"],
        "input_tokens": CAPS["input_tokens"],
        "output_tokens": CAPS["output_tokens"],
    }:
        raise V3ExecutionError("recovery cumulative cap mismatch")
    current_hashes = {
        "ledger": _sha256_file(paths["ledger"]),
        "routing_log": _sha256_file(paths["routing_log"]),
        "r1_checkpoint": _sha256_file(paths["r1_checkpoint"]),
        "r1_results": _sha256_file(paths["r1_results"]),
        "r1_preflight": _sha256_file(paths["r1_preflight"]),
    }
    if current_hashes != RECOVERY_BASELINE_HASHES:
        raise V3ExecutionError(f"recovery execution baseline changed: {current_hashes}")
    old_hashes = {
        "results": _sha256_file(paths["old_results"]),
        "checkpoint": _sha256_file(paths["old_checkpoint"]),
        "progress": _sha256_file(paths["old_progress"]),
    }
    if old_hashes != OLD_SEMANTIC_HASHES:
        raise V3ExecutionError(f"old semantic artifacts changed: {old_hashes}")
    if _ledger_usage(paths["ledger"]) != BASELINE_USAGE:
        raise V3ExecutionError("recovery ledger values changed")
    first_checkpoint = _read_json(paths["r1_checkpoint"])
    if set(first_checkpoint.get("completed_units") or {}) != {
        "AUDIT-CHILD-72EB34F21FEE9679ECBE",
        "AUDIT-CHILD-2C414AFC3E3B080D1B68",
    }:
        raise V3ExecutionError("two successful child results changed")
    failure = (first_checkpoint.get("failed_units") or {}).get(RECOVERY_UNIT_ID) or {}
    if (
        failure.get("status") != "provider_failed"
        or int(failure.get("provider_attempts") or 0) != 1
    ):
        raise V3ExecutionError("recovery unit failure baseline changed")
    first_results = _read_json(paths["r1_results"]).get("audit_results") or {}
    if set(first_results) != set(first_checkpoint["completed_units"]):
        raise V3ExecutionError("two successful R1 result payloads changed")
    runtime_r1 = _reconstruct_runtime_r1(settings=settings, stage3a_dir=stage3a_dir)
    persisted_r1 = _read_json(paths["proposal_r1"])
    if set(runtime_r1) != set(persisted_r1):
        raise V3ExecutionError("runtime/persisted R1 top-level contract changed")
    return approval, original, runtime_r1


def _validate_runtime_requests(
    *,
    settings: Settings,
    stage3a_dir: Path,
    runtime_r1: dict[str, Any],
) -> dict[str, Any]:
    persisted = _read_json(stage3a_dir / PROPOSAL_R1_FILENAME)
    frozen_units = {str(row["audit_unit_id"]): row for row in persisted["execution_units"]}
    units = {str(row["audit_unit_id"]): row for row in runtime_r1["execution_units"]}
    payloads = runtime_r1["execution_payloads"]
    all_ids = list(runtime_r1["remaining_execution_unit_ids"])
    if all_ids[:3] != [
        "AUDIT-CHILD-72EB34F21FEE9679ECBE",
        "AUDIT-CHILD-2C414AFC3E3B080D1B68",
        RECOVERY_UNIT_ID,
    ]:
        raise V3ExecutionError("R1 deterministic order changed")
    remaining = all_ids[2:]
    if len(remaining) != 28 or remaining[0] != RECOVERY_UNIT_ID:
        raise V3ExecutionError("recovery remaining execution set changed")
    routed_settings = _execution_settings(settings, stage3a_dir)
    executor = create_routed_executor(routed_settings, provider=_NoCallProvider())
    rows: list[dict[str, Any]] = []
    routes: Counter[str] = Counter()
    all_request_rows: list[dict[str, Any]] = []
    for unit_id in all_ids:
        unit = units[unit_id]
        if unit["request_contract"] != frozen_units[unit_id]["request_contract"]:
            raise V3ExecutionError(f"{unit_id}: frozen request contract changed")
        payload = payloads[unit_id]
        if _canonical_json_hash(payload) != unit["dependency_hash"]:
            raise V3ExecutionError(f"{unit_id}: dependency projection changed")
        contract, _ = build_completeness_execution_request_contract(
            settings=routed_settings,
            executor=executor,
            document_id=DOCUMENT_ID,
            unit=unit,
            payload=payload,
        )
        if contract != unit["request_contract"]:
            raise V3ExecutionError(f"{unit_id}: canonical request changed")
        if not contract["within_effective_limit"] or not contract["within_planning_target"]:
            raise V3ExecutionError(f"{unit_id}: request no longer provider-ready")
        if (
            unit_id in CHILD_TOKEN_LIMITS
            and int(contract["serialized_request_token_count"]) != CHILD_TOKEN_LIMITS[unit_id]
        ):
            raise V3ExecutionError(f"{unit_id}: child token count changed")
        all_request_rows.append(
            {
                "execution_unit_id": unit_id,
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "serialized_request_token_count": contract["serialized_request_token_count"],
            }
        )
        if unit_id not in remaining:
            continue
        route = _validate_route(
            executor=executor,
            context=_task_context(document_id=DOCUMENT_ID, unit=unit),
            unit=unit,
        )
        route_key = (
            f"{route['model_tier']}/{route['thinking_mode']}/{route['reasoning_effort'] or 'none'}"
        )
        routes[route_key] += 1
        rows.append(
            {
                "execution_unit_id": unit_id,
                "dependency_hash": unit["dependency_hash"],
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "serialized_request_token_count": contract["serialized_request_token_count"],
                "configured_max_output_tokens": contract["configured_max_output_tokens"],
                "route": route,
            }
        )
    canonical_set = _canonical_json_hash(all_request_rows)
    if canonical_set != EXPECTED_HASHES["canonical_request_set_sha256"]:
        raise V3ExecutionError("full canonical request set changed during recovery")
    expected_routes = Counter({"pro/enabled/medium": 24, "flash/disabled/none": 4})
    if routes != expected_routes:
        raise V3ExecutionError(f"recovery route distribution changed: {routes}")
    return {
        "remaining_execution_unit_ids": remaining,
        "route_distribution": dict(routes),
        "remaining_serialized_input_tokens": sum(
            int(row["serialized_request_token_count"]) for row in rows
        ),
        "remaining_configured_output_tokens": sum(
            int(row["configured_max_output_tokens"]) for row in rows
        ),
        "full_canonical_request_set_sha256": canonical_set,
        "units": rows,
    }


def _cross_child_ambiguities(misses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[Any, ...], set[str]] = {}
    for miss in misses:
        key = (
            tuple(sorted(miss.get("evidence_ids") or [])),
            miss.get("context_pack_id"),
            miss.get("table_id"),
            miss.get("row_index"),
        )
        seen.setdefault(key, set()).add(str(miss.get("note") or ""))
    return [
        {"locator": list(key), "notes": sorted(notes)}
        for key, notes in seen.items()
        if len(notes) > 1
    ]


def _run_pre_provider_reducer(
    *,
    stage3a_dir: Path,
    runtime_r1: dict[str, Any],
) -> tuple[dict[str, Any], Path | None]:
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_FILENAME)
    mapping = next(
        row for row in parent_map["parents"] if row["parent_audit_unit_id"] == PRE_REDUCER_PARENT_ID
    )
    coverage = mapping["coverage"]
    if (
        coverage.get("target_count") != 172
        or coverage.get("owned_target_count") != 172
        or coverage.get("missing_targets")
        or coverage.get("duplicate_non_shared_targets")
    ):
        raise V3ExecutionError("CTX-7DE parent-child coverage is not 172/172")
    child_ids = [str(value) for value in mapping["execution_unit_ids"]]
    if child_ids != [
        "AUDIT-CHILD-72EB34F21FEE9679ECBE",
        "AUDIT-CHILD-2C414AFC3E3B080D1B68",
    ]:
        raise V3ExecutionError("CTX-7DE frozen child order changed")
    saved = _read_json(stage3a_dir / R1_RESULTS_FILENAME)["audit_results"]
    child_responses = {child_id: saved[child_id]["response"] for child_id in child_ids}
    reduced_runs = [
        reduce_child_results(
            parent_audit_unit_id=PRE_REDUCER_PARENT_ID,
            child_ids=child_ids,
            child_payloads={
                child_id: runtime_r1["execution_payloads"][child_id] for child_id in child_ids
            },
            child_responses=child_responses,
        )
        for _ in range(3)
    ]
    hashes = [_canonical_json_hash(row) for row in reduced_runs]
    if len(set(hashes)) != 1:
        raise V3ExecutionError("CTX-7DE reducer is not deterministic")
    reduced = reduced_runs[0]
    response_payload = {"misses": reduced["misses"], "notes": reduced["notes"]}
    response = CompletenessAuditResponse.model_validate(response_payload)
    original_payloads = {
        str(row["audit_unit_id"]): row
        for row in map(
            json.loads,
            (stage3a_dir / SNAPSHOT_FILENAME).read_text(encoding="utf-8").splitlines(),
        )
    }
    _validate_completeness_response_projection(
        response,
        payload=original_payloads[PRE_REDUCER_PARENT_ID],
    )
    ambiguities = _cross_child_ambiguities(reduced["misses"])
    artifact = {
        "version": "stage3a-completeness-v3-execution-r1-pre-resume-reducer-v1",
        "status": "merge_repair_required" if ambiguities else "reducer_validated",
        "document_id": DOCUMENT_ID,
        "parent_audit_unit_id": PRE_REDUCER_PARENT_ID,
        "child_execution_unit_ids": child_ids,
        "target_coverage": {
            "target_count": 172,
            "owned_target_count": 172,
            "missing_targets": [],
            "duplicate_non_shared_targets": [],
        },
        "three_run_hashes": hashes,
        "deterministic": True,
        "response": response.model_dump(mode="json"),
        "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
        "cross_child_ambiguities": ambiguities,
        "immutable_snapshot_sha256": EXPECTED_HASHES["immutable_snapshot_sha256"],
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / PRE_PROVIDER_REDUCER_FILENAME, artifact)
    if not ambiguities:
        return artifact, None
    proposal_path = stage3a_dir / PRE_PROVIDER_MERGE_FILENAME
    _write_once(
        proposal_path,
        {
            "version": "stage3a-completeness-v3-execution-r1-merge-proposal-v1",
            "status": "awaiting_explicit_approval",
            "document_id": DOCUMENT_ID,
            "parent_audit_unit_id": PRE_REDUCER_PARENT_ID,
            "reducer_response_sha256": artifact["response_sha256"],
            "ambiguities": ambiguities,
            "provider_calls": 0,
        },
    )
    return artifact, proposal_path


def _assertion_fingerprint(payload: dict[str, Any]) -> str:
    return "ASSERT-" + _canonical_json_hash(payload)[:20].upper()


def _same_locator_assertions(
    *,
    stage3a_dir: Path,
) -> dict[str, list[dict[str, Any]]]:
    results = _read_json(stage3a_dir / R1_RESULTS_FILENAME)["audit_results"]
    source_rows: list[tuple[str, dict[str, Any]]] = []
    for child_id, record in sorted(results.items()):
        for miss in record["response"].get("misses") or []:
            evidence_ids = list(miss.get("evidence_ids") or [])
            if evidence_ids in (
                ["EVD-9D9D4335A69E5A3ECD1B"],
                ["EVD-B4117BD1842305638940"],
            ):
                source_rows.append((child_id, miss))
    grouped: dict[str, list[dict[str, Any]]] = {
        "EVD-9D9D4335A69E5A3ECD1B": [],
        "EVD-B4117BD1842305638940": [],
    }
    for child_id, miss in source_rows:
        evidence_id = str(miss["evidence_ids"][0])
        note = str(miss["note"])
        base = {
            "document_id": DOCUMENT_ID,
            "canonical_evidence_representative": evidence_id,
            "child_provenance": child_id,
            "source_miss": miss,
        }
        if evidence_id == "EVD-9D9D4335A69E5A3ECD1B":
            role = "sample_mention" if "sample mention" in note.lower() else "formulation_fact"
            assertion = {
                **base,
                "semantic_role": role,
                "canonical_sample_identity": "WPU_E51_4",
                "canonical_field_code": (
                    None if role == "sample_mention" else "formulation.additive_filler_nanoparticle"
                ),
                "material_identity": "E-51",
                "raw_value": 4.0,
                "normalized_value": 4.0,
                "raw_unit": "%",
                "normalized_unit": "%",
                "value_basis": "mass",
                "speculative_language": False,
            }
        else:
            assertion = {
                **base,
                "semantic_role": "formulation_fact",
                "canonical_sample_identity": "WPU_E51_SERIES",
                "canonical_field_code": "formulation.nco_oh_ratio.reported",
                "material_identity": "R",
                "raw_value": 3.4,
                "normalized_value": 3.4,
                "raw_unit": "%",
                "normalized_unit": "%",
                "value_basis": "reported_remaining_ratio",
                "speculative_language": "possibly" in note.lower(),
            }
        fingerprint_payload = {
            key: value for key, value in assertion.items() if key not in {"assertion_fingerprint"}
        }
        assertion["assertion_fingerprint"] = _assertion_fingerprint(fingerprint_payload)
        grouped[evidence_id].append(assertion)
    if any(len(rows) != 2 for rows in grouped.values()):
        raise V3ExecutionError("expected exactly two assertions for each same locator")
    return grouped


def _run_same_locator_adjudication(
    *,
    stage3a_dir: Path,
    reducer: dict[str, Any],
) -> dict[str, Any]:
    grouped = _same_locator_assertions(stage3a_dir=stage3a_dir)

    def calculate() -> dict[str, Any]:
        adjudications: list[dict[str, Any]] = [
            {
                "evidence_id": evidence_id,
                "structured_comparison": [
                    semantic_identity_payload(assertion) for assertion in assertions
                ],
                "assertions": assertions,
                "result": adjudicate_same_locator(assertions),
            }
            for evidence_id, assertions in sorted(grouped.items())
        ]
        completed = parent_completed([row["result"] for row in adjudications])
        if not completed:
            raise V3ExecutionError("same-locator adjudication did not complete parent")
        source_response = reducer["response"]
        canonical_misses = [
            miss
            for miss in source_response["misses"]
            if (miss.get("evidence_ids") or []) != ["EVD-B4117BD1842305638940"]
        ]
        canonical_misses.append(
            {
                "evidence_ids": ["EVD-B4117BD1842305638940"],
                "context_pack_id": "CTX-7DE62241F5E3B205B51C",
                "table_id": "TBL-9D2221591494CD293A4B",
                "row_index": 7,
                "note": ("Missing reported remaining R value 3.4% for the WPU E-51 series."),
            }
        )
        canonical_response = CompletenessAuditResponse.model_validate(
            {
                "misses": canonical_misses,
                "notes": source_response["notes"],
            }
        ).model_dump(mode="json")
        return {
            "version": "stage3a-completeness-same-locator-adjudication-v1",
            "policy_version": POLICY_VERSION,
            "status": "resolved_without_provider",
            "document_id": DOCUMENT_ID,
            "parent_audit_unit_id": PRE_REDUCER_PARENT_ID,
            "parent_completed": True,
            "parent_completion_basis": {
                "target_coverage": "172/172",
                "valid_children": 2,
                "reducer_schema_valid": True,
                "all_assertions_dispositioned": True,
                "quarantine_is_execution_failure": False,
            },
            "adjudications": adjudications,
            "canonical_parent_response": canonical_response,
            "canonical_parent_response_sha256": _canonical_json_hash(canonical_response),
            "lineage": {
                "original_reducer_sha256": _sha256_file(
                    stage3a_dir / PRE_PROVIDER_REDUCER_FILENAME
                ),
                "original_merge_proposal_sha256": _sha256_file(
                    stage3a_dir / PRE_PROVIDER_MERGE_FILENAME
                ),
                "original_merge_proposal_disposition": ("resolved_without_provider"),
            },
            "provider_calls": 0,
        }

    runs = [calculate() for _ in range(3)]
    hashes = [_canonical_json_hash(run) for run in runs]
    if len(set(hashes)) != 1:
        raise V3ExecutionError("same-locator adjudication is not deterministic")
    artifact = {
        **runs[0],
        "stability_proof": {
            "run_sha256": hashes,
            "all_three_identical": True,
        },
    }
    _write_once(stage3a_dir / ADJUDICATION_FILENAME, artifact)
    return artifact


def _initial_recovery_checkpoint(
    *,
    approval_sha256: str,
    preflight_sha256: str,
    adjudication: dict[str, Any],
) -> dict[str, Any]:
    return {
        "version": "stage3a-completeness-v3-execution-r1-recovery-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "approval_sha256": approval_sha256,
        "preflight_sha256": preflight_sha256,
        "completed_execution_units": {},
        "failed_execution_units": {},
        "pre_provider_reducer": {
            "parent_audit_unit_id": PRE_REDUCER_PARENT_ID,
            "status": "completed",
            "response_sha256": adjudication["canonical_parent_response_sha256"],
            "artifact_sha256": None,
        },
        "usage_delta": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }


def _execute_remaining(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    runtime_r1: dict[str, Any],
    preflight: dict[str, Any],
    adjudication: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_path = stage3a_dir / RECOVERY_CHECKPOINT_FILENAME
    if checkpoint_path.is_file():
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("failed_execution_units"):
            raise V3ExecutionError("prior recovery attempt failed; new approval required")
    else:
        checkpoint = _initial_recovery_checkpoint(
            approval_sha256=_sha256_file(stage4_dir / APPROVAL_FILENAME),
            preflight_sha256=_canonical_json_hash(preflight),
            adjudication=adjudication,
        )
        checkpoint["pre_provider_reducer"]["artifact_sha256"] = _sha256_file(
            stage3a_dir / ADJUDICATION_FILENAME
        )
        _atomic_write_json(checkpoint_path, checkpoint)
    if checkpoint.get("preflight_sha256") != _canonical_json_hash(preflight):
        raise V3ExecutionError("recovery checkpoint/preflight mismatch")
    routed_settings = _execution_settings(settings, stage3a_dir)
    provider = BudgetedRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=CAPS["provider_calls"] - BASELINE_USAGE["provider_calls"],
            max_input_tokens=CAPS["input_tokens"] - BASELINE_USAGE["input_tokens"],
            max_output_tokens=CAPS["output_tokens"] - BASELINE_USAGE["output_tokens"],
        ),
    )
    usage_delta = checkpoint.get("usage_delta") or {}
    provider.billable_calls = int(usage_delta.get("billable_calls") or 0)
    provider.input_tokens = int(usage_delta.get("input_tokens") or 0)
    provider.output_tokens = int(usage_delta.get("output_tokens") or 0)
    executor = create_routed_executor(routed_settings, provider=provider)
    units = {str(row["audit_unit_id"]): row for row in runtime_r1["execution_units"]}
    payloads = runtime_r1["execution_payloads"]
    preflight_units = {
        str(row["execution_unit_id"]): row for row in preflight["execution"]["units"]
    }
    remaining = list(preflight["execution"]["remaining_execution_unit_ids"])
    for index, unit_id in enumerate(remaining, start=1):
        if unit_id in checkpoint["completed_execution_units"]:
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
        if (
            contract != unit["request_contract"]
            or contract["canonical_request_sha256"]
            != preflight_units[unit_id]["canonical_request_sha256"]
        ):
            raise V3ExecutionError(f"{unit_id}: request changed before recovery call")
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
            _save_r1_result(
                path=stage3a_dir / R1_RESULTS_FILENAME,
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
                "input_inflation_ratio": (billed_input / serialized if serialized else None),
                "cache_hit": False,
                "retry_count": 0,
                "split_count": 0,
            }
        except Exception as exc:
            snapshot_usage = provider.snapshot()
            attempts = snapshot_usage["billable_calls"] - usage_before["billable_calls"]
            checkpoint["failed_execution_units"][unit_id] = {
                "status": "provider_failed" if attempts else "pre_provider_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "provider_attempts": attempts,
            }
            checkpoint["usage_delta"] = snapshot_usage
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
                "completed_recovery_units": len(checkpoint["completed_execution_units"]),
                "usage_delta": snapshot_usage,
                "cumulative_usage": cumulative,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "same_locator_adjudication": adjudication,
            }
            _atomic_write_json(stage4_dir / RECOVERY_REPORT_FILENAME, report)
            return report
        snapshot_usage = provider.snapshot()
        checkpoint["usage_delta"] = snapshot_usage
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
                    "total": len(remaining),
                    "status": "provider_completed",
                    "model_tier": route["model_tier"],
                    "thinking_mode": route["thinking_mode"],
                    "reasoning_effort": route["reasoning_effort"],
                    "serialized_request_tokens": contract["serialized_request_token_count"],
                    "input_tokens": int(result.input_tokens or 0),
                    "output_tokens": int(result.output_tokens or 0),
                    "cumulative_usage": cumulative,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if len(checkpoint["completed_execution_units"]) != 28:
        raise V3ExecutionError("recovery execution ended without all 28 units")
    return {
        "status": "all_recovery_units_completed",
        "checkpoint": checkpoint,
        "cumulative_usage": _ledger_usage(stage4_dir / "billable_budget_ledger.json"),
    }


def _reduce_and_materialize_adjudicated(
    *,
    stage3a_dir: Path,
    runtime_r1: dict[str, Any],
    adjudication: dict[str, Any],
) -> tuple[dict[str, Any], Path | None]:
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_FILENAME)
    execution_results = _read_json(stage3a_dir / R1_RESULTS_FILENAME).get("audit_results") or {}
    if len(execution_results) != 30:
        raise V3ExecutionError("final reducer requires all 30 execution results")
    original = _read_json(stage3a_dir / PROPOSAL_FILENAME)
    original_units = {str(row["audit_unit_id"]): row for row in original["units"]}
    original_payloads = {
        str(row["audit_unit_id"]): row
        for row in map(
            json.loads,
            (stage3a_dir / SNAPSHOT_FILENAME).read_text(encoding="utf-8").splitlines(),
        )
    }
    parent_responses: dict[str, dict[str, Any]] = {}
    reducer_rows: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []
    for mapping in parent_map["parents"]:
        parent_id = str(mapping["parent_audit_unit_id"])
        child_ids = [str(value) for value in mapping["execution_unit_ids"]]
        if parent_id == PRE_REDUCER_PARENT_ID:
            response_payload = adjudication["canonical_parent_response"]
            reducer_rows.append(
                {
                    "parent_audit_unit_id": parent_id,
                    "status": "adjudicated_reducer_validated",
                    "child_result_count": 2,
                    "response_sha256": adjudication["canonical_parent_response_sha256"],
                    "same_locator_policy_version": POLICY_VERSION,
                    "same_locator_adjudication_sha256": _sha256_file(
                        stage3a_dir / ADJUDICATION_FILENAME
                    ),
                }
            )
        elif mapping.get("split"):
            reduced = reduce_child_results(
                parent_audit_unit_id=parent_id,
                child_ids=child_ids,
                child_payloads={
                    child_id: runtime_r1["execution_payloads"][child_id] for child_id in child_ids
                },
                child_responses={
                    child_id: execution_results[child_id]["response"] for child_id in child_ids
                },
            )
            response_payload = {
                "misses": reduced["misses"],
                "notes": reduced["notes"],
            }
            conflicts = _cross_child_ambiguities(reduced["misses"])
            if conflicts:
                ambiguities.append(
                    {
                        "parent_audit_unit_id": parent_id,
                        "conflicts": conflicts,
                    }
                )
            reducer_rows.append(
                {
                    **reduced,
                    "response_sha256": _canonical_json_hash(response_payload),
                    "cross_child_ambiguity_count": len(conflicts),
                }
            )
        else:
            response_payload = execution_results[child_ids[0]]["response"]
        response = CompletenessAuditResponse.model_validate(response_payload)
        _validate_completeness_response_projection(
            response,
            payload=original_payloads[parent_id],
        )
        parent_responses[parent_id] = response.model_dump(mode="json")
    reducer_artifact = {
        "version": "stage3a-completeness-v3-execution-r1-adjudicated-reducer-v1",
        "document_id": DOCUMENT_ID,
        "parent_count": len(parent_responses),
        "split_parent_count": len(reducer_rows),
        "same_locator_policy_version": POLICY_VERSION,
        "ambiguities": ambiguities,
        "parents": reducer_rows,
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / ADJUDICATED_REDUCER_FILENAME, reducer_artifact)
    if ambiguities:
        proposal_path = stage3a_dir / FINAL_MERGE_PROPOSAL_FILENAME
        _write_once(
            proposal_path,
            {
                "version": ("stage3a-completeness-v3-execution-r1-final-merge-proposal-v1"),
                "status": "awaiting_explicit_approval",
                "document_id": DOCUMENT_ID,
                "ambiguities": ambiguities,
                "provider_calls": 0,
            },
        )
        return reducer_artifact, proposal_path
    old_path = stage3a_dir / RESULTS_FILENAME
    old_bytes = old_path.read_bytes()
    old = _read_json(old_path)
    combined = dict(old.get("audit_results") or {})
    if len(combined) != 27:
        raise V3ExecutionError("old semantic result set changed before reconciliation")
    for parent_id, response_payload in parent_responses.items():
        record = {
            "audit_unit_id": parent_id,
            "dependency_hash": original_units[parent_id]["dependency_hash"],
            "response": response_payload,
            "response_sha256": _canonical_json_hash(response_payload),
        }
        if parent_id in combined and combined[parent_id] != record:
            raise V3ExecutionError(f"{parent_id}: semantic result differs")
        combined[parent_id] = record
    old["audit_results"] = dict(sorted(combined.items()))
    old["count"] = len(combined)
    _atomic_write_json(old_path, old)
    if len(combined) != 55:
        old_path.write_bytes(old_bytes)
        raise V3ExecutionError("combined semantic result count must be 55")
    return reducer_artifact, None


def _combined_execution_checkpoint(
    *,
    stage3a_dir: Path,
) -> dict[str, Any]:
    first = _read_json(stage3a_dir / R1_CHECKPOINT_FILENAME)
    recovery = _read_json(stage3a_dir / RECOVERY_CHECKPOINT_FILENAME)
    combined_units = dict(first.get("completed_units") or {})
    combined_units.update(recovery.get("completed_execution_units") or {})
    if len(combined_units) != 30:
        raise V3ExecutionError("combined R1 execution checkpoint must contain 30 units")
    combined = {
        "version": "stage3a-completeness-v3-execution-r1-combined-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed_execution_units": combined_units,
        "failed_execution_units": {},
        "first_wave_checkpoint_sha256": _sha256_file(stage3a_dir / R1_CHECKPOINT_FILENAME),
        "recovery_checkpoint_sha256": _sha256_file(stage3a_dir / RECOVERY_CHECKPOINT_FILENAME),
    }
    _atomic_write_json(stage3a_dir / COMBINED_CHECKPOINT_FILENAME, combined)
    return combined


def _finalize_stage3a(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    combined_execution: dict[str, Any],
) -> dict[str, Any]:
    original = _read_json(stage3a_dir / PROPOSAL_FILENAME)
    original_units = {str(row["audit_unit_id"]): row for row in original["units"]}
    semantic_results = _read_json(stage3a_dir / RESULTS_FILENAME)["audit_results"]
    old_checkpoint = _read_json(stage3a_dir / EXECUTION_CHECKPOINT_FILENAME)
    semantic_checkpoint = {
        **old_checkpoint,
        "failed_units": {},
        "completed_units": dict(old_checkpoint.get("completed_units") or {}),
    }
    parent_map = _read_json(stage3a_dir / PARENT_CHILD_FILENAME)
    execution_units = combined_execution["completed_execution_units"]
    for mapping in parent_map["parents"]:
        parent_id = str(mapping["parent_audit_unit_id"])
        child_ids = [str(value) for value in mapping["execution_unit_ids"]]
        semantic_checkpoint["completed_units"][parent_id] = {
            "status": "provider_completed",
            "dependency_hash": original_units[parent_id]["dependency_hash"],
            "response_sha256": semantic_results[parent_id]["response_sha256"],
            "provider_attempts": sum(
                int(execution_units[child_id]["provider_attempts"]) for child_id in child_ids
            ),
            "execution_unit_ids": child_ids,
            "route_contract": original_units[parent_id]["route_contract"],
        }
    if len(semantic_checkpoint["completed_units"]) != 55:
        raise V3ExecutionError("semantic checkpoint must contain 55 provider parents")
    snapshot_rows = [
        json.loads(line)
        for line in (stage3a_dir / SNAPSHOT_FILENAME).read_text(encoding="utf-8").splitlines()
    ]
    _write_final_progress(
        stage3a_dir=stage3a_dir,
        proposal=original,
        checkpoint=semantic_checkpoint,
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
    routed_settings = _execution_settings(settings, stage3a_dir)
    zero_budget = RealAPIBudget(
        max_billable_calls=1,
        max_input_tokens=1_000,
        max_output_tokens=1_000,
    )
    approval_hash = _sha256_file(stage4_dir / APPROVAL_FILENAME)

    def run_zero_call() -> Any:
        return Stage3APipelineService(
            settings,
            executor=create_routed_executor(
                routed_settings,
                provider=_NoCallProvider(),
            ),
        ).run(
            document_id=DOCUMENT_ID,
            mode="real",
            resume=True,
            allow_real_api=True,
            budget=zero_budget,
            budget_approval_hash=approval_hash,
            allow_completeness_repair=False,
            approved_completeness_provider_units=55,
            approved_completeness_plan_sha256=EXPECTED_HASHES["original_proposal_sha256"],
            approved_remaining_provider_units=0,
            approved_remaining_python_writes=0,
            approved_completeness_plan_path=stage3a_dir / PROPOSAL_FILENAME,
            strict_completeness_provider_once=False,
        )

    result = run_zero_call()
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
        stage3a_dir / RECOVERY_CHECKPOINT_FILENAME,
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
        "stage3a_finalized": True,
        "stage3a_artifact_validation": validation,
        "resume_proof": proof,
        "provider_calls": 0,
    }


def execute_recovery(
    *,
    settings: Settings,
    document_id: str,
    preflight_only: bool = False,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise V3ExecutionError("R1 recovery approval is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root / "data/real_data/literature/10_stage4b1/documents/real" / document_id
    )
    approval, original, runtime_r1 = _validate_approval_and_baseline(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
    )
    execution_gate = _validate_runtime_requests(
        settings=settings,
        stage3a_dir=stage3a_dir,
        runtime_r1=runtime_r1,
    )
    planned_input_with_factor = math.ceil(
        1.35 * int(execution_gate["remaining_serialized_input_tokens"])
    )
    if BASELINE_USAGE["input_tokens"] + planned_input_with_factor > CAPS["input_tokens"]:
        raise V3ExecutionError("1.35x recovery input plan exceeds approved cap")
    snapshot_before = _sha256_file(stage3a_dir / SNAPSHOT_FILENAME)
    reducer, merge_path = _run_pre_provider_reducer(
        stage3a_dir=stage3a_dir,
        runtime_r1=runtime_r1,
    )
    adjudication = _run_same_locator_adjudication(
        stage3a_dir=stage3a_dir,
        reducer=reducer,
    )
    if adjudication["status"] == "resolved_without_provider":
        merge_path = None
    if _sha256_file(stage3a_dir / SNAPSHOT_FILENAME) != snapshot_before:
        raise V3ExecutionError("pre-provider reducer modified immutable snapshot")
    execution_gate_after = _validate_runtime_requests(
        settings=settings,
        stage3a_dir=stage3a_dir,
        runtime_r1=runtime_r1,
    )
    if execution_gate != execution_gate_after:
        raise V3ExecutionError("pre-provider reducer changed remaining canonical requests")
    preflight = {
        "version": "stage3a-completeness-v3-execution-r1-recovery-preflight-v1",
        "status": "merge_repair_required" if merge_path else "valid",
        "document_id": document_id,
        "approval_sha256": _sha256_file(stage4_dir / APPROVAL_FILENAME),
        "approval": {
            "current_spent_at_approval": approval["current_spent_at_approval"],
            "approved_cumulative_cap": approval["approved_cumulative_cap"],
        },
        "existing_result_validation": _validate_existing_27(
            stage3a_dir=stage3a_dir,
            original=original,
        ),
        "existing_r1_success_count": 2,
        "failed_recovery_unit": RECOVERY_UNIT_ID,
        "pre_provider_reducer": reducer,
        "same_locator_adjudication": adjudication,
        "execution": execution_gate,
        "input_budget_plan": {
            "planning_factor": 1.35,
            "serialized_input_tokens": execution_gate["remaining_serialized_input_tokens"],
            "planned_input_tokens": planned_input_with_factor,
            "planned_cumulative_input_tokens": (
                BASELINE_USAGE["input_tokens"] + planned_input_with_factor
            ),
            "approved_cumulative_input_tokens": CAPS["input_tokens"],
        },
        "provider_calls": 0,
    }
    _write_once(stage3a_dir / RECOVERY_PREFLIGHT_FILENAME, preflight)
    if merge_path is not None:
        return {
            "status": "merge_repair_wave_requires_approval",
            "document_id": document_id,
            "provider_calls": 0,
            "merge_proposal_path": merge_path.as_posix(),
            "preflight": preflight,
        }
    if preflight_only:
        return {
            "status": "preflight_valid",
            "document_id": document_id,
            "provider_calls": 0,
            "preflight": preflight,
        }
    execution = _execute_remaining(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        runtime_r1=runtime_r1,
        preflight=preflight,
        adjudication=adjudication,
    )
    if execution["status"] != "all_recovery_units_completed":
        return execution
    final_reducer, merge_proposal = _reduce_and_materialize_adjudicated(
        stage3a_dir=stage3a_dir,
        runtime_r1=runtime_r1,
        adjudication=adjudication,
    )
    if merge_proposal is not None:
        report = {
            "status": "merge_repair_wave_requires_approval",
            "document_id": document_id,
            "provider_calls": execution["checkpoint"]["usage_delta"]["billable_calls"],
            "usage_delta": execution["checkpoint"]["usage_delta"],
            "cumulative_usage": execution["cumulative_usage"],
            "pre_provider_reducer": reducer,
            "final_reducer": final_reducer,
            "merge_proposal_path": merge_proposal.as_posix(),
            "stage3a_finalized": False,
        }
        _atomic_write_json(stage4_dir / RECOVERY_REPORT_FILENAME, report)
        return report
    combined = _combined_execution_checkpoint(stage3a_dir=stage3a_dir)
    finalization = _finalize_stage3a(
        settings=settings,
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        combined_execution=combined,
    )
    completed_rows = list(execution["checkpoint"]["completed_execution_units"].values())
    ratios = [
        float(row["input_inflation_ratio"])
        for row in completed_rows
        if row.get("input_inflation_ratio") is not None
    ]
    report = {
        **finalization,
        "document_id": document_id,
        "provider_calls": execution["checkpoint"]["usage_delta"]["billable_calls"],
        "usage_delta": execution["checkpoint"]["usage_delta"],
        "cumulative_usage": execution["cumulative_usage"],
        "pre_provider_reducer": reducer,
        "final_reducer": final_reducer,
        "input_inflation": {
            "unit_count": len(ratios),
            "average_ratio": sum(ratios) / len(ratios) if ratios else None,
            "maximum_ratio": max(ratios) if ratios else None,
            "minimum_ratio": min(ratios) if ratios else None,
            "future_estimation_adjustment_recommended": (bool(ratios) and max(ratios) > 1.15),
        },
        "cache_hits": 0,
        "retry_count": 0,
        "dynamic_split_count": 0,
        "repair_call_count": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "downstream_started": False,
    }
    _atomic_write_json(stage4_dir / RECOVERY_REPORT_FILENAME, report)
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
        with RunLock(
            stage4_dir / "run.lock",
            "stage3a-completeness-v3-execution-r1-recovery-r1",
        ):
            report = execute_recovery(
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
                int(usage.get("provider_calls") or 0) - BASELINE_USAGE["provider_calls"],
            ),
            "current_usage": usage,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _atomic_write_json(stage4_dir / RECOVERY_REPORT_FILENAME, report)
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"status={report['status']} provider_calls={report.get('provider_calls', 0)}")
    return 0 if report["status"] in {"preflight_valid", "stage3a_completed"} else 1


if __name__ == "__main__":
    raise SystemExit(_main())
