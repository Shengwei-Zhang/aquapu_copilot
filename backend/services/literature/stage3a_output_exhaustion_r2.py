"""Zero-provider output-feasibility remediation for Stage 3A execution R2."""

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
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CompletenessAuditResponse,
)
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _messages_hash,
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    build_route_cache_key,
    estimate_serialized_request_tokens,
    request_token_contract,
)
from backend.llm.routing.models import ThinkingMode
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3 import (
    RESULTS_FILENAME,
    SNAPSHOT_FILENAME,
)
from backend.services.literature.stage3a_completeness_v3_execution import (
    EXECUTION_CHECKPOINT_FILENAME,
    V3ExecutionError,
    _messages,
    _NoCallProvider,
    _read_json,
    _sha256_file,
    _task_context,
)
from backend.services.literature.stage3a_execution_feasibility import (
    PARENT_CHILD_FILENAME,
    PROPOSAL_R1_FILENAME,
)
from backend.services.literature.stage3a_execution_r1_recovery import (
    ADJUDICATION_FILENAME,
    RECOVERY_CHECKPOINT_FILENAME,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    R1_CHECKPOINT_FILENAME,
    R1_RESULTS_FILENAME,
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    _canonical_json_hash,
)

DOCUMENT_ID = "THS-EF260825E03E"
FAILED_EXECUTION_ID = "AUDIT-CHILD-8A1DD747E84FF847875B"
FAILED_PARENT_ID = "AUDIT-CTX-911C7A89B84CFD8B4E62"
ADJUDICATION_SHA256 = "ff1fb60ce743e158baabdb9318772d2a2b4a985592438fdde33ef090dfdb7ac1"
CANONICAL_PARENT_RESPONSE_SHA256 = (
    "17505863ca97e23aaaac797e77ae21885407b1b714147e9edf55258da7fab2a0"
)
IMMUTABLE_SNAPSHOT_SHA256 = (
    "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
)
R1_PROPOSAL_SHA256 = "6e50b56a0d71047fa33dd8fbaa0ae56d0e9c579451d00349721db43479950f43"
R1_PARENT_CHILD_SHA256 = (
    "18b2c880da4cdab96b36bfc5adc6adbfe4e7ea1cf318c1b9d02550904f8efa77"
)
BASELINE_USAGE = {
    "provider_calls": 415,
    "input_tokens": 6_353_549,
    "output_tokens": 1_758_976,
    "cache_hits": 170,
}
CURRENT_CAPS = {
    "provider_calls": 440,
    "input_tokens": 7_050_000,
    "output_tokens": 2_150_000,
}
PROTECTED_BASELINE_HASHES = {
    "ledger": "d80c99664bcb63dad4751ba132435e085332aebb68b13274203d2016b58b6050",
    "routing_log": "f514a0989748600760a1554b0b36d2d7dd0e02ccc89c62feeda3c2dc299a323f",
    "r1_checkpoint": "edf9918740ec3b641dc2a485feb94eea82982bd2140344ac3ed774bc0e6f34fc",
    "r1_results": "d4cca3f6c1953954eebf78109c6833f1add2ed07abdee464d8606b5918888582",
    "recovery_checkpoint": (
        "bf864d33b96f461d25ff4e3cbd6635356374263e7e6545ea9c18ec1c4984c6d2"
    ),
    "semantic_checkpoint": (
        "3600e8db9b67c32516d6ef781912297f668660e5c1027d38d51c60656a696934"
    ),
    "semantic_results": "ab1d565ea805a5d1fa823121c872d5775c0ec69064a8a07550144e99656d05c6",
}
FAILURE_RECORD_NAME = (
    "THS-EF260825E03E_literature_pu_extraction_completeness_audit_"
    "20260728T063849210334.json"
)
OUTPUT_DIAGNOSIS_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_output_diagnosis.json"
)
OUTPUT_FEASIBILITY_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_output_feasibility.json"
)
PROPOSAL_R2_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_proposal_revision1.json"
)
PARENT_CHILD_R2_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_parent_child_map.json"
)
REUSE_R2_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_reuse_validation.json"
)
STABILITY_R2_FILENAME = (
    "stage3a_completeness_audit_v3_execution_r2_stability_proof_revision1.json"
)
SUPERSEDED_R2_PROPOSAL_SHA256 = (
    "5904b6f965a9a2b41e183d9d4e262358259625d24837d5685db214e3ac01e73a"
)
OUTPUT_POLICY_VERSION = "stage3a-completeness-output-feasibility-v1"
R2_PLAN_VERSION = "local-projection-v3-execution-r2-output-remediation"
OUTPUT_JSON_TARGET_LIMIT = 6_000
OUTPUT_NOTE_MAX_CHARS = 64
OUTPUT_NOTES_MAX_ITEMS = 1
INPUT_BILLING_FACTOR = 1.35
RECOVERY_PROMPT_VERSION = f"{COMPLETENESS_PROMPT_VERSION}-output-r2"
OUTPUT_WRAPPER = (
    "OUTPUT FEASIBILITY CONTRACT: Return only the JSON object required by the attached "
    "schema. Do not return analysis, markdown, or prose outside JSON. Audit only targets "
    "listed in execution_output_scope.owned_targets. Return at most one miss per owned "
    f"target. Each miss note is at most {OUTPUT_NOTE_MAX_CHARS} characters. The top-level "
    f"notes list contains at most {OUTPUT_NOTES_MAX_ITEMS} item. Do not omit or alter source "
    "context, evidence, candidates, or factual decision criteria."
)


class OutputRemediationError(ValueError):
    """The zero-call output remediation failed closed."""


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _write_once(path: Path, payload: dict[str, Any]) -> bool:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise OutputRemediationError(f"write-once R2 artifact changed: {path.name}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return True


def _protected_paths(stage3a_dir: Path, stage4_dir: Path) -> dict[str, Path]:
    return {
        "ledger": stage4_dir / "billable_budget_ledger.json",
        "routing_log": stage3a_dir.parent / "routing_usage.csv",
        "r1_checkpoint": stage3a_dir / R1_CHECKPOINT_FILENAME,
        "r1_results": stage3a_dir / R1_RESULTS_FILENAME,
        "recovery_checkpoint": stage3a_dir / RECOVERY_CHECKPOINT_FILENAME,
        "semantic_checkpoint": stage3a_dir / EXECUTION_CHECKPOINT_FILENAME,
        "semantic_results": stage3a_dir / RESULTS_FILENAME,
    }


def _hash_paths(paths: dict[str, Path]) -> dict[str, str]:
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise OutputRemediationError("missing protected artifacts: " + ",".join(missing))
    return {name: _sha256_file(path) for name, path in paths.items()}


def _target_records(payload: dict[str, Any]) -> list[dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for row in payload.get("local_candidates") or []:
        target = f"candidate:{row['candidate_id']}"
        records[target] = {"target": target, "kind": "candidate"}
    for row in payload.get("local_issues") or []:
        target = f"issue:{row['issue_id']}"
        records[target] = {"target": target, "kind": "issue"}
    for evidence_id in (payload.get("current_pack") or {}).get("evidence_ids") or []:
        target = f"evidence:{evidence_id}"
        records[target] = {"target": target, "kind": "evidence"}
    for row in payload.get("tables") or []:
        target = f"table:{row['table_id']}"
        records[target] = {"target": target, "kind": "table"}
    pack_id = str((payload.get("current_pack") or {}).get("context_pack_id") or "")
    if pack_id:
        target = f"pack:{pack_id}"
        records[target] = {"target": target, "kind": "pack"}
    return [records[target] for target in sorted(records)]


def _target_counts(records: list[dict[str, str]]) -> dict[str, int]:
    counts = Counter(row["kind"] for row in records)
    kinds = ("candidate", "issue", "evidence", "table", "pack")
    return {kind: counts.get(kind, 0) for kind in kinds}


def _evidence_for_target(payload: dict[str, Any], target: str) -> str:
    evidence_ids = list((payload.get("current_pack") or {}).get("evidence_ids") or [])
    fallback = str(evidence_ids[0]) if evidence_ids else "EVD-UNAVAILABLE"
    kind, _, identifier = target.partition(":")
    if kind == "evidence":
        return identifier
    if kind == "candidate":
        for row in payload.get("local_candidates") or []:
            if str(row.get("candidate_id")) == identifier:
                values = row.get("evidence_ids") or []
                return str(values[0]) if values else fallback
    if kind == "issue":
        for row in payload.get("local_issues") or []:
            if str(row.get("issue_id")) == identifier:
                values = row.get("evidence_ids") or []
                return str(values[0]) if values else fallback
    return fallback


def worst_case_response(
    payload: dict[str, Any],
    *,
    owned_targets: list[str] | None = None,
) -> dict[str, Any]:
    """Build the bounded maximum JSON shape without using model reasoning."""

    targets = owned_targets or [row["target"] for row in _target_records(payload)]
    pack_id = str((payload.get("current_pack") or {}).get("context_pack_id") or "")
    table_ids = [str(row["table_id"]) for row in payload.get("tables") or []]
    table_id = table_ids[0] if table_ids else None
    misses = [
        {
            "evidence_ids": [_evidence_for_target(payload, target)],
            "context_pack_id": pack_id or None,
            "table_id": table_id,
            "row_index": 999_999,
            "note": "X" * OUTPUT_NOTE_MAX_CHARS,
        }
        for target in targets
    ]
    notes = ["X" * OUTPUT_NOTE_MAX_CHARS] * OUTPUT_NOTES_MAX_ITEMS
    return {"misses": misses, "notes": notes}


def output_feasibility(
    payload: dict[str, Any],
    *,
    configured_max_output_tokens: int,
    thinking_mode: str,
    owned_targets: list[str] | None = None,
) -> dict[str, Any]:
    targets = owned_targets or [row["target"] for row in _target_records(payload)]
    worst = worst_case_response(payload, owned_targets=targets)
    worst_tokens = estimate_serialized_request_tokens(worst)
    requires_split = worst_tokens > OUTPUT_JSON_TARGET_LIMIT
    return {
        "required_response_items": len(targets),
        "worst_case_json_record_count": len(targets),
        "worst_case_json_tokens": worst_tokens,
        "configured_max_output_tokens": configured_max_output_tokens,
        "output_safety_margin": configured_max_output_tokens - worst_tokens,
        "json_planning_target_tokens": OUTPUT_JSON_TARGET_LIMIT,
        "thinking_mode": thinking_mode,
        "provider_ready": not requires_split,
        "requires_output_split": requires_split,
        "estimation_contract": {
            "max_one_miss_per_owned_target": True,
            "miss_note_max_chars": OUTPUT_NOTE_MAX_CHARS,
            "top_level_notes_max_items": OUTPUT_NOTES_MAX_ITEMS,
            "reasoning_tokens_assumed_available_for_json": 0,
        },
    }


def identical_thinking_retry_prohibited(
    failure: dict[str, Any],
    *,
    proposed_thinking_mode: str,
) -> bool:
    row = failure.get("empty_completion") or {}
    exhausted = (
        row.get("finish_reason") == "length"
        and int(row.get("content_length") or 0) == 0
        and int(row.get("reasoning_content_length") or 0) > 0
        and int(row.get("provider_completion_tokens") or 0)
        >= int(row.get("configured_max_output_tokens") or 0)
    )
    historical_mode = "enabled" if row.get("thinking_enabled") else "disabled"
    return exhausted and proposed_thinking_mode == historical_mode


def require_final_content(failure: dict[str, Any]) -> str:
    """Never reinterpret reasoning metadata as the formal response."""

    row = failure.get("empty_completion") or {}
    if int(row.get("content_length") or 0) == 0:
        raise OutputRemediationError("empty final content cannot be reused")
    raise OutputRemediationError("failure artifact contains no reusable final content")


def _atomic_group_key(
    payload: dict[str, Any],
    target: str,
) -> tuple[str, ...]:
    kind, _, identifier = target.partition(":")
    candidates = {
        str(row["candidate_id"]): row for row in payload.get("local_candidates") or []
    }
    if kind == "candidate":
        row = candidates[identifier]
        dependencies = tuple(
            sorted(str(value) for value in row.get("depends_on_candidate_ids") or [])
        )
        return (
            "candidate",
            str(row.get("candidate_type") or ""),
            str(row.get("table_id") or ""),
            *dependencies,
        )
    if kind == "issue":
        for row in payload.get("local_issues") or []:
            if str(row.get("issue_id")) != identifier:
                continue
            candidate_id = str(row.get("candidate_id") or "")
            if candidate_id in candidates:
                return _atomic_group_key(payload, f"candidate:{candidate_id}")
            return ("issue", str(row.get("issue_code") or row.get("code") or ""), identifier)
    if kind == "evidence":
        linked = [
            candidate_id
            for candidate_id, row in candidates.items()
            if identifier in {str(value) for value in row.get("evidence_ids") or []}
        ]
        if len(linked) == 1:
            return _atomic_group_key(payload, f"candidate:{linked[0]}")
        return ("shared_evidence", identifier)
    return ("shared_context", kind, identifier)


def partition_output_targets(
    payload: dict[str, Any],
    *,
    partition_count: int = 2,
) -> list[list[str]]:
    """Partition owned audit targets without deleting shared semantic context."""

    if partition_count < 2:
        raise OutputRemediationError("output split requires at least two children")
    grouped: dict[tuple[str, ...], list[str]] = {}
    for row in _target_records(payload):
        target = row["target"]
        grouped.setdefault(_atomic_group_key(payload, target), []).append(target)
    bins: list[list[str]] = [[] for _ in range(partition_count)]
    for _, targets in sorted(
        grouped.items(),
        key=lambda item: (-len(item[1]), item[0]),
    ):
        destination = min(range(partition_count), key=lambda index: (len(bins[index]), index))
        bins[destination].extend(sorted(targets))
    if any(not values for values in bins):
        raise OutputRemediationError("output split created an empty child")
    flattened = [target for values in bins for target in values]
    expected = [row["target"] for row in _target_records(payload)]
    if sorted(flattened) != sorted(expected) or len(flattened) != len(set(flattened)):
        raise OutputRemediationError("output split target coverage mismatch")
    return [sorted(values) for values in bins]


def output_parent_completed(
    child_ids: list[str],
    child_results: dict[str, dict[str, Any]],
) -> bool:
    return bool(child_ids) and all(
        child_results.get(child_id, {}).get("status") == "provider_completed"
        for child_id in child_ids
    )


def _output_child_id(
    *,
    parent_execution_id: str,
    parent_dependency_hash: str,
    owned_targets: list[str],
) -> str:
    descriptor = {
        "output_policy_version": OUTPUT_POLICY_VERSION,
        "parent_execution_id": parent_execution_id,
        "parent_dependency_hash": parent_dependency_hash,
        "owned_targets": owned_targets,
    }
    digest = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    prefix = (
        "AUDIT-GRANDCHILD"
        if parent_execution_id.startswith("AUDIT-CHILD-")
        else "AUDIT-OUTCHILD"
    )
    return f"{prefix}-{digest[:20].upper()}"


def _recovery_request_contract(
    *,
    settings: Settings,
    executor: Any,
    unit: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    context = _task_context(document_id=DOCUMENT_ID, unit=unit)
    decision = executor.router.route(context).model_copy(
        update={
            "thinking_mode": ThinkingMode.DISABLED,
            "reasoning_effort": None,
            "max_retries": 0,
            "route_override": True,
            "override_reason": "output_exhaustion_r2_thinking_disabled",
            "rationale_codes": list(
                dict.fromkeys(
                    [
                        *executor.router.route(context).rationale_codes,
                        "output_exhaustion_r2",
                        "thinking_disabled_for_final_json_capacity",
                    ]
                )
            ),
        }
    )
    messages = _messages(settings=settings, payload=payload)
    messages[-1]["content"] += "\n\n" + OUTPUT_WRAPPER
    structured = _with_response_schema(messages, CompletenessAuditResponse)
    request = build_provider_request(decision, structured)
    token_contract = request_token_contract(decision, request)
    route_fingerprint = _canonical_json_hash(
        {
            "model_name": decision.model_name,
            "model_tier": decision.model_tier.value,
            "thinking_mode": decision.thinking_mode.value,
            "reasoning_effort": decision.reasoning_effort,
            "max_output_tokens": decision.max_output_tokens,
            "routing_policy_version": decision.routing_policy_version,
            "override_reason": decision.override_reason,
        }
    )
    cache_key = build_route_cache_key(
        task_type=context.task_type,
        document_id=context.document_id,
        input_content_hash=_messages_hash(messages),
        prompt_version=RECOVERY_PROMPT_VERSION,
        schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        routing_policy_version=decision.routing_policy_version,
        model_name=str(decision.model_name),
        thinking_mode=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
    )
    return {
        **token_contract,
        "canonical_request_sha256": _payload_hash(request),
        "cache_key": cache_key,
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "routing_policy_version": decision.routing_policy_version,
        "route_fingerprint_sha256": route_fingerprint,
        "prompt_version": RECOVERY_PROMPT_VERSION,
        "prompt_wrapper_sha256": hashlib.sha256(OUTPUT_WRAPPER.encode()).hexdigest(),
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "schema_sha256": _canonical_json_hash(CompletenessAuditResponse.model_json_schema()),
        "dependency_hash": unit["dependency_hash"],
    }


def _validate_baseline(
    *,
    stage3a_dir: Path,
    stage4_dir: Path,
    allowed_usage: dict[str, int] | None = None,
    allowed_changed_protected: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any]]:
    if _sha256_file(stage3a_dir / PROPOSAL_R1_FILENAME) != R1_PROPOSAL_SHA256:
        raise OutputRemediationError("R1 proposal SHA changed")
    if _sha256_file(stage3a_dir / PARENT_CHILD_FILENAME) != R1_PARENT_CHILD_SHA256:
        raise OutputRemediationError("R1 parent-child SHA changed")
    if _sha256_file(stage3a_dir / SNAPSHOT_FILENAME) != IMMUTABLE_SNAPSHOT_SHA256:
        raise OutputRemediationError("immutable snapshot SHA changed")
    if _sha256_file(stage3a_dir / ADJUDICATION_FILENAME) != ADJUDICATION_SHA256:
        raise OutputRemediationError("CTX-7DE adjudication SHA changed")
    adjudication = _read_json(stage3a_dir / ADJUDICATION_FILENAME)
    if (
        adjudication.get("canonical_parent_response_sha256")
        != CANONICAL_PARENT_RESPONSE_SHA256
        or not adjudication.get("parent_completed")
    ):
        raise OutputRemediationError("CTX-7DE canonical reducer state changed")
    paths = _protected_paths(stage3a_dir, stage4_dir)
    hashes = _hash_paths(paths)
    unexpected_changes = {
        name: digest
        for name, digest in hashes.items()
        if name not in allowed_changed_protected
        and digest != PROTECTED_BASELINE_HASHES.get(name)
    }
    if unexpected_changes:
        raise OutputRemediationError(f"protected baseline changed: {hashes}")
    ledger = _read_json(paths["ledger"])
    current = {key: int(ledger.get(key) or 0) for key in BASELINE_USAGE}
    expected_usage = allowed_usage or BASELINE_USAGE
    if current != expected_usage:
        raise OutputRemediationError(f"ledger baseline changed: {current}")
    recovery = _read_json(paths["recovery_checkpoint"])
    completed = recovery.get("completed_execution_units") or {}
    if set(completed) != {
        "AUDIT-CTX-8C1599DD0AFD3020B416",
        "AUDIT-CTX-8E08D67143E149C14BAC",
    }:
        raise OutputRemediationError("R1 recovery completed result set changed")
    failure = (recovery.get("failed_execution_units") or {}).get(FAILED_EXECUTION_ID) or {}
    if (
        failure.get("status") != "provider_failed"
        or int(failure.get("provider_attempts") or 0) != 1
    ):
        raise OutputRemediationError("8A failure state changed")
    r1_results = _read_json(paths["r1_results"]).get("audit_results") or {}
    if set(r1_results) != {
        "AUDIT-CHILD-72EB34F21FEE9679ECBE",
        "AUDIT-CHILD-2C414AFC3E3B080D1B68",
        "AUDIT-CTX-8C1599DD0AFD3020B416",
        "AUDIT-CTX-8E08D67143E149C14BAC",
    }:
        raise OutputRemediationError("R1 independent result set changed")
    return _read_json(stage3a_dir / PROPOSAL_R1_FILENAME), recovery, hashes, adjudication


def _failure_record(stage3a_dir: Path) -> tuple[dict[str, Any], Path]:
    path = stage3a_dir.parent / "provider_failures" / FAILURE_RECORD_NAME
    if not path.is_file():
        raise OutputRemediationError("8A provider failure record missing")
    payload = _read_json(path)
    row = payload.get("empty_completion") or {}
    expected = {
        "finish_reason": "length",
        "content_length": 0,
        "reasoning_content_length": 29_181,
        "provider_completion_tokens": 8_192,
        "provider_prompt_tokens": 37_168,
        "input_token_estimate": 28_629,
        "request_hash": "f5895a47540eab17a6903eb27774eb20fbd3aa76b89c4260cbc704ed17a7f29f",
    }
    for field, value in expected.items():
        if row.get(field) != value:
            raise OutputRemediationError(f"8A failure metadata changed: {field}")
    return payload, path


def _build_output_split(
    *,
    settings: Settings,
    executor: Any,
    original_unit: dict[str, Any],
    original_payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    partitions = partition_output_targets(original_payload, partition_count=2)
    children: list[dict[str, Any]] = []
    all_owned: list[str] = []
    for ordinal, owned_targets in enumerate(partitions, start=1):
        child_id = _output_child_id(
            parent_execution_id=str(original_unit["audit_unit_id"]),
            parent_dependency_hash=str(original_unit["dependency_hash"]),
            owned_targets=owned_targets,
        )
        child_payload = copy.deepcopy(original_payload)
        child_payload["audit_unit_id"] = child_id
        child_payload["execution_output_scope"] = {
            "output_policy_version": OUTPUT_POLICY_VERSION,
            "parent_execution_id": original_unit["audit_unit_id"],
            "ordinal": ordinal,
            "owned_targets": owned_targets,
            "shared_context": [
                "immutable_projection",
                "candidates",
                "issues",
                "evidence",
                "tables",
                "dependency_registry",
            ],
        }
        child_dependency_hash = _canonical_json_hash(
            {
                "parent_dependency_hash": original_unit["dependency_hash"],
                "output_policy_version": OUTPUT_POLICY_VERSION,
                "owned_targets": owned_targets,
            }
        )
        child_unit = {
            **original_unit,
            "audit_unit_id": child_id,
            "parent_execution_unit_id": original_unit["audit_unit_id"],
            "dependency_hash": child_dependency_hash,
            "status": "provider_ready_output_child",
            "original_route_contract": original_unit["route_contract"],
            "execution_output_scope": child_payload["execution_output_scope"],
        }
        contract = _recovery_request_contract(
            settings=settings,
            executor=executor,
            unit=child_unit,
            payload=child_payload,
        )
        output = output_feasibility(
            child_payload,
            configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
            thinking_mode=str(contract["thinking_mode"]),
            owned_targets=owned_targets,
        )
        if not output["provider_ready"]:
            raise OutputRemediationError(f"{child_id}: output child still exceeds target")
        if not contract["within_effective_limit"]:
            raise OutputRemediationError(f"{child_id}: output child exceeds input limit")
        child_unit["route_contract"] = {
            "model_name": contract["model_name"],
            "model_tier": contract["model_tier"],
            "thinking_mode": contract["thinking_mode"],
            "reasoning_effort": contract["reasoning_effort"],
        }
        children.append(
            {
                **child_unit,
                "request_contract": contract,
                "output_feasibility": output,
                "execution_payload": child_payload,
            }
        )
        all_owned.extend(owned_targets)
    expected = [row["target"] for row in _target_records(original_payload)]
    if sorted(all_owned) != sorted(expected) or len(all_owned) != len(set(all_owned)):
        raise OutputRemediationError("output child coverage is not exact")
    mapping = {
        "parent_execution_unit_id": original_unit["audit_unit_id"],
        "parent_dependency_hash": original_unit["dependency_hash"],
        "execution_unit_ids": [row["audit_unit_id"] for row in children],
        "target_count": len(expected),
        "owned_target_count": len(all_owned),
        "missing_targets": [],
        "duplicate_non_shared_targets": [],
        "shared_context_only": True,
        "all_children_required": True,
        "parent_completed_with_partial_children": False,
        "children": [
            {
                "execution_unit_id": row["audit_unit_id"],
                "owned_targets": row["execution_output_scope"]["owned_targets"],
                "shared_context": row["execution_output_scope"]["shared_context"],
            }
            for row in children
        ],
    }
    return children, mapping


def _build_artifacts(
    *,
    settings: Settings,
    stage3a_dir: Path,
    stage4_dir: Path,
    allowed_usage: dict[str, int] | None = None,
    allowed_changed_protected: frozenset[str] = frozenset(),
) -> dict[str, dict[str, Any]]:
    r1, recovery, protected_hashes, adjudication = _validate_baseline(
        stage3a_dir=stage3a_dir,
        stage4_dir=stage4_dir,
        allowed_usage=allowed_usage,
        allowed_changed_protected=allowed_changed_protected,
    )
    failure, failure_path = _failure_record(stage3a_dir)
    failure_row = failure["empty_completion"]
    if not identical_thinking_retry_prohibited(failure, proposed_thinking_mode="enabled"):
        raise OutputRemediationError("8A identical thinking retry was not prohibited")
    units = {str(row["audit_unit_id"]): row for row in r1["execution_units"]}
    payloads = r1["execution_payloads"]
    already_completed = {
        "AUDIT-CHILD-72EB34F21FEE9679ECBE",
        "AUDIT-CHILD-2C414AFC3E3B080D1B68",
        *set(recovery.get("completed_execution_units") or {}),
    }
    remaining_original_ids = [
        str(row["audit_unit_id"])
        for row in r1["execution_units"]
        if str(row["audit_unit_id"]) not in already_completed
        and str(row["audit_unit_id"]) != FAILED_EXECUTION_ID
    ]
    if len(remaining_original_ids) != 25:
        raise OutputRemediationError(
            f"expected 25 not-attempted units, got {len(remaining_original_ids)}"
        )
    routed_settings = _execution_settings(settings, stage3a_dir)
    executor = create_routed_executor(routed_settings, provider=_NoCallProvider())
    scan_ids = [FAILED_EXECUTION_ID, *remaining_original_ids]
    scan: list[dict[str, Any]] = []
    split_ids: list[str] = []
    for unit_id in scan_ids:
        unit = units[unit_id]
        payload = payloads[unit_id]
        contract = unit["request_contract"]
        output = output_feasibility(
            payload,
            configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
            thinking_mode=str(contract["thinking_mode"]),
        )
        historical_exhaustion = unit_id == FAILED_EXECUTION_ID
        requires_revision = bool(output["requires_output_split"] or historical_exhaustion)
        if output["requires_output_split"]:
            split_ids.append(unit_id)
        scan.append(
            {
                "execution_unit_id": unit_id,
                "status": "failed_output_exhausted" if historical_exhaustion else "not_attempted",
                "target_count": len(_target_records(payload)),
                "target_type_counts": _target_counts(_target_records(payload)),
                "route": {
                    "model_name": contract["model_name"],
                    "model_tier": contract["model_tier"],
                    "thinking_mode": contract["thinking_mode"],
                    "reasoning_effort": contract["reasoning_effort"],
                },
                "canonical_request_sha256": contract["canonical_request_sha256"],
                "dependency_hash": unit["dependency_hash"],
                "output_feasibility": output,
                "historical_output_exhaustion": historical_exhaustion,
                "risk": (
                    "confirmed_output_exhaustion"
                    if historical_exhaustion
                    else (
                        "high_worst_case_json_exceeds_target"
                        if output["requires_output_split"]
                        else "normal_bounded_json"
                    )
                ),
                "recommended_action": (
                    "deterministic_output_split_pro_thinking_disabled"
                    if requires_revision
                    else "preserve_frozen_request"
                ),
            }
        )
    if FAILED_EXECUTION_ID not in split_ids:
        raise OutputRemediationError("8A scheme A unexpectedly passed the 6000-token gate")
    execution_units: list[dict[str, Any]] = []
    execution_payloads: dict[str, dict[str, Any]] = {}
    revised_maps: list[dict[str, Any]] = []
    for unit_id in scan_ids:
        unit = units[unit_id]
        payload = payloads[unit_id]
        if unit_id in split_ids:
            children, mapping = _build_output_split(
                settings=routed_settings,
                executor=executor,
                original_unit=unit,
                original_payload=payload,
            )
            revised_maps.append(mapping)
            for child in children:
                execution_payloads[child["audit_unit_id"]] = child.pop("execution_payload")
                execution_units.append(child)
        else:
            output = output_feasibility(
                payload,
                configured_max_output_tokens=int(
                    unit["request_contract"]["configured_max_output_tokens"]
                ),
                thinking_mode=str(unit["request_contract"]["thinking_mode"]),
            )
            execution_payloads[unit_id] = payload
            execution_units.append(
                {
                    **unit,
                    "output_feasibility": output,
                }
            )
    if any(
        not row["output_feasibility"]["provider_ready"]
        for row in execution_units
    ):
        raise OutputRemediationError("R2 contains output-infeasible provider-ready request")
    route_counts = Counter(
        (
            str(row["request_contract"]["model_tier"]),
            str(row["request_contract"]["thinking_mode"]),
            str(row["request_contract"].get("reasoning_effort") or "none"),
        )
        for row in execution_units
    )
    exact_input = sum(
        int(row["request_contract"]["serialized_request_token_count"])
        for row in execution_units
    )
    configured_output = sum(
        int(row["request_contract"]["configured_max_output_tokens"])
        for row in execution_units
    )
    execution_ids = [str(row["audit_unit_id"]) for row in execution_units]
    request_set = [
        {
            "execution_unit_id": row["audit_unit_id"],
            "canonical_request_sha256": row["request_contract"]["canonical_request_sha256"],
            "serialized_request_token_count": row["request_contract"][
                "serialized_request_token_count"
            ],
            "worst_case_json_tokens": row["output_feasibility"]["worst_case_json_tokens"],
        }
        for row in execution_units
    ]
    canonical_request_set_sha = _canonical_json_hash(request_set)
    failed_payload = payloads[FAILED_EXECUTION_ID]
    failed_output = next(
        row["output_feasibility"] for row in scan if row["execution_unit_id"] == FAILED_EXECUTION_ID
    )
    diagnosis = {
        "version": "stage3a-completeness-output-exhaustion-diagnosis-v1",
        "document_id": DOCUMENT_ID,
        "failed_execution_unit_id": FAILED_EXECUTION_ID,
        "status": "confirmed_output_exhausted",
        "finish_reason": failure_row["finish_reason"],
        "content_length": failure_row["content_length"],
        "reasoning_content_length": failure_row["reasoning_content_length"],
        "billed_output_tokens": failure_row["provider_completion_tokens"],
        "route": {
            "model_name": failure_row["resolved_model"],
            "model_tier": failure_row["model_tier"],
            "thinking_mode": "enabled",
            "reasoning_effort": failure_row["thinking_level"],
        },
        "serialized_input_tokens": failure_row["input_token_estimate"],
        "billed_input_tokens": failure_row["provider_prompt_tokens"],
        "canonical_request_sha256": failure_row["request_hash"],
        "target_count": len(_target_records(failed_payload)),
        "target_type_counts": _target_counts(_target_records(failed_payload)),
        "final_response_schema": CompletenessAuditResponse.model_json_schema(),
        "worst_case_json_record_count": failed_output["worst_case_json_record_count"],
        "worst_case_json_tokens": failed_output["worst_case_json_tokens"],
        "reasoning_content_used_as_answer": False,
        "empty_content_reusable": False,
        "identical_thinking_retry_prohibited": True,
        "failure_record_path": failure_path.as_posix(),
        "failure_record_sha256": _sha256_file(failure_path),
        "provider_calls": 0,
    }
    feasibility = {
        "version": "stage3a-completeness-output-feasibility-r2-v1",
        "document_id": DOCUMENT_ID,
        "output_policy_version": OUTPUT_POLICY_VERSION,
        "json_planning_target_tokens": OUTPUT_JSON_TARGET_LIMIT,
        "scan_unit_count": len(scan),
        "failed_unit_count": 1,
        "not_attempted_unit_count": len(remaining_original_ids),
        "requires_output_split_count": len(split_ids),
        "requires_output_split_ids": split_ids,
        "units": scan,
        "provider_calls": 0,
    }
    parent_child = {
        "version": "stage3a-completeness-execution-r2-parent-child-map-v1",
        "document_id": DOCUMENT_ID,
        "output_policy_version": OUTPUT_POLICY_VERSION,
        "original_semantic_parent_unit_count": 155,
        "revised_execution_parent_count": len(revised_maps),
        "parents": revised_maps,
        "failed_parent_lineage": {
            "semantic_parent_id": FAILED_PARENT_ID,
            "failed_execution_child_id": FAILED_EXECUTION_ID,
            "sibling_execution_child_id": "AUDIT-CHILD-3A2802C38A7A657DB05F",
            "failed_child_reducer_requires_all_grandchildren": True,
            "semantic_parent_reducer_requires_both_execution_children": True,
        },
        "provider_calls": 0,
    }
    reuse = {
        "version": "stage3a-completeness-execution-r2-reuse-validation-v1",
        "document_id": DOCUMENT_ID,
        "protected_hashes": protected_hashes,
        "original_provider_result_count": 23,
        "migrated_result_count": 4,
        "ctx_7de_child_result_count": 2,
        "ctx_7de_parent_completed": True,
        "ctx_7de_adjudication_sha256": ADJUDICATION_SHA256,
        "ctx_7de_parent_response_sha256": adjudication[
            "canonical_parent_response_sha256"
        ],
        "recovery_completed_result_ids": sorted(
            (recovery.get("completed_execution_units") or {}).keys()
        ),
        "failed_result_id": FAILED_EXECUTION_ID,
        "failed_result_status": "provider_failed",
        "failed_empty_content_reused": False,
        "completed_result_invalidated_by_r2": False,
        "provider_calls": 0,
    }
    diagnosis_sha = hashlib.sha256(_canonical_bytes(diagnosis)).hexdigest()
    feasibility_sha = hashlib.sha256(_canonical_bytes(feasibility)).hexdigest()
    parent_child_sha = hashlib.sha256(_canonical_bytes(parent_child)).hexdigest()
    reuse_sha = hashlib.sha256(_canonical_bytes(reuse)).hexdigest()
    exact_attempts = len(execution_units)
    planned_input = math.ceil(exact_input * INPUT_BILLING_FACTOR)
    exact_cumulative = {
        "provider_calls": BASELINE_USAGE["provider_calls"] + exact_attempts,
        "input_tokens": BASELINE_USAGE["input_tokens"] + exact_input,
        "output_tokens": BASELINE_USAGE["output_tokens"] + configured_output,
    }
    recommended = {
        "provider_calls": exact_cumulative["provider_calls"],
        "input_tokens": BASELINE_USAGE["input_tokens"] + planned_input,
        "output_tokens": max(CURRENT_CAPS["output_tokens"], exact_cumulative["output_tokens"]),
    }
    proposal = {
        "version": "stage3a-completeness-execution-r2-output-remediation-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "document_id": DOCUMENT_ID,
        "plan_version": R2_PLAN_VERSION,
        "lineage": {
            "supersedes_write_once_proposal_sha256": SUPERSEDED_R2_PROPOSAL_SHA256,
            "supersession_reason": (
                "clarify original_route_contract versus executable route_contract"
            ),
        },
        "immutable_snapshot_sha256": IMMUTABLE_SNAPSHOT_SHA256,
        "r1_proposal_sha256": R1_PROPOSAL_SHA256,
        "r1_parent_child_map_sha256": R1_PARENT_CHILD_SHA256,
        "output_diagnosis_sha256": diagnosis_sha,
        "output_feasibility_sha256": feasibility_sha,
        "parent_child_map_sha256": parent_child_sha,
        "reuse_validation_sha256": reuse_sha,
        "baseline_usage": BASELINE_USAGE,
        "current_caps": CURRENT_CAPS,
        "completed_execution_ids": sorted(already_completed),
        "failed_execution_id": FAILED_EXECUTION_ID,
        "not_attempted_execution_ids": remaining_original_ids,
        "selected_recovery_scheme": "B_deterministic_output_split",
        "selected_scheme_reason": (
            f"scheme A worst_case_json_tokens={failed_output['worst_case_json_tokens']} "
            f"exceeds {OUTPUT_JSON_TARGET_LIMIT}"
        ),
        "revised_original_execution_ids": split_ids,
        "remaining_execution_unit_count": exact_attempts,
        "remaining_execution_unit_ids": execution_ids,
        "canonical_request_set_sha256": canonical_request_set_sha,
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
            "provider_attempts": exact_attempts,
            "serialized_input_tokens": exact_input,
            "configured_max_output_tokens": configured_output,
        },
        "input_budget_plan": {
            "billing_factor": INPUT_BILLING_FACTOR,
            "planned_input_tokens": planned_input,
        },
        "exact_cumulative_budget": exact_cumulative,
        "recommended_cumulative_budget": recommended,
        "recommended_minus_current_caps": {
            key: recommended[key] - CURRENT_CAPS[key] for key in recommended
        },
        "provider_calls": 0,
        "execution_units": execution_units,
        "execution_payloads": execution_payloads,
    }
    return {
        OUTPUT_DIAGNOSIS_FILENAME: diagnosis,
        OUTPUT_FEASIBILITY_FILENAME: feasibility,
        PARENT_CHILD_R2_FILENAME: parent_child,
        REUSE_R2_FILENAME: reuse,
        PROPOSAL_R2_FILENAME: proposal,
    }


def generate_output_remediation(
    *,
    settings: Settings,
    document_id: str,
) -> dict[str, Any]:
    if document_id != DOCUMENT_ID:
        raise OutputRemediationError("R2 output remediation is document-specific")
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / document_id
    stage4_dir = (
        settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / document_id
    )
    protected_before = _hash_paths(_protected_paths(stage3a_dir, stage4_dir))
    runs = [
        _build_artifacts(
            settings=settings,
            stage3a_dir=stage3a_dir,
            stage4_dir=stage4_dir,
        )
        for _ in range(3)
    ]
    core_names = [
        OUTPUT_DIAGNOSIS_FILENAME,
        OUTPUT_FEASIBILITY_FILENAME,
        PARENT_CHILD_R2_FILENAME,
        REUSE_R2_FILENAME,
        PROPOSAL_R2_FILENAME,
    ]
    run_hashes = [
        {
            name: hashlib.sha256(_canonical_bytes(run[name])).hexdigest()
            for name in core_names
        }
        for run in runs
    ]
    if not all(row == run_hashes[0] for row in run_hashes[1:]):
        raise OutputRemediationError("three R2 replans are not byte-stable")
    proposal = runs[0][PROPOSAL_R2_FILENAME]
    stability = {
        "version": "stage3a-completeness-execution-r2-stability-v1",
        "document_id": DOCUMENT_ID,
        "run_count": 3,
        "runs": [
            {
                "run": index,
                **hashes,
                "execution_ids_sha256": _canonical_json_hash(
                    proposal["remaining_execution_unit_ids"]
                ),
                "canonical_request_set_sha256": proposal[
                    "canonical_request_set_sha256"
                ],
                "exact_remaining_budget": proposal["exact_remaining_budget"],
                "protected_hashes": protected_before,
                "provider_calls": 0,
            }
            for index, hashes in enumerate(run_hashes, start=1)
        ],
        "all_three_identical": True,
        "provider_calls": 0,
    }
    artifacts = {**runs[0], STABILITY_R2_FILENAME: stability}
    for name, payload in artifacts.items():
        _write_once(stage3a_dir / name, payload)
    protected_after = _hash_paths(_protected_paths(stage3a_dir, stage4_dir))
    if protected_after != protected_before:
        raise OutputRemediationError("R2 planning modified protected execution state")
    return {
        "status": "awaiting_explicit_budget_approval",
        "document_id": document_id,
        "provider_calls": 0,
        "artifacts": {
            name: {
                "path": (stage3a_dir / name).as_posix(),
                "sha256": _sha256_file(stage3a_dir / name),
            }
            for name in artifacts
        },
        "proposal": proposal,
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
            "stage3a-completeness-output-exhaustion-r2-zero-call",
        ):
            report = generate_output_remediation(
                settings=settings,
                document_id=args.document_id,
            )
    except (OutputRemediationError, V3ExecutionError) as exc:
        report = {
            "status": "failed_closed",
            "document_id": args.document_id,
            "provider_calls": 0,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    if args.json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "awaiting_explicit_budget_approval" else 1


if __name__ == "__main__":
    raise SystemExit(_main())
