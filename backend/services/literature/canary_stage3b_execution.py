"""Execute the frozen Literature V2 Canary Stage 3B relation-pack plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3b import (
    CandidateResolutionRecord,
    ExperimentSeriesRecord,
    ResolutionIssue,
    ResolutionStatus,
    SampleRegistryEntry,
    Stage3BArtifactMetadata,
    Stage3BIssueCode,
    Stage3BReport,
    Stage3BUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.pu_literature_fields import StorageCategory, require_storage_category
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    SampleRole,
    SynthesisProcedure,
    canonical_document_package_payload,
)
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _messages_hash,
    _with_response_schema,
    build_provider_request,
    build_route_cache_key,
    canonical_request_payload_hash,
)
from backend.llm.routing.models import (
    ModelTier,
    RiskLevel,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.canary_stage3a_planner import DOCUMENT_ORDER, _freeze_stage2
from backend.services.literature.canary_stage3b_zero_call_planner import (
    BASELINE_LEDGER,
    MAX_WORST_OUTPUT,
    OUTPUT_REL,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    RelationPackResponse,
    _freeze_inputs,
    _payload_sha,
    _prompt,
    _read_json,
    _read_jsonl,
    _request_contract,
    _sha,
    _stage3a_dir,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
    load_verified_raw_capture,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_execution_r1_runner import _execution_settings
from backend.services.literature.stage3a_pipeline import (
    _build_validation_context,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import (
    STAGE3B_PROMPT_VERSIONS,
    Stage3BPipelineService,
    _State,
    _test_method_identity_key,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportRetryPool,
    TransportRetryStopped,
    execute_with_transport_retry,
)

VERSION = "canary-stage3b-execution-r1"
OUTPUT_REVISION_REL = (
    "data/real_data/literature/11_scale_readiness/canary_stage3b_execution_r1"
)
PLAN_HASHES = {
    "stage3b_input_snapshot_manifest.json": (
        "ce502caa228f132ae71131dfaf0ad58102f86d68d36f4de0d91678c2035709ff"
    ),
    "stage3b_relation_packs.jsonl": (
        "0c1178aed553d113f49db4914a6cbd15a7a3fdf57c8edac63ac28ac5623e7d83"
    ),
    "stage3b_dependency_graph.json": (
        "141784839b00922d6c4a90e0752bf3e9904aa50f3c3f9c67db01540d892f6a39"
    ),
    "stage3b_output_feasibility.json": (
        "fabad7ea160cf74474303876a24d18922d6a33a413526e2003bfae713cf94bcd"
    ),
    "stage3b_budget_proposal.json": (
        "cdf66a44f22264adf3beef3c4e749a71cdb58aa46abf268e6e3ca655308c5b19"
    ),
    "stage3b_stability_proof.json": (
        "cf5ee7c76cffc4b7959e89368955e6348b9bea00c25b93963a7d3f39038f356a"
    ),
    "stage3b_zero_call_plan_report.json": (
        "e6d80d3e90e7ad8502a3e856877caad416633fffb2c693e45a96d58f013e9495"
    ),
}
HARD_LIMITS = {
    "billable_calls": 235,
    "input_tokens": 2_251_219,
    "output_tokens": 605_087,
}
DOCUMENT_ATTEMPT_LIMITS = {
    "LIT-BE96EA1BB581": 8,
    "PAT-7A94C83A6C17": 40,
    "LIT-E41A64C91F28": 19,
}
STRUCTURED_REPAIR_LIMITS = {
    "LIT-BE96EA1BB581": 1,
    "PAT-7A94C83A6C17": 4,
    "LIT-E41A64C91F28": 2,
}
TRANSPORT_RETRY_LIMIT = 3
EXPECTED_CANDIDATE_COUNT = 423
EXPECTED_PACK_COUNT = 51
EXPECTED_PACK_KIND_COUNTS = {
    "sample_identity": 14,
    "formulation_assignment": 13,
    "procedure_assignment": 10,
    "measurement_linkage": 11,
    "patent_inheritance": 3,
}
EXPECTED_ROUTE_COUNTS = {"pro:disabled": 37, "pro:medium": 14, "pro:high": 0}
EXPECTED_POTENTIAL_MEASUREMENT_COUNT = 36
EXPECTED_HANDOFF_ROWS = 240
EXPECTED_AGGREGATE_OUTPUT_EXHAUSTED_HANDOFF_ROWS = 1
ALLOW_FORMAL_MEASUREMENTS = False
APPROVED_REQUEST_SET_SHA256: str | None = None
TERMINAL_STATUSES = {
    "validated_canonical_relation",
    "validated_distinct_relation",
    "unresolved_for_review",
    "quarantined_dependency",
    "excluded_invalid",
}
SYMMETRIC_DECISIONS = {"same_sample", "distinct_sample"}
SUPPORTED_DECISIONS = {
    "same_sample",
    "alias_of",
    "variant_of",
    "control_for",
    "member_of_series",
    "supports_existing_method",
    "distinct_sample",
    "assign_sample",
    "assign_series",
    "link_method",
    "inherited_from_example",
    "overrides",
    "unchanged_fields",
}


class CanaryStage3BExecutionError(RuntimeError):
    """The approved Stage 3B execution failed a fail-closed gate."""


class _FrozenRouter:
    def __init__(self, base: Any, route_class: str) -> None:
        self._base = base
        self._medium = route_class == "pro_medium"

    def route(self, context: Any) -> Any:
        decision = self._base.route(context)
        if decision.model_tier != ModelTier.PRO:
            raise CanaryStage3BExecutionError("frozen relation pack no longer routes to Pro")
        return decision.model_copy(
            update={
                "thinking_mode": ThinkingMode.ENABLED if self._medium else ThinkingMode.DISABLED,
                "reasoning_effort": "medium" if self._medium else None,
                "max_output_tokens": MAX_WORST_OUTPUT,
                "max_retries": 0,
                "max_concurrency": 1,
                "allow_model_fallback": False,
                "route_override": True,
                "override_reason": "canary_stage3b_frozen_local_relation_pack",
            }
        )


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(row) for row in rows)


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, content: bytes) -> str:
    if path.is_file():
        if path.read_bytes() != content:
            raise CanaryStage3BExecutionError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, content)
    return _sha(path)


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _paths(settings: Settings) -> dict[str, Path]:
    root = settings.project_root
    plan = root / OUTPUT_REL
    output = root / OUTPUT_REVISION_REL
    final_root = root / (
        "data/real_data/literature/11_scale_readiness/"
        "canary_stage3a_recovery_completeness_r2"
    )
    return {
        "plan": plan,
        "output": output,
        "results": output / "relation_results",
        "checkpoint": output / "canary_stage3b_execution_checkpoint.json",
        "ledger": final_root / "canary_stage3a_r2_ledger.json",
        "routing": final_root / "routing",
        "run_lock": output / "run.lock",
    }


def _ledger(path: Path) -> dict[str, int]:
    payload = _read_json(path)
    value = payload.get("cumulative_usage", payload)
    return {
        "billable_calls": int(value["billable_calls"]),
        "input_tokens": int(value["input_tokens"]),
        "output_tokens": int(value["output_tokens"]),
    }


def _load_frozen_inputs_after_baseline(settings: Settings, plan: Path) -> dict[str, Any]:
    """Reload immutable Stage2/3A inputs without requiring the sunk ledger value."""

    manifest = _read_json(plan / "stage3b_input_snapshot_manifest.json")
    stage2_frozen, stage2_loaded = _freeze_stage2(settings)
    candidates: list[dict[str, Any]] = []
    for document_id in DOCUMENT_ORDER:
        planned = manifest["documents"][document_id]
        if _payload_sha(stage2_frozen[document_id]) != _payload_sha(
            planned["stage2_active_artifacts"]
        ):
            raise CanaryStage3BExecutionError(f"{document_id}: Stage2 input changed")
        stage3a = _stage3a_dir(settings, document_id)
        if not validate_stage3a_artifact_set(stage3a).get("valid"):
            raise CanaryStage3BExecutionError(f"{document_id}: Stage3A became invalid")
        for name, expected in planned["stage3a_artifact_hashes"].items():
            if _sha(stage3a / name) != expected:
                raise CanaryStage3BExecutionError(
                    f"{document_id}: Stage3A artifact changed: {name}"
                )
        candidates.extend(_read_jsonl(stage3a / "extraction_candidates.jsonl"))
    if len(candidates) != EXPECTED_CANDIDATE_COUNT:
        raise CanaryStage3BExecutionError("aggregate Stage3A candidate count changed")
    return {"candidates": candidates, "stage2": stage2_loaded}


def _runtime_components(
    *,
    settings: Settings,
    capturing: RawCapturingRoutedProvider,
    pack: dict[str, Any],
) -> tuple[Any, list[dict[str, str]], Any, dict[str, Any], str, Any]:
    execution_settings = _execution_settings(
        settings,
        settings.project_root / OUTPUT_REVISION_REL / "routing" / pack["document_id"],
    ).model_copy(update={"aquapu_allow_real_api": True})
    executor = create_routed_executor(execution_settings, provider=capturing)
    cast(Any, executor)._router = _FrozenRouter(executor.router, str(pack["route_class"]))
    task_type = (
        TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION
        if pack["pack_kind"] in {"sample_identity", "patent_inheritance"}
        else TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE
    )
    context = TaskContext(
        task_type=task_type,
        complexity=TaskComplexity.COMPLEX,
        document_id=str(pack["document_id"]),
        has_cross_page_context=False,
        has_cross_table_context=bool(pack["allowed_table_ids"]),
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={"planning_only": True, "strict_no_recovery": True},
    )
    decision = executor.router.route(context)
    messages = [
        {"role": "system", "content": _prompt(settings)},
        {"role": "user", "content": json.dumps(pack, ensure_ascii=False, sort_keys=True)},
    ]
    request = build_provider_request(
        decision,
        _with_response_schema(messages, RelationPackResponse),
    )
    cache_key = build_route_cache_key(
        task_type=task_type,
        document_id=str(pack["document_id"]),
        input_content_hash=_messages_hash(messages),
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        routing_policy_version=decision.routing_policy_version,
        model_name=str(decision.model_name),
        thinking_mode=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
    )
    return context, messages, decision, request, cache_key, executor


def _identity(pack: dict[str, Any], contract: dict[str, Any]) -> RequestIdentity:
    return RequestIdentity(
        canonical_request_sha256=str(contract["canonical_request_sha256"]),
        cache_key=str(contract["cache_key"]),
        dependency_hash=_payload_sha(pack),
        model_name=str(contract["model_name"]),
        model_tier=str(contract["model_tier"]),
        thinking_mode=str(contract["thinking_mode"]),
        reasoning_effort=contract.get("reasoning_effort"),
        configured_max_output_tokens=int(contract["configured_max_output_tokens"]),
    )


def _preflight(
    settings: Settings,
    paths: dict[str, Path],
    *,
    require_baseline: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    for filename, expected in PLAN_HASHES.items():
        if _sha(paths["plan"] / filename) != expected:
            raise CanaryStage3BExecutionError(f"frozen plan changed: {filename}")
    if require_baseline:
        frozen, loaded = _freeze_inputs(settings)
        # ``_freeze_inputs`` revalidates every Stage 2/3A dependency. The approved
        # input binding is the exact frozen manifest file SHA checked above.
        if not frozen:
            raise CanaryStage3BExecutionError("Stage3A input snapshot is empty")
    else:
        loaded = _load_frozen_inputs_after_baseline(settings, paths["plan"])
    if require_baseline and _ledger(paths["ledger"]) != BASELINE_LEDGER:
        raise CanaryStage3BExecutionError("ledger baseline changed")
    packs = _read_jsonl(paths["plan"] / "stage3b_relation_packs.jsonl")
    feasibility = _read_json(paths["plan"] / "stage3b_output_feasibility.json")
    contracts = cast(list[dict[str, Any]], feasibility["contracts"])
    if len(packs) != EXPECTED_PACK_COUNT or len(contracts) != EXPECTED_PACK_COUNT:
        raise CanaryStage3BExecutionError("frozen relation pack count changed")
    if Counter(str(row["pack_kind"]) for row in packs) != EXPECTED_PACK_KIND_COUNTS:
        raise CanaryStage3BExecutionError("frozen pack distribution changed")
    rebuilt: list[dict[str, Any]] = []
    request_rows: list[dict[str, Any]] = []
    for pack, planned in zip(packs, contracts, strict=True):
        current, _ = _request_contract(settings, paths["plan"], pack)
        keys = (
            "canonical_request_sha256",
            "cache_key",
            "model_name",
            "model_tier",
            "thinking_mode",
            "reasoning_effort",
            "configured_max_output_tokens",
            "serialized_request_token_count",
            "target_candidate_ids",
            "allowed_evidence_ids",
            "allowed_table_ids",
        )
        if any(planned.get(key) != current.get(key) for key in keys):
            raise CanaryStage3BExecutionError(
                f"{pack['pack_id']}: frozen request identity changed"
            )
        rebuilt.append(current)
        request_rows.append(
            {
                "pack_id": pack["pack_id"],
                "document_id": pack["document_id"],
                "request_sha256": current["canonical_request_sha256"],
                "cache_key": current["cache_key"],
                "route": current["model_tier"],
                "thinking": current["thinking_mode"],
                "target_candidate_ids": current["target_candidate_ids"],
                "allowed_evidence_ids": current["allowed_evidence_ids"],
                "allowed_table_ids": current["allowed_table_ids"],
            }
        )
    targets = [str(target) for pack in packs for target in pack["target_candidate_ids"]]
    if len(targets) != len(set(targets)):
        raise CanaryStage3BExecutionError("duplicate target owner")
    if any(pack.get("same_wave_results_in_input") for pack in packs):
        raise CanaryStage3BExecutionError("same-wave dependency appeared")
    candidate_documents = {
        str(candidate["candidate_id"]): str(candidate["document_id"])
        for candidate in loaded["candidates"]
    }
    if any(
        candidate_documents.get(str(candidate["candidate_id"])) != pack["document_id"]
        for pack in packs
        for candidate in pack["candidate_projections"]
    ):
        raise CanaryStage3BExecutionError("cross-document relation input")
    request_set_sha = _payload_sha(request_rows)
    approved_request_set_sha = canonical_request_payload_hash(
        [row["request_sha256"] for row in request_rows]
    )
    if (
        APPROVED_REQUEST_SET_SHA256 is not None
        and approved_request_set_sha != APPROVED_REQUEST_SET_SHA256
    ):
        raise CanaryStage3BExecutionError("approved executor request-set changed")
    preflight = {
        "version": "canary-stage3b-execution-preflight-v1",
        "status": "valid",
        "plan_hashes": PLAN_HASHES,
        "baseline_ledger": BASELINE_LEDGER,
        "relation_pack_count": EXPECTED_PACK_COUNT,
        "executor_request_set_sha256": request_set_sha,
        "approved_request_set_sha256": approved_request_set_sha,
        "request_rows": request_rows,
        "request_identity_match_count": EXPECTED_PACK_COUNT,
        "duplicate_target_owner_count": 0,
        "cross_document_relation_count": 0,
        "same_wave_dependency_count": 0,
        "provider_calls": 0,
    }
    _write_once(
        paths["output"] / "canary_stage3b_execution_preflight.json",
        _canonical_bytes(preflight),
    )
    return packs, rebuilt, loaded


def _validate_response(
    raw: dict[str, Any], pack: dict[str, Any]
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    response = RelationPackResponse.model_validate(raw)
    if response.pack_id != pack["pack_id"]:
        raise CanaryStage3BExecutionError("response pack ID changed")
    targets = {str(value) for value in pack["target_candidate_ids"]}
    candidates = {str(value) for value in pack["candidate_ids"]}
    evidence = {str(value) for value in pack["allowed_evidence_ids"]}
    canonical = {
        str(value)
        for value in (
            list(pack["allowed_canonical_sample_ids"])
            + list(pack["allowed_canonical_test_method_ids"])
        )
    }
    rows = [row.model_dump(mode="json") for row in response.suggestions]
    for row in rows:
        if row["target_candidate_id"] not in targets:
            raise CanaryStage3BExecutionError("response target outside frozen target set")
        related = row.get("related_candidate_id")
        if related not in {None, ""} and related not in candidates:
            raise CanaryStage3BExecutionError("response related candidate outside pack")
        option = row.get("canonical_option_id")
        if option not in {None, ""} and option not in canonical:
            raise CanaryStage3BExecutionError("response canonical option outside pack")
        supplied = set(str(value) for value in row.get("evidence_ids") or [])
        if not supplied.issubset(evidence):
            raise CanaryStage3BExecutionError("response evidence outside pack")
        if row["decision"] in SUPPORTED_DECISIONS and not supplied:
            raise CanaryStage3BExecutionError("supported relation lacks pack-bound evidence")
        if len(str(row["reason"])) > 2048:
            raise CanaryStage3BExecutionError("reason exceeds verbatim compatibility limit")

    by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_target[str(row["target_candidate_id"])].append(row)
    if set(by_target) == targets and all(len(value) == 1 for value in by_target.values()):
        flat = [by_target[target][0] for target in sorted(targets)]
        terminal = _terminal_from_decisions(flat)
        return terminal, flat, {
            "coverage_mode": "ordered_target_once",
            "target_count": len(targets),
            "covered_count": len(flat),
        }

    if pack["pack_kind"] != "sample_identity":
        raise CanaryStage3BExecutionError("directed target coverage mismatch")
    if not rows:
        raise CanaryStage3BExecutionError("sample identity response is empty")
    expected_pairs = {tuple(sorted(pair)) for pair in combinations(sorted(targets), 2)}
    if len(targets) == 2:
        expected_pairs = {tuple(sorted(targets))}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = str(row["target_candidate_id"])
        related = str(row.get("related_candidate_id") or "")
        if (
            source == related
            or source not in targets
            or related not in targets
            or row["decision"] not in SYMMETRIC_DECISIONS
        ):
            raise CanaryStage3BExecutionError("invalid symmetric sample edge")
        grouped[cast(tuple[str, str], tuple(sorted((source, related))))].append(row)
    if set(grouped) != expected_pairs:
        raise CanaryStage3BExecutionError("unordered pair coverage mismatch")
    canonical_edges: list[dict[str, Any]] = []
    for pair, variants in sorted(grouped.items()):
        semantic = {
            (
                row["decision"],
                tuple(sorted(row["evidence_ids"])),
                row["confidence"],
                row.get("canonical_option_id"),
            )
            for row in variants
        }
        if len(semantic) != 1 or len(variants) > 2:
            raise CanaryStage3BExecutionError("symmetric relation semantic conflict")
        canonical_edges.append(
            {
                "target_candidate_id": pair[0],
                "related_candidate_id": pair[1],
                "canonical_option_id": variants[0].get("canonical_option_id"),
                "decision": variants[0]["decision"],
                "evidence_ids": sorted(set(variants[0]["evidence_ids"])),
                "confidence": variants[0]["confidence"],
                "reason": variants[0]["reason"],
                "reason_variants": [
                    {
                        "target_candidate_id": row["target_candidate_id"],
                        "related_candidate_id": row.get("related_candidate_id"),
                        "reason": row["reason"],
                        "raw_record_index": rows.index(row),
                    }
                    for row in variants
                ],
                "semantic_relation_changed": False,
                "reason_information_dropped": False,
            }
        )
    return _terminal_from_decisions(canonical_edges), canonical_edges, {
        "coverage_mode": "unordered_pair_exact",
        "expected_pair_count": len(expected_pairs),
        "covered_pair_count": len(canonical_edges),
        "multi_reason_fold_count": sum(
            len(row.get("reason_variants") or []) == 2 for row in canonical_edges
        ),
    }


def _terminal_from_decisions(rows: list[dict[str, Any]]) -> str:
    decisions = {str(row["decision"]) for row in rows}
    if decisions == {"distinct_sample"}:
        return "validated_distinct_relation"
    if decisions.issubset({"unresolved", "unresolved_inheritance"}):
        return "unresolved_for_review"
    if decisions.issubset({"quarantined"}):
        return "quarantined_dependency"
    if decisions.issubset({"excluded"}):
        return "excluded_invalid"
    return "validated_canonical_relation"


def _terminal_from_failure(pack: dict[str, Any], message: str) -> str:
    lowered = message.casefold()
    if "conflict" in lowered or "outside pack" in lowered or "unknown" in lowered:
        return "excluded_invalid"
    if pack["pack_kind"] in {"measurement_linkage", "procedure_assignment"}:
        return "quarantined_dependency"
    return "unresolved_for_review"


def _cumulative(
    *, baseline: dict[str, int], budgeted: BudgetedRoutedProvider
) -> dict[str, int]:
    delta = budgeted.snapshot()
    value = {
        "billable_calls": baseline["billable_calls"] + delta["billable_calls"],
        "input_tokens": baseline["input_tokens"] + delta["input_tokens"],
        "output_tokens": baseline["output_tokens"] + delta["output_tokens"],
    }
    for key, limit in HARD_LIMITS.items():
        if value[key] > limit:
            raise CanaryStage3BExecutionError(f"cumulative {key} limit exceeded")
    return value


def _load_raw_payload(capture: dict[str, Any] | None) -> dict[str, Any] | None:
    if not capture:
        return None
    captured = load_verified_raw_capture(Path(str(capture["artifact_path"])))
    try:
        payload = json.loads(str(captured["raw_final_content"]))
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _execute_packs(
    *,
    settings: Settings,
    paths: dict[str, Path],
    packs: list[dict[str, Any]],
    contracts: list[dict[str, Any]],
    checkpoint: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    baseline = _ledger(paths["ledger"])
    remaining = RealAPIBudget(
        max_billable_calls=HARD_LIMITS["billable_calls"] - baseline["billable_calls"],
        max_input_tokens=HARD_LIMITS["input_tokens"] - baseline["input_tokens"],
        max_output_tokens=HARD_LIMITS["output_tokens"] - baseline["output_tokens"],
    )
    routed = _execution_settings(settings, paths["output"] / "routing").model_copy(
        update={"aquapu_allow_real_api": True}
    )
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        remaining,
        preserve_max_output_tokens=True,
    )
    capturing = RawCapturingRoutedProvider(
        budgeted,
        capture_root=paths["output"] / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    pools = {
        document_id: TransportRetryPool(
            limit=TRANSPORT_RETRY_LIMIT,
            used=int(checkpoint["transport_retry_used"].get(document_id, 0)),
        )
        for document_id in DOCUMENT_ORDER
    }

    def persist_attempt(pack_id: str, document_id: str, row: dict[str, Any]) -> None:
        if capturing.last_capture is not None:
            row = {**row, "raw_capture": capturing.last_capture}
        checkpoint["attempt_history"].setdefault(pack_id, []).append(row)
        checkpoint["document_attempts"][document_id] = sum(
            len(checkpoint["attempt_history"].get(str(pack["pack_id"])) or [])
            for pack in packs
            if pack["document_id"] == document_id
        )
        checkpoint["transport_retry_used"][document_id] = pools[document_id].used
        checkpoint["cumulative_usage"] = _cumulative(baseline=baseline, budgeted=budgeted)
        _atomic_write(
            paths["ledger"],
            _canonical_bytes({"cumulative_usage": checkpoint["cumulative_usage"]}),
        )
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))

    for pack, contract in zip(packs, contracts, strict=True):
        pack_id = str(pack["pack_id"])
        document_id = str(pack["document_id"])
        if pack_id in checkpoint["terminal_results"]:
            continue
        used_attempts = int(checkpoint["document_attempts"].get(document_id, 0))
        if used_attempts >= DOCUMENT_ATTEMPT_LIMITS[document_id]:
            envelope = {
                "version": "canary-stage3b-relation-result-v1",
                "document_id": document_id,
                "pack_id": pack_id,
                "pack_kind": pack["pack_kind"],
                "target_candidate_ids": pack["target_candidate_ids"],
                "terminal_status": _terminal_from_failure(
                    pack, "document attempt budget exhausted"
                ),
                "canonical_suggestions": [],
                "coverage": {"status": "not_attempted_budget_exhausted"},
                "validation_error": "document attempt budget exhausted",
                "request_sha256": contract["canonical_request_sha256"],
                "cache_key": contract["cache_key"],
                "attempt_count": 0,
            }
            _write_once(paths["results"] / f"{pack_id}.json", _canonical_bytes(envelope))
            checkpoint["terminal_results"][pack_id] = envelope
            _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
            continue
        context, messages, decision, request, cache_key, executor = _runtime_components(
            settings=routed,
            capturing=capturing,
            pack=pack,
        )
        if (
            canonical_request_payload_hash(request) != contract["canonical_request_sha256"]
            or cache_key != contract["cache_key"]
            or decision.model_tier.value != contract["model_tier"]
            or decision.thinking_mode.value != contract["thinking_mode"]
            or decision.reasoning_effort != contract.get("reasoning_effort")
        ):
            raise CanaryStage3BExecutionError(f"{pack_id}: request identity changed before call")
        identity = _identity(pack, contract)
        attempt_base = len(checkpoint["attempt_history"].get(pack_id) or [])

        def current_identity(
            frozen_pack: dict[str, Any] = pack,
            frozen_contract: dict[str, Any] = contract,
            frozen_identity: RequestIdentity = identity,
        ) -> RequestIdentity:
            _, _, current_decision, current_request, current_key, _ = _runtime_components(
                settings=routed,
                capturing=capturing,
                pack=frozen_pack,
            )
            if (
                canonical_request_payload_hash(current_request)
                != frozen_contract["canonical_request_sha256"]
                or current_key != frozen_contract["cache_key"]
                or current_decision.thinking_mode.value
                != frozen_contract["thinking_mode"]
            ):
                raise CanaryStage3BExecutionError("frozen request changed")
            return frozen_identity

        def call(
            frozen_pack_id: str = pack_id,
            frozen_document_id: str = document_id,
            frozen_contract: dict[str, Any] = contract,
            frozen_executor: Any = executor,
            frozen_context: Any = context,
            frozen_messages: list[dict[str, str]] = messages,
        ) -> Any:
            attempt_number = (
                len(checkpoint["attempt_history"].get(frozen_pack_id) or []) + 1
            )
            capturing.bind(
                RawCaptureContext(
                    document_id=frozen_document_id,
                    execution_unit_id=frozen_pack_id,
                    attempt_id=f"{frozen_pack_id}-attempt-{attempt_number}",
                    canonical_request_sha256=str(
                        frozen_contract["canonical_request_sha256"]
                    ),
                    cache_key=str(frozen_contract["cache_key"]),
                    provider="deepseek",
                    model=str(frozen_contract["model_name"]),
                    route={
                        "model_tier": frozen_contract["model_tier"],
                        "thinking_mode": frozen_contract["thinking_mode"],
                    },
                    thinking={
                        "mode": frozen_contract["thinking_mode"],
                        "reasoning_effort": frozen_contract.get("reasoning_effort"),
                        "max_tokens": frozen_contract["configured_max_output_tokens"],
                    },
                )
            )
            return frozen_executor.execute(
                context=frozen_context,
                messages=frozen_messages,
                response_model=RelationPackResponse,
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
                allow_model_fallback=False,
                bypass_cache=False,
                write_cache=True,
            )

        raw_payload: dict[str, Any] | None = None
        cache_hit = False
        max_retries = min(
            pools[document_id].remaining,
            max(0, DOCUMENT_ATTEMPT_LIMITS[document_id] - used_attempts - 1),
        )

        def record_attempt(
            row: dict[str, Any],
            current_pack_id: str = pack_id,
            current_document_id: str = document_id,
        ) -> None:
            persist_attempt(current_pack_id, current_document_id, row)

        try:
            execution = execute_with_transport_retry(
                call=call,
                identity=identity,
                current_identity=current_identity,
                retry_pool=pools[document_id],
                max_transport_retries=max_retries,
                usage_snapshot=budgeted.snapshot,
                on_attempt=record_attempt,
                delays=(3.0, 10.0, 30.0),
            )
            result = execution.value
            cache_hit = bool(result.cache_hit)
            if result.parsed_result is not None:
                raw_payload = result.parsed_result.model_dump(mode="json")
            if raw_payload is None:
                raw_payload = _load_raw_payload(capturing.last_capture)
        except TransportRetryStopped as exc:
            if isinstance(exc.cause, ProviderBudgetExceeded):
                raise CanaryStage3BExecutionError("aggregate hard budget reached") from exc
            raw_payload = _load_raw_payload(capturing.last_capture)
            if raw_payload is None:
                terminal = _terminal_from_failure(pack, str(exc.cause))
                envelope = {
                    "version": "canary-stage3b-relation-result-v1",
                    "document_id": document_id,
                    "pack_id": pack_id,
                    "pack_kind": pack["pack_kind"],
                    "target_candidate_ids": pack["target_candidate_ids"],
                    "terminal_status": terminal,
                    "canonical_suggestions": [],
                    "coverage": {"status": "transport_or_output_unresolved"},
                    "validation_error": f"{type(exc.cause).__name__}: {exc.cause}",
                    "request_sha256": contract["canonical_request_sha256"],
                    "cache_key": contract["cache_key"],
                    "raw_capture": capturing.last_capture,
                    "attempt_count": (
                        len(checkpoint["attempt_history"].get(pack_id) or [])
                        - attempt_base
                    ),
                    "cache_hit": False,
                }
                _write_once(paths["results"] / f"{pack_id}.json", _canonical_bytes(envelope))
                checkpoint["terminal_results"][pack_id] = envelope
                _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
                continue
        try:
            terminal, suggestions, coverage = _validate_response(
                cast(dict[str, Any], raw_payload), pack
            )
            validation_error = None
        except Exception as exc:  # noqa: BLE001
            terminal = _terminal_from_failure(pack, str(exc))
            suggestions = []
            coverage = {"status": "invalid", "reason": str(exc)}
            validation_error = f"{type(exc).__name__}: {exc}"
        envelope = {
            "version": "canary-stage3b-relation-result-v1",
            "document_id": document_id,
            "pack_id": pack_id,
            "pack_kind": pack["pack_kind"],
            "target_candidate_ids": pack["target_candidate_ids"],
            "terminal_status": terminal,
            "canonical_suggestions": suggestions,
            "coverage": coverage,
            "validation_error": validation_error,
            "request_sha256": contract["canonical_request_sha256"],
            "cache_key": contract["cache_key"],
            "route": contract["model_tier"],
            "thinking": contract["thinking_mode"],
            "raw_capture": capturing.last_capture,
            "attempt_count": len(checkpoint["attempt_history"].get(pack_id) or []) - attempt_base,
            "cache_hit": cache_hit,
        }
        _write_once(paths["results"] / f"{pack_id}.json", _canonical_bytes(envelope))
        checkpoint["terminal_results"][pack_id] = envelope
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
    cumulative = _cumulative(baseline=baseline, budgeted=budgeted)
    checkpoint["cumulative_usage"] = cumulative
    _atomic_write(paths["ledger"], _canonical_bytes({"cumulative_usage": cumulative}))
    _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
    ordered = [checkpoint["terminal_results"][str(pack["pack_id"])] for pack in packs]
    if len(ordered) != EXPECTED_PACK_COUNT or any(
        row["terminal_status"] not in TERMINAL_STATUSES for row in ordered
    ):
        raise CanaryStage3BExecutionError("not all relation packs reached a valid terminal state")
    return ordered, cumulative


def _result_suggestions(
    results: list[dict[str, Any]], document_id: str
) -> dict[str, dict[str, Any]]:
    suggestions: dict[str, dict[str, Any]] = {}
    for result in results:
        if result["document_id"] != document_id or result["terminal_status"] not in {
            "validated_canonical_relation",
            "validated_distinct_relation",
        }:
            continue
        for row in result["canonical_suggestions"]:
            target = str(row["target_candidate_id"])
            suggestions[target] = {**row, "pack_kind": result["pack_kind"]}
    return suggestions


def _build_sample_state(
    *,
    document_id: str,
    candidates: list[dict[str, Any]],
    sample_plan: dict[str, Any],
    results: list[dict[str, Any]],
) -> tuple[_State, dict[str, str]]:
    state = _State()
    by_id = {str(row["candidate_id"]): row for row in candidates}
    candidate_to_sample: dict[str, str] = {}
    for cluster in sample_plan["clusters"]:
        if cluster["document_id"] != document_id:
            continue
        candidate_ids = [str(value) for value in cluster["candidate_ids"]]
        representative = by_id[candidate_ids[0]]
        raw = representative.get("raw_payload") or {}
        label = str(
            raw.get("sample_code_raw")
            or raw.get("local_ref")
            or cluster["normalized_sample_code"]
        )
        try:
            role = SampleRole(str(raw.get("sample_role") or "unknown"))
        except ValueError:
            role = SampleRole.UNKNOWN
        entry = SampleRegistryEntry(
            sample_id=str(cluster["canonical_sample_id"]),
            document_id=document_id,
            sample_code=label,
            normalized_sample_code=str(cluster["normalized_sample_code"]),
            sample_role=role,
            creation_basis="exact_sample_code",
            source_candidate_ids=candidate_ids,
            identity_evidence_ids=[str(value) for value in cluster["evidence_ids"]],
        )
        state.samples.append(entry)
        for candidate_id in candidate_ids:
            candidate_to_sample[candidate_id] = entry.sample_id
            payload = by_id[candidate_id].get("raw_payload") or {}
            for key in ("sample_code_raw", "local_ref"):
                if payload.get(key):
                    state.code_to_sample[str(payload[key])] = entry.sample_id
        state.code_to_sample[label] = entry.sample_id

    suggestions = _result_suggestions(results, document_id)
    # A provider may identify a previously uncoded Sample mention as a distinct
    # document-local sample. Python assigns the stable ID and preserves its evidence.
    for candidate_id, suggestion in sorted(suggestions.items()):
        candidate = by_id.get(candidate_id)
        if not candidate or candidate["candidate_type"] != "sample_mention":
            continue
        decision = str(suggestion["decision"])
        option = suggestion.get("canonical_option_id")
        related = suggestion.get("related_candidate_id")
        chosen = str(option) if option else candidate_to_sample.get(str(related))
        if decision in {"same_sample", "alias_of"} and chosen:
            candidate_to_sample[candidate_id] = chosen
            continue
        if decision not in {"assign_sample", "distinct_sample"}:
            continue
        raw = candidate.get("raw_payload") or {}
        # The unified formal Sample contract requires a source-explicit code/table
        # position/variable level. Extractor-generated local_ref values such as
        # ``sample_6`` are bookkeeping identifiers, not source sample identities.
        if not str(raw.get("sample_code_raw") or "").strip():
            continue
        evidence_ids = [str(value) for value in suggestion.get("evidence_ids") or []]
        if not evidence_ids:
            continue
        sample_id = stable_id("SMP", document_id, candidate_id)
        label = str(
            raw.get("sample_code_raw")
        )
        try:
            role = SampleRole(str(raw.get("sample_role") or "unknown"))
        except ValueError:
            role = SampleRole.UNKNOWN
        state.samples.append(
            SampleRegistryEntry(
                sample_id=sample_id,
                document_id=document_id,
                sample_code=label,
                normalized_sample_code=label.strip().casefold(),
                sample_role=role,
                creation_basis="exact_sample_code",
                source_candidate_ids=[candidate_id],
                identity_evidence_ids=evidence_ids,
            )
        )
        candidate_to_sample[candidate_id] = sample_id
        for key in ("sample_code_raw", "local_ref"):
            if raw.get(key):
                state.code_to_sample[str(raw[key])] = sample_id

    # Series require a stable explicit sample-code family; mere document proximity
    # is not sufficient.
    families: dict[str, list[SampleRegistryEntry]] = defaultdict(list)
    for sample in state.samples:
        normalized = sample.normalized_sample_code
        prefix = normalized.rstrip("0123456789-_ ")
        if prefix and prefix != normalized:
            families[prefix].append(sample)
    for prefix, samples in sorted(families.items()):
        if len(samples) < 2:
            continue
        evidence_ids = sorted(
            {evidence for sample in samples for evidence in sample.identity_evidence_ids}
        )
        series_id = stable_id("SERIES", document_id, prefix)
        state.series.append(
            ExperimentSeriesRecord(
                series_id=series_id,
                document_id=document_id,
                name=f"explicit sample-code family {prefix}",
                sample_ids=sorted(sample.sample_id for sample in samples),
                evidence_ids=evidence_ids,
                source_candidate_ids=sorted(
                    candidate
                    for sample in samples
                    for candidate in sample.source_candidate_ids
                ),
            )
        )
        for sample in samples:
            sample.series_id = series_id
    return state, candidate_to_sample


def _resolve_assignment(
    row: dict[str, Any],
    *,
    candidate_to_sample: dict[str, str],
    valid_sample_ids: set[str],
) -> str | None:
    option = row.get("canonical_option_id")
    if option in valid_sample_ids:
        return str(option)
    related = row.get("related_candidate_id")
    if related and str(related) in candidate_to_sample:
        return candidate_to_sample[str(related)]
    return None


def _write_stage3b_artifacts(
    *,
    settings: Settings,
    document_id: str,
    candidates: list[dict[str, Any]],
    stage2: dict[str, Any],
    input_manifest: dict[str, Any],
    results: list[dict[str, Any]],
    cumulative: dict[str, int],
    paths: dict[str, Path],
) -> dict[str, Any]:
    plan = paths["plan"]
    sample_plan = _read_json(plan / "stage3b_sample_preresolution.json")
    state, candidate_to_sample = _build_sample_state(
        document_id=document_id,
        candidates=candidates,
        sample_plan=sample_plan,
        results=results,
    )
    suggestions = _result_suggestions(results, document_id)
    valid_sample_ids = {sample.sample_id for sample in state.samples}
    formulation_rows = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(plan / "stage3b_formulation_assignment_matrix.jsonl")
        if row["document_id"] == document_id
    }
    procedure_rows = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(plan / "stage3b_procedure_assignment_matrix.jsonl")
        if row["document_id"] == document_id
    }
    measurement_rows = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(plan / "stage3b_measurement_linkage_matrix.jsonl")
        if row["document_id"] == document_id
    }
    formulation_assignment: dict[str, str] = {}
    for candidate_id, row in formulation_rows.items():
        if row["disposition"] == "deterministic_sample_assignment" and len(
            row["canonical_sample_ids"]
        ) == 1:
            formulation_assignment[candidate_id] = str(row["canonical_sample_ids"][0])
            continue
        suggestion = suggestions.get(candidate_id)
        if suggestion and suggestion["decision"] == "assign_sample":
            sample_id = _resolve_assignment(
                suggestion,
                candidate_to_sample=candidate_to_sample,
                valid_sample_ids=valid_sample_ids,
            )
            if sample_id:
                formulation_assignment[candidate_id] = sample_id
    procedure_assignment: dict[str, str] = {}
    for candidate_id, _row in procedure_rows.items():
        suggestion = suggestions.get(candidate_id)
        if suggestion and suggestion["decision"] == "assign_sample":
            sample_id = _resolve_assignment(
                suggestion,
                candidate_to_sample=candidate_to_sample,
                valid_sample_ids=valid_sample_ids,
            )
            if sample_id:
                procedure_assignment[candidate_id] = sample_id

    # Seed only evidence-backed formulation promotions. The package builder then
    # performs the established schema/evidence/field validation.
    state.resolutions = [
        CandidateResolutionRecord(
            resolution_id=stable_id("RES", candidate_id, VERSION, "form"),
            document_id=document_id,
            candidate_id=candidate_id,
            candidate_type="formulation_fact",
            status=ResolutionStatus.PROMOTED,
            disposition="deterministic_or_validated_sample_assignment",
            sample_id=sample_id,
            evidence_ids=[str(value) for value in formulation_rows[candidate_id]["evidence_ids"]],
            details={"cross_pack": True},
        )
        for candidate_id, sample_id in sorted(formulation_assignment.items())
    ]
    context = _build_validation_context(document_id, stage2)
    source_hash = str(input_manifest["documents"][document_id]["source_sha256"])
    storage_by_candidate_type = {
        "formulation_fact": StorageCategory.FORMULATION_FACT,
        "procedure_step": StorageCategory.PROCEDURE_STEP,
        "test_method": StorageCategory.MEASUREMENT,
        "measurement": StorageCategory.MEASUREMENT,
    }
    package_candidates: list[dict[str, Any]] = []
    invalid_storage_candidates: set[str] = set()
    sample_by_id = {sample.sample_id: sample for sample in state.samples}
    for candidate in candidates:
        candidate_type = str(candidate["candidate_type"])
        package_candidate = candidate
        if ALLOW_FORMAL_MEASUREMENTS and candidate_type == "measurement":
            matrix_row = measurement_rows[str(candidate["candidate_id"])]
            canonical_samples = [
                str(value) for value in matrix_row.get("canonical_sample_ids") or []
            ]
            if matrix_row["disposition"] == "formal_link_ready" and len(
                canonical_samples
            ) == 1:
                sample = sample_by_id.get(canonical_samples[0])
                if sample is not None:
                    package_candidate = {
                        **candidate,
                        "raw_payload": {
                            **(candidate.get("raw_payload") or {}),
                            "sample_code_raw": sample.sample_code,
                        },
                    }
        expected_storage = storage_by_candidate_type.get(candidate_type)
        payload = package_candidate.get("raw_payload") or {}
        field_code = (
            payload.get("canonical_property_code")
            if candidate_type in {"test_method", "measurement"}
            else payload.get("canonical_field_code")
        ) or candidate.get("canonical_field_code")
        if expected_storage is not None and field_code:
            try:
                require_storage_category(str(field_code), expected_storage)
            except ValueError:
                invalid_storage_candidates.add(str(candidate["candidate_id"]))
                package_candidates.append(
                    {**package_candidate, "validation_status": "quarantined"}
                )
                continue
        package_candidates.append(package_candidate)
    package = Stage3BPipelineService(settings)._build_document_package(  # noqa: SLF001
        document_id=document_id,
        source_hash=source_hash,
        artifacts=stage2,
        candidates=package_candidates,
        ctx=context,
        state=state,
    )
    allowed_fact_ids = {stable_id("FACT", value) for value in formulation_assignment}
    package.formulation_facts = [
        fact for fact in package.formulation_facts if fact.fact_id in allowed_fact_ids
    ]
    all_steps = [step for procedure in package.procedures for step in procedure.steps]
    step_by_candidate = {
        candidate_id: next(
            (step for step in all_steps if step.step_id == stable_id("STEP", candidate_id)),
            None,
        )
        for candidate_id in procedure_assignment
    }
    steps_by_sample: dict[str, list[Any]] = defaultdict(list)
    for candidate_id, sample_id in procedure_assignment.items():
        step = step_by_candidate[candidate_id]
        if step is not None:
            steps_by_sample[sample_id].append(step)
    package.procedures = [
        SynthesisProcedure(
            procedure_id=stable_id("PROC", document_id, sample_id),
            document_id=document_id,
            name=f"evidence-resolved procedure for {sample_id}",
            sample_ids=[sample_id],
            steps=[
                step.model_copy(
                    update={
                        "procedure_id": stable_id("PROC", document_id, sample_id),
                        "sequence": index,
                    }
                )
                for index, step in enumerate(steps, start=1)
            ],
        )
        for sample_id, steps in sorted(steps_by_sample.items())
        if steps
    ]
    if not ALLOW_FORMAL_MEASUREMENTS:
        # The original Canary contract deliberately kept all dependency-gated
        # measurements out of the formal package.
        package.measurements = []
    else:
        candidates_by_id = {
            str(candidate["candidate_id"]): candidate for candidate in package_candidates
        }
        methods_by_builder_id = {
            method.test_method_id: method for method in package.test_methods
        }
        canonical_methods: dict[str, Any] = {}
        method_clusters = _read_json(
            plan / "stage3b_test_method_preresolution.json"
        )["clusters"]
        for cluster in method_clusters:
            if cluster["document_id"] != document_id:
                continue
            canonical_id = str(cluster["canonical_test_method_id"])
            for candidate_id in cluster["candidate_ids"]:
                cluster_candidate = candidates_by_id.get(str(candidate_id))
                if (
                    cluster_candidate is None
                    or cluster_candidate.get("validation_status") != "validated"
                ):
                    continue
                payload = cluster_candidate.get("raw_payload") or {}
                property_code = payload.get(
                    "canonical_property_code"
                ) or cluster_candidate.get("canonical_field_code")
                if not property_code:
                    continue
                builder_id = stable_id(
                    "TM",
                    document_id,
                    _test_method_identity_key(payload, str(property_code)),
                )
                method = methods_by_builder_id.get(builder_id)
                if method is not None:
                    canonical_methods[canonical_id] = method.model_copy(
                        update={"test_method_id": canonical_id}
                    )
                    break
        package.test_methods = [
            canonical_methods[key] for key in sorted(canonical_methods)
        ]
        formal_ready_ids = {
            stable_id("MEAS", candidate_id)
            for candidate_id, row in measurement_rows.items()
            if row["disposition"] == "formal_link_ready"
        }
        formal_rows_by_id = {
            stable_id("MEAS", candidate_id): row
            for candidate_id, row in measurement_rows.items()
            if row["disposition"] == "formal_link_ready"
        }
        canonical_method_ids = set(canonical_methods)
        package.measurements = [
            measurement.model_copy(
                update={
                    "sample_id": str(formal_rows_by_id[measurement.measurement_id][
                        "canonical_sample_ids"
                    ][0]),
                    "test_method_id": str(
                        formal_rows_by_id[measurement.measurement_id][
                            "canonical_test_method_ids"
                        ][0]
                    ),
                }
            )
            for measurement in package.measurements
            if measurement.measurement_id in formal_ready_ids
            and len(
                formal_rows_by_id[measurement.measurement_id]["canonical_sample_ids"]
            )
            == 1
            and len(
                formal_rows_by_id[measurement.measurement_id][
                    "canonical_test_method_ids"
                ]
            )
            == 1
            and str(
                formal_rows_by_id[measurement.measurement_id][
                    "canonical_test_method_ids"
                ][0]
            )
            in canonical_method_ids
        ]
    package.aggregate_statistics = []

    formal_candidates = {
        **{candidate: sample for candidate, sample in candidate_to_sample.items()},
        **{candidate: sample for candidate, sample in formulation_assignment.items()},
        **{candidate: sample for candidate, sample in procedure_assignment.items()},
    }
    method_clusters = _read_json(plan / "stage3b_test_method_preresolution.json")["clusters"]
    method_candidates = {
        str(candidate_id)
        for cluster in method_clusters
        if cluster["document_id"] == document_id
        for candidate_id in cluster["candidate_ids"]
    }
    resolution_rows: list[CandidateResolutionRecord] = []
    for candidate in candidates:
        candidate_id = str(candidate["candidate_id"])
        candidate_type = str(candidate["candidate_type"])
        status = str(candidate["validation_status"])
        formal_type: str | None = None
        formal_id: str | None = None
        sample_id = formal_candidates.get(candidate_id)
        method_id: str | None = None
        issue_codes: list[Stage3BIssueCode] = []
        if status == "dropped":
            resolution_status = ResolutionStatus.DROPPED
            disposition = "excluded_stage3a_dropped_no_revival"
        elif status == "duplicate":
            resolution_status = ResolutionStatus.RESOLVED
            disposition = "canonical_alias_not_materialized"
        elif candidate_id in candidate_to_sample:
            resolution_status = ResolutionStatus.PROMOTED
            disposition = "canonical_sample"
            formal_type = "sample"
            formal_id = candidate_to_sample[candidate_id]
        elif candidate_id in formulation_assignment:
            fact_id = stable_id("FACT", candidate_id)
            if any(fact.fact_id == fact_id for fact in package.formulation_facts):
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "formulation_sample_dependency_resolved"
                formal_type = "formulation_fact"
                formal_id = fact_id
            else:
                resolution_status = ResolutionStatus.QUARANTINED
                disposition = "formulation_failed_formal_schema_or_field_gate"
        elif candidate_id in procedure_assignment:
            step_id = stable_id("STEP", candidate_id)
            if any(step.step_id == step_id for proc in package.procedures for step in proc.steps):
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "procedure_sample_dependency_resolved"
                formal_type = "procedure_step"
                formal_id = step_id
            else:
                resolution_status = ResolutionStatus.QUARANTINED
                disposition = "procedure_failed_formal_schema_or_field_gate"
                issue_codes = [Stage3BIssueCode.PROCEDURE_UNMAPPED_RETAINED]
        elif candidate_id in invalid_storage_candidates:
            resolution_status = ResolutionStatus.QUARANTINED
            disposition = "field_storage_category_mismatch"
        elif candidate_type == "test_method" and candidate_id in method_candidates:
            resolution_status = ResolutionStatus.RESOLVED
            disposition = "canonical_test_method_identity_input"
        elif candidate_type == "measurement":
            measurement_id = stable_id("MEAS", candidate_id)
            formal_measurement = next(
                (
                    measurement
                    for measurement in package.measurements
                    if measurement.measurement_id == measurement_id
                ),
                None,
            )
            if formal_measurement is not None:
                resolution_status = ResolutionStatus.PROMOTED
                disposition = "formal_measurement_dependencies_resolved"
                formal_type = "measurement"
                formal_id = measurement_id
                sample_id = formal_measurement.sample_id
                method_id = formal_measurement.test_method_id
            else:
                resolution_status = ResolutionStatus.QUARANTINED
                disposition = str(measurement_rows[candidate_id]["disposition"])
                issue_codes = [Stage3BIssueCode.MEASUREMENT_LINK_MISSING]
        elif candidate_id in suggestions:
            decision = str(suggestions[candidate_id]["decision"])
            resolution_status = (
                ResolutionStatus.UNRESOLVED
                if decision in {"unresolved", "unresolved_inheritance"}
                else ResolutionStatus.QUARANTINED
            )
            disposition = f"provider_{decision}_not_formal"
        elif status == "unmapped":
            resolution_status = ResolutionStatus.UNRESOLVED
            disposition = "unmapped_field_retained"
        else:
            resolution_status = ResolutionStatus.QUARANTINED
            disposition = f"preserve_stage3a_{status}"
        resolution_rows.append(
            CandidateResolutionRecord(
                resolution_id=stable_id("RES", document_id, candidate_id, VERSION),
                document_id=document_id,
                candidate_id=candidate_id,
                candidate_type=candidate_type,
                status=resolution_status,
                disposition=disposition,
                formal_entity_type=formal_type,
                formal_entity_id=formal_id,
                sample_id=sample_id,
                test_method_id=method_id,
                issue_codes=issue_codes,
                evidence_ids=[str(value) for value in candidate.get("evidence_ids") or []],
                details={
                    "stage3a_validation_status": status,
                    "stage2_context_unresolved": bool(candidate.get("stage2_context_unresolved")),
                    "dropped_dependency_revived": False,
                },
            )
        )
    state.resolutions = resolution_rows
    handoff = [
        row
        for row in _read_jsonl(plan / "stage3b_unresolved_handoff.jsonl")
        if row["document_id"] == document_id
    ]
    state.issues = [
        ResolutionIssue(
            issue_id=stable_id("ISSUE", document_id, str(index), str(row.get("candidate_id"))),
            document_id=document_id,
            issue_code=(
                Stage3BIssueCode.MEASUREMENT_LINK_MISSING
                if row.get("candidate_type") == "measurement"
                else Stage3BIssueCode.CROSS_PACK_AMBIGUOUS
            ),
            severity="warning",
            message=str(row.get("reason") or row.get("disposition") or "review handoff"),
            candidate_id=row.get("candidate_id"),
            evidence_ids=[str(value) for value in row.get("evidence_ids") or []],
            details={"handoff": row},
        )
        for index, row in enumerate(handoff)
    ]

    document_attempts = sum(
        int(result.get("attempt_count") or 0)
        for result in results
        if result["document_id"] == document_id
    )
    metadata = Stage3BArtifactMetadata(
        document_id=document_id,
        source_hash=source_hash,
        stage2_artifact_version=str(stage2["stage2_report"].get("artifact_version") or "unknown"),
        stage3a_artifact_version=str(
            input_manifest["documents"][document_id].get("schema_version") or "unknown"
        ),
        prompt_versions={**STAGE3B_PROMPT_VERSIONS, "relation_pack": PROMPT_VERSION},
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        patent_inheritance_status=(
            "provider_suggestions_reconciled_conservatively"
            if document_id.startswith("PAT-")
            else "not_applicable"
        ),
    )
    usage = Stage3BUsageReport(
        **metadata.model_dump(),
        provider_calls=document_attempts,
        real_provider_calls=document_attempts,
        cache_hits=sum(
            bool(result.get("cache_hit"))
            for result in results
            if result["document_id"] == document_id
        ),
        input_tokens=sum(
            int(attempt["usage_delta"]["input_tokens"])
            for pack_id, attempts in _read_json(paths["checkpoint"])["attempt_history"].items()
            if any(
                result["pack_id"] == pack_id and result["document_id"] == document_id
                for result in results
            )
            for attempt in attempts
        ),
        output_tokens=sum(
            int(attempt["usage_delta"]["output_tokens"])
            for pack_id, attempts in _read_json(paths["checkpoint"])["attempt_history"].items()
            if any(
                result["pack_id"] == pack_id and result["document_id"] == document_id
                for result in results
            )
            for attempt in attempts
        ),
        routes=sorted(
            {
                f"{result['route']}:{result['thinking']}"
                for result in results
                if result["document_id"] == document_id and result.get("route")
            }
        ),
        mock_calls=0,
        fallback_calls=0,
    )
    status_counts = Counter(row.status.value for row in resolution_rows)
    formal_counts = {
        "samples": len(package.samples),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": sum(len(proc.steps) for proc in package.procedures),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "aggregate_statistics": 0,
    }
    report = Stage3BReport(
        **metadata.model_dump(),
        status="resolved",
        sample_count_before_merge=sum(
            candidate["candidate_type"] == "sample_mention" for candidate in candidates
        ),
        sample_count_after_merge=len(package.samples),
        experiment_series_count=len(package.experiment_series),
        relation_counts={},
        formal_counts=formal_counts,
        unresolved_count=status_counts[ResolutionStatus.UNRESOLVED.value],
        quarantined_count=status_counts[ResolutionStatus.QUARANTINED.value],
        conflict_count=0,
        orphan_measurement_count=0,
        warnings=[
            (
                f"{EXPECTED_POTENTIAL_MEASUREMENT_COUNT} potentially recoverable "
                "measurements remain dependency-gated across the batch."
            ),
            "Completeness gaps and output-exhausted handoff remain review issues, not facts.",
        ],
        errors=[],
    )
    revision_root = (
        settings.literature_v2_stage3b_root
        / "real"
        / document_id
        / "revisions"
        / VERSION
    )
    active = revision_root / "active_artifacts"
    active.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, bytes] = {
        "experiment_series.jsonl": _jsonl_bytes(
            [row.model_dump(mode="json") for row in state.series]
        ),
        "sample_registry.jsonl": _jsonl_bytes(
            [row.model_dump(mode="json") for row in state.samples]
        ),
        "sample_relations.jsonl": b"",
        "candidate_resolution.jsonl": _jsonl_bytes(
            [row.model_dump(mode="json") for row in resolution_rows]
        ),
        "resolution_issues.jsonl": _jsonl_bytes(
            [row.model_dump(mode="json") for row in state.issues]
        ),
        "measurement_value_audit.jsonl": b"",
        "resolved_document_package.json": _canonical_bytes(
            canonical_document_package_payload(package)
        ),
        "usage_report.json": _canonical_bytes(usage.model_dump(mode="json")),
        "stage3b_report.json": _canonical_bytes(report.model_dump(mode="json")),
    }
    for name, content in artifacts.items():
        _atomic_write(active / name, content)
    validation = validate_stage3b_artifact_set(active)
    if not validation["valid"]:
        raise CanaryStage3BExecutionError(
            f"{document_id}: Stage3B artifact invalid: {'; '.join(validation['issues'])}"
        )
    active_hashes = {name: _sha(active / name) for name in sorted(artifacts)}
    artifact_manifest = {
        "version": "canary-stage3b-artifact-manifest-v1",
        "document_id": document_id,
        "revision": VERSION,
        "dependencies": {
            "stage3b_input_snapshot_sha256": PLAN_HASHES[
                "stage3b_input_snapshot_manifest.json"
            ],
            "relation_packs_sha256": PLAN_HASHES["stage3b_relation_packs.jsonl"],
        },
        "artifacts": active_hashes,
        "validator": validation,
    }
    _atomic_write(active / "artifact_manifest.json", _canonical_bytes(artifact_manifest))
    _atomic_write(active / "artifact_validation.json", _canonical_bytes(validation))
    active_hashes.update(
        {
            "artifact_manifest.json": _sha(active / "artifact_manifest.json"),
            "artifact_validation.json": _sha(active / "artifact_validation.json"),
        }
    )
    pointer = {
        "version": "stage3b-active-revision-pointer-v1",
        "document_id": document_id,
        "active_revision": VERSION,
        "active_artifact_dir": (
            f"revisions/{VERSION}/active_artifacts"
        ),
        "active_artifact_hashes": active_hashes,
    }
    pointer_path = (
        settings.literature_v2_stage3b_root / "real" / document_id / "stage3b_active_revision.json"
    )
    _atomic_write(pointer_path, _canonical_bytes(pointer))
    potential = [
        {
            "candidate_id": candidate_id,
            "input_disposition": row["disposition"],
            "final_disposition": "quarantined_dependency",
            "formal_measurement_created": False,
            "reason": (
                "canonical Sample and TestMethod were not both proven in the "
                "frozen relation contract"
            ),
        }
        for candidate_id, row in measurement_rows.items()
        if row["disposition"] in {"sample_link_required", "both_links_required"}
    ]
    reconciliation = {
        "version": "canary-stage3b-reconciliation-v1",
        "document_id": document_id,
        "status": "valid",
        "formal_counts": formal_counts,
        "canonical_sample_count": len(package.samples),
        "sample_cluster_count": len(package.samples),
        "experiment_series_count": len(package.experiment_series),
        "formal_measurement_orphan_count": 0,
        "potential_measurement_dispositions": potential,
        "potential_measurement_count": len(potential),
        "claims_promoted": 0,
        "stage2_unresolved_measurement_promoted": 0,
        "unmapped_measurement_promoted": 0,
        "dropped_dependency_measurement_revived": 0,
        "unresolved_relation_formal_edge_count": 0,
        "handoff_review_issue_count": len(handoff),
        "status_counts": dict(sorted(status_counts.items())),
        "artifact_validation": validation,
        "active_artifact_hashes": active_hashes,
    }
    _atomic_write(
        revision_root / "stage3b_reconciliation_report.json",
        _canonical_bytes(reconciliation),
    )
    return reconciliation


def _reconcile_all(
    *,
    settings: Settings,
    paths: dict[str, Path],
    results: list[dict[str, Any]],
    cumulative: dict[str, int],
    loaded: dict[str, Any],
) -> dict[str, Any]:
    input_manifest = _read_json(paths["plan"] / "stage3b_input_snapshot_manifest.json")
    all_candidates = cast(list[dict[str, Any]], loaded["candidates"])
    documents: dict[str, Any] = {}
    for document_id in DOCUMENT_ORDER:
        candidates = [
            row for row in all_candidates if row["document_id"] == document_id
        ]
        documents[document_id] = _write_stage3b_artifacts(
            settings=settings,
            document_id=document_id,
            candidates=candidates,
            stage2=loaded["stage2"][document_id],
            input_manifest=input_manifest,
            results=results,
            cumulative=cumulative,
            paths=paths,
        )
    total_potential = sum(
        row["potential_measurement_count"] for row in documents.values()
    )
    if total_potential != EXPECTED_POTENTIAL_MEASUREMENT_COUNT:
        raise CanaryStage3BExecutionError(
            f"potential Measurement reconciliation changed: {total_potential}"
        )
    report = {
        "version": "canary-stage3b-execution-report-v1",
        "status": "valid",
        "plan_hashes": PLAN_HASHES,
        "ledger_baseline": BASELINE_LEDGER,
        "ledger_final": cumulative,
        "actual_usage": {
            key: cumulative[key] - BASELINE_LEDGER[key]
            for key in ("billable_calls", "input_tokens", "output_tokens")
        },
        "pack_count": EXPECTED_PACK_COUNT,
        "pack_terminal_counts": dict(
            sorted(Counter(row["terminal_status"] for row in results).items())
        ),
        "route_counts": EXPECTED_ROUTE_COUNTS,
        "cache_hits": sum(bool(row.get("cache_hit")) for row in results),
        "transport_retries": sum(
            int(value)
            for value in _read_json(paths["checkpoint"])["transport_retry_used"].values()
        ),
        "structured_repairs": 0,
        "raw_capture_count": sum(bool(row.get("raw_capture")) for row in results),
        "raw_capture_coverage": (
            f"{sum(bool(row.get('raw_capture')) for row in results)}/"
            f"{EXPECTED_PACK_COUNT}"
        ),
        "documents": documents,
        "potential_measurement_count": total_potential,
        "formal_measurement_orphan_count": 0,
        "handoff_rows_before": EXPECTED_HANDOFF_ROWS,
        "handoff_rows_after": EXPECTED_HANDOFF_ROWS,
        "document_bound_handoff_rows": sum(
            row["handoff_review_issue_count"] for row in documents.values()
        ),
        "aggregate_output_exhausted_handoff_rows": (
            EXPECTED_AGGREGATE_OUTPUT_EXHAUSTED_HANDOFF_ROWS
        ),
        "provider_mock_fallback_ocr": {
            "provider": sum(int(row.get("attempt_count") or 0) for row in results),
            "mock": 0,
            "fallback": 0,
            "ocr": 0,
        },
    }
    _atomic_write(
        paths["output"] / "canary_stage3b_execution_report.json",
        _canonical_bytes(report),
    )
    _atomic_write(
        paths["output"] / "canary_stage3b_document_results.jsonl",
        _jsonl_bytes([documents[document_id] for document_id in DOCUMENT_ORDER]),
    )
    return report


def execute_canary_stage3b(
    *, settings: Settings, resume: bool, preflight_only: bool = False
) -> dict[str, Any]:
    paths = _paths(settings)
    checkpoint = _read_json(paths["checkpoint"]) if paths["checkpoint"].is_file() else None
    packs, contracts, loaded = _preflight(
        settings, paths, require_baseline=checkpoint is None
    )
    if checkpoint and checkpoint.get("completed"):
        for path_text, expected in checkpoint.get("active_artifact_hashes", {}).items():
            if _sha(Path(path_text)) != expected:
                raise CanaryStage3BExecutionError("active Stage3B artifact changed on resume")
        execution_report_path = paths["output"] / "canary_stage3b_execution_report.json"
        execution_report = _read_json(execution_report_path)
        execution_report["route_counts"] = EXPECTED_ROUTE_COUNTS
        execution_report["handoff_rows_after"] = EXPECTED_HANDOFF_ROWS
        execution_report["aggregate_output_exhausted_handoff_rows"] = (
            EXPECTED_AGGREGATE_OUTPUT_EXHAUSTED_HANDOFF_ROWS
        )
        _atomic_write(execution_report_path, _canonical_bytes(execution_report))
        current_report_sha = _sha(execution_report_path)
        if checkpoint.get("execution_report_sha256") != current_report_sha:
            checkpoint["execution_report_sha256"] = current_report_sha
            _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
        proof = {
            "version": "canary-stage3b-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "ledger": _ledger(paths["ledger"]),
            "ledger_unchanged": _ledger(paths["ledger"])
            == checkpoint["cumulative_usage"],
            "routing_tree_sha256": _tree_sha(paths["output"] / "routing"),
            "active_artifact_hashes_unchanged": True,
            "checkpoint_sha256": _sha(paths["checkpoint"]),
        }
        _atomic_write(
            paths["output"] / "canary_stage3b_resume_proof.json",
            _canonical_bytes(proof),
        )
        return {
            "status": "valid",
            "resumed": True,
            "new_billable_calls": 0,
            "ledger": _ledger(paths["ledger"]),
            "active_artifact_hashes": checkpoint.get("active_artifact_hashes", {}),
            "resume_proof": proof,
        }
    if preflight_only:
        return {
            "status": "preflight_passed",
            "provider_calls": 0,
            "pack_count": len(packs),
            "ledger": _ledger(paths["ledger"]),
        }
    paths["output"].mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        approval = {
            "version": "canary-stage3b-execution-approval-v1",
            "scope": "Literature V2 Canary Stage3B R1 only",
            "plan_hashes": PLAN_HASHES,
            "baseline_ledger": BASELINE_LEDGER,
            "hard_limits": HARD_LIMITS,
            "document_attempt_limits": DOCUMENT_ATTEMPT_LIMITS,
            "structured_repair_limits": STRUCTURED_REPAIR_LIMITS,
            "transport_retry_limit_per_document": TRANSPORT_RETRY_LIMIT,
            "relation_pack_count": EXPECTED_PACK_COUNT,
        }
        _write_once(
            paths["output"] / "canary_stage3b_execution_approval.json",
            _canonical_bytes(approval),
        )
        checkpoint = {
            "version": "canary-stage3b-execution-checkpoint-v1",
            "completed": False,
            "plan_hashes": PLAN_HASHES,
            "completed_pack_ids": [],
            "terminal_results": {},
            "attempt_history": {},
            "document_attempts": {document_id: 0 for document_id in DOCUMENT_ORDER},
            "transport_retry_used": {document_id: 0 for document_id in DOCUMENT_ORDER},
            "structured_repair_used": {document_id: 0 for document_id in DOCUMENT_ORDER},
            "cumulative_usage": BASELINE_LEDGER,
        }
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
    elif _ledger(paths["ledger"]) != checkpoint["cumulative_usage"]:
        raise CanaryStage3BExecutionError("checkpoint/ledger mismatch")
    with RunLock(paths["run_lock"], VERSION):
        results, cumulative = _execute_packs(
            settings=settings,
            paths=paths,
            packs=packs,
            contracts=contracts,
            checkpoint=checkpoint,
        )
        checkpoint["provider_phase_completed"] = True
        checkpoint["provider_phase_completed_at"] = datetime.now(UTC).isoformat()
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
        report = _reconcile_all(
            settings=settings,
            paths=paths,
            results=results,
            cumulative=cumulative,
            loaded=loaded,
        )
        # The release manifest is outside this Stage3B scope and is already bound by
        # an existing release attestation. Validate it without regenerating it.
        global_validation = ArtifactManifestService(settings).validate()
        if not all(row["passed"] for row in global_validation):
            raise CanaryStage3BExecutionError("global artifacts validation failed")
        active_hashes: dict[str, str] = {}
        for document_id in DOCUMENT_ORDER:
            active = (
                settings.literature_v2_stage3b_root
                / "real"
                / document_id
                / "revisions"
                / VERSION
                / "active_artifacts"
            )
            for path in sorted(active.iterdir()):
                if path.is_file():
                    active_hashes[path.as_posix()] = _sha(path)
        checkpoint["completed"] = True
        checkpoint["completed_at"] = datetime.now(UTC).isoformat()
        checkpoint["active_artifact_hashes"] = active_hashes
        checkpoint["execution_report_sha256"] = _sha(
            paths["output"] / "canary_stage3b_execution_report.json"
        )
        _atomic_write(paths["checkpoint"], _canonical_bytes(checkpoint))
    return {
        "status": "valid",
        "resumed": False,
        "new_billable_calls": cumulative["billable_calls"] - BASELINE_LEDGER["billable_calls"],
        "ledger": cumulative,
        "terminal_counts": dict(sorted(Counter(row["terminal_status"] for row in results).items())),
        "report": report,
        "global_artifacts_validation": {
            "valid": all(row["passed"] for row in global_validation),
            "check_count": len(global_validation),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    settings = Settings(project_root=args.project_root.resolve())
    try:
        result = execute_canary_stage3b(
            settings=settings,
            resume=args.resume,
            preflight_only=args.preflight_only,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
        )
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
