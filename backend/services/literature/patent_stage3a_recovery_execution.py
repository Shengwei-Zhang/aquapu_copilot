"""Execute the frozen PAT-666252D84970 Stage 3A recovery request."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    request_token_contract,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.artifact_manifest import ArtifactManifestService
from backend.services.literature.parsers.base import sha256_file
from backend.services.literature.patent_stage3a_recovery_planner import (
    DOCUMENT_ID,
    INHERITANCE_CHUNKS,
    PATENT_INHERITANCE_SYSTEM_PROMPT,
    PLAN_VERSION,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    PatentInheritanceResponse,
    _read_json,
    _read_jsonl,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import (
    validate_stage3a_artifact_set,
)
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportRetryPool,
    TransportRetryStopped,
    execute_with_transport_retry,
)

APPROVED_HASHES = {
    "patent_stage3a_recovery_input_snapshot.json": (
        "0af457a13b125fc1a583bceb5578a3f9727a2ef0f3d6e4e7f3dacc324aea7d7d"
    ),
    "patent_stage3a_reuse_validation.json": (
        "748c44b52a1fa392e969ee2ada4535b21d3c78463cbe8c5026faad71f229d5ad"
    ),
    "patent_stage3a_output_feasibility.json": (
        "8291bdba7b4345215034d9c27ec24767ad72008813dedb6c06c712c0eac0eeba"
    ),
    "patent_stage3a_execution_proposal.json": (
        "25248a80c5e18c807f88e551c0c96e488e3a3cbfc7aa5231067a558b240f75b3"
    ),
    "patent_stage3a_budget_proposal.json": (
        "7ad6ba41bfbe4d528b35a176a6751c7e0df468fc3c8f083d99038422315d01f7"
    ),
    "patent_stage3a_stability_proof.json": (
        "442297a12ea2929fc1163b727b1fa93493750fec858f0589e0e2ea74eb25f877"
    ),
}
APPROVED_SOURCE_SHA256 = (
    "666252d849709c5f8c05f6b28c6aa8bec63774354b9fb5930493b0f6c5dd9cd9"
)
APPROVED_LEDGER_SHA256 = (
    "668c22c0d7e601336d4df77ed04314397d2bacbdd791ba2a154a7b4ddde6d75c"
)
EXECUTION_ID = "PATREC-713B73B21D11509A43A4"
APPROVED_REQUEST_SHA256 = (
    "48d1fcd4baa03d31f00636c1676d771798cb30d2d71a07df8697b3b72ada68dd"
)
APPROVED_CACHE_KEY = (
    "b34e93573c76285fb27a12c651777386f140d0cef5a103867b2bd769b5fd1768"
)
APPROVED_EVIDENCE_IDS = {
    "EVD-0677DF4F6026B25FC8BC",
    "EVD-8A6EF611E8FD2DDBA6B9",
    "EVD-AFE42224361C30FC4347",
    "EVD-C4C6845ABFFA4ED63D3A",
}
BASELINE_USAGE = {
    "provider_calls": 40,
    "input_tokens": 333_119,
    "output_tokens": 226_853,
    "cache_hits": 15,
}
HARD_LIMITS = {
    "provider_calls": 44,
    "input_tokens": 346_903,
    "output_tokens": 250_853,
}
ACTIVE_REVISION = "patent-stage3a-recovery-execution-r1"
POLICY_VERSION = "patent-stage3a-recovery-execution-v1"


class PatentRecoveryExecutionError(RuntimeError):
    """The approved patent recovery failed closed."""


class _NoEmbedding:
    def embed(self, _texts: list[str]) -> list[list[float]]:
        raise PatentRecoveryExecutionError("embedding is prohibited in Stage 3A recovery")


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        + "\n"
        for row in rows
    ).encode("utf-8")


def _canonical_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_once(path: Path, data: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != data:
            raise PatentRecoveryExecutionError(
                f"write-once artifact changed: {path.name}"
            )
        return
    _atomic_write(path, data)


def _ledger_usage(path: Path) -> dict[str, int]:
    payload = _read_json(path)
    return {
        key: int(payload.get(key) or 0)
        for key in ("provider_calls", "input_tokens", "output_tokens", "cache_hits")
    }


def _persist_ledger(
    path: Path, budgeted: BudgetedRoutedProvider
) -> dict[str, int]:
    delta = budgeted.snapshot()
    cumulative = {
        "provider_calls": BASELINE_USAGE["provider_calls"] + delta["billable_calls"],
        "input_tokens": BASELINE_USAGE["input_tokens"] + delta["input_tokens"],
        "output_tokens": BASELINE_USAGE["output_tokens"] + delta["output_tokens"],
        "cache_hits": BASELINE_USAGE["cache_hits"],
    }
    for key in ("provider_calls", "input_tokens", "output_tokens"):
        if cumulative[key] > HARD_LIMITS[key]:
            raise PatentRecoveryExecutionError(f"cumulative {key} limit exceeded")
    _atomic_write(path, _canonical_bytes(cumulative))
    return cumulative


def _paths(settings: Settings) -> dict[str, Path]:
    stage3a = settings.literature_v2_stage3a_root / "real" / DOCUMENT_ID
    stage4 = (
        settings.literature_v2_corpus_root
        / "10_stage4b1/documents/real"
        / DOCUMENT_ID
    )
    return {
        "source": settings.literature_v2_corpus_root
        / "patents/CN202511999070_FullTextImage.pdf",
        "stage2": settings.literature_v2_stage2_root / "real" / DOCUMENT_ID,
        "stage3a": stage3a,
        "stage4": stage4,
        "planning": stage3a / "revisions" / PLAN_VERSION,
        "active": stage3a / "revisions" / ACTIVE_REVISION,
        "ledger": stage4 / "billable_budget_ledger.json",
        "routing": stage3a.parent / "routing_usage.csv",
        "pointer": stage3a / "stage3a_active_revision.json",
    }


def _build_runtime_request(
    settings: Settings, paths: dict[str, Path]
) -> tuple[
    TaskContext,
    list[dict[str, str]],
    dict[str, Any],
    dict[str, Any],
    set[str],
]:
    chunks = {
        row["chunk_id"]: row for row in _read_jsonl(paths["stage2"] / "chunks.jsonl")
    }
    candidates = _read_jsonl(paths["stage3a"] / "extraction_candidates.jsonl")
    inheritance_chunk = chunks[next(iter(INHERITANCE_CHUNKS))]
    compact_candidates = [
        {
            "candidate_id": row["candidate_id"],
            "candidate_type": row["candidate_type"],
            "validation_status": row["validation_status"],
            "disposition": row.get("disposition"),
            "sample_code_raw": row.get("raw_payload", {}).get("sample_code_raw"),
            "source_quote": row.get("raw_payload", {}).get("source_quote"),
            "evidence_ids": row.get("evidence_ids") or [],
        }
        for row in candidates
        if row["candidate_type"] == "sample_mention"
        and any(
            token
            in json.dumps(row.get("raw_payload") or {}, ensure_ascii=False)
            for token in ("实施例1", "对比例2")
        )
    ]
    target_ids = sorted(APPROVED_EVIDENCE_IDS)
    user_payload = {
        "document_id": DOCUMENT_ID,
        "document_type": "patent",
        "target_relation": "comparative_example_2_inherits_example_1_except_S7",
        "target_evidence_ids": target_ids,
        "allowed_evidence_ids": target_ids,
        "allowed_existing_candidate_ids": sorted(
            row["candidate_id"] for row in compact_candidates
        ),
        "existing_sample_candidates": compact_candidates,
        "context": {
            "chunk_id": inheritance_chunk["chunk_id"],
            "section_roles": inheritance_chunk["section_roles"],
            "source_page_ids": inheritance_chunk["source_page_ids"],
            "source_block_ids": inheritance_chunk["source_block_ids"],
            "source_spans": [
                span
                for span in inheritance_chunk.get("source_spans") or []
                if span.get("evidence_id") in target_ids
            ],
            "text": inheritance_chunk["text"],
            "table_context": [],
            "table_cell_source_gap": True,
        },
        "semantic_constraints": {
            "claims_ranges_are_measurements": False,
            "summary_ranges_are_executed_facts": False,
            "required_inheritance_fields": [
                "inherited_from_example",
                "overrides",
                "unchanged_fields",
                "unresolved_inheritance",
            ],
        },
    }
    messages = [
        {"role": "system", "content": PATENT_INHERITANCE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True),
        },
    ]
    context = TaskContext(
        task_type=TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION,
        complexity=TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        document_type="patent",
        language="zh",
        input_token_estimate=sum(
            int(row.get("token_estimate") or 0) for row in chunks.values()
        ),
        page_count=10,
        sample_count=len(compact_candidates),
        has_cross_page_context=True,
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": 6000,
            "strict_no_recovery": True,
            "recovery_branch": "patent_inheritance_recovery_v1",
        },
    )
    routed = _execution_settings(settings, paths["stage3a"])
    executor = create_routed_executor(
        routed,
        provider=cast(Any, _PreflightNoCallProvider()),
    )
    decision = executor.router.route(context)
    request = build_provider_request(
        decision,
        _with_response_schema(messages, PatentInheritanceResponse),
    )
    contract = request_token_contract(decision, request)
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    allowed_candidates = {str(row["candidate_id"]) for row in compact_candidates}
    return (
        context,
        messages,
        request,
        {
            "cache_key": cache_key,
            "request_sha256": _payload_hash(request),
            "route": decision,
            "token_contract": contract,
        },
        allowed_candidates,
    )


class _PreflightNoCallProvider:
    last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(self, *_args: Any, **_kwargs: Any) -> str:
        raise PatentRecoveryExecutionError("provider called during zero-call preflight")


def validate_inheritance_response(
    response: PatentInheritanceResponse,
    *,
    allowed_candidate_ids: set[str],
) -> None:
    decisions = response.decisions
    ids = [decision.evidence_id for decision in decisions]
    if len(ids) != 4 or set(ids) != APPROVED_EVIDENCE_IDS or len(ids) != len(set(ids)):
        raise PatentRecoveryExecutionError("inheritance response target coverage is not 4/4")
    for decision in decisions:
        evidence = set(decision.evidence_ids)
        if not evidence or decision.evidence_id not in evidence:
            raise PatentRecoveryExecutionError(
                f"{decision.evidence_id}: own evidence must support the decision"
            )
        if not evidence <= APPROVED_EVIDENCE_IDS:
            raise PatentRecoveryExecutionError(
                f"{decision.evidence_id}: response cited out-of-scope evidence"
            )
        if not set(decision.existing_candidate_ids) <= allowed_candidate_ids:
            raise PatentRecoveryExecutionError(
                f"{decision.evidence_id}: response cited unknown candidate"
            )
        if decision.inherited_from_example not in {None, "实施例1"}:
            raise PatentRecoveryExecutionError("inheritance source must be 实施例1")
        if decision.unchanged_fields and decision.inherited_from_example != "实施例1":
            raise PatentRecoveryExecutionError(
                "unchanged fields require explicit 实施例1 inheritance"
            )
        if decision.disposition == "new_candidate_required":
            raise PatentRecoveryExecutionError(
                "the frozen relation repair may not create a new fact candidate"
            )


def _preflight(settings: Settings) -> dict[str, Any]:
    paths = _paths(settings)
    missing: list[str] = []
    for name in APPROVED_HASHES:
        path = paths["planning"] / name
        if not path.is_file() or sha256_file(path) != APPROVED_HASHES[name]:
            missing.append(name)
    if missing:
        raise PatentRecoveryExecutionError(
            "frozen planning artifact mismatch: " + ",".join(missing)
        )
    if sha256_file(paths["source"]) != APPROVED_SOURCE_SHA256:
        raise PatentRecoveryExecutionError("source SHA changed")
    if sha256_file(paths["ledger"]) != APPROVED_LEDGER_SHA256:
        raise PatentRecoveryExecutionError("ledger baseline SHA changed")
    if _ledger_usage(paths["ledger"]) != BASELINE_USAGE:
        raise PatentRecoveryExecutionError("ledger baseline usage changed")
    stage2_validation = validate_stage2_artifact_set(paths["stage2"])
    if not stage2_validation.get("valid"):
        raise PatentRecoveryExecutionError("Stage 2 is no longer valid")
    reuse = _read_json(
        paths["planning"] / "patent_stage3a_reuse_validation.json"
    )
    if (
        reuse.get("completed_batch_count") != 7
        or reuse.get("reusable_batch_count") != 7
        or reuse.get("incompatible_batch_count") != 0
    ):
        raise PatentRecoveryExecutionError("frozen seven-batch reuse gate changed")
    proposal = _read_json(
        paths["planning"] / "patent_stage3a_execution_proposal.json"
    )
    units = proposal.get("execution_units") or []
    if len(units) != 1 or units[0].get("execution_unit_id") != EXECUTION_ID:
        raise PatentRecoveryExecutionError("approved execution set changed")
    unit = units[0]
    if (
        unit.get("canonical_request_sha256") != APPROVED_REQUEST_SHA256
        or unit.get("cache_key") != APPROVED_CACHE_KEY
        or set(unit.get("target_evidence_ids") or []) != APPROVED_EVIDENCE_IDS
        or unit.get("route", {}).get("model_tier") != "pro"
        or unit.get("route", {}).get("thinking") != "enabled"
        or unit.get("route", {}).get("reasoning_effort") != "medium"
        or int(unit.get("route", {}).get("max_output_tokens") or 0) != 6000
    ):
        raise PatentRecoveryExecutionError("approved request contract changed")
    context, messages, request, runtime, allowed_candidates = _build_runtime_request(
        settings, paths
    )
    decision = runtime["route"]
    if (
        runtime["request_sha256"] != APPROVED_REQUEST_SHA256
        or runtime["cache_key"] != APPROVED_CACHE_KEY
        or decision.model_tier.value != "pro"
        or decision.thinking_mode.value != "enabled"
        or decision.reasoning_effort != "medium"
        or decision.max_output_tokens != 6000
        or decision.max_retries != 0
        or int(runtime["token_contract"]["serialized_request_token_count"]) != 2552
    ):
        raise PatentRecoveryExecutionError(
            "runtime request no longer matches frozen request bytes"
        )
    if paths["stage3a"].joinpath("run.lock").exists():
        raise PatentRecoveryExecutionError("run.lock exists before execution")
    return {
        "paths": paths,
        "context": context,
        "messages": messages,
        "request": request,
        "runtime": runtime,
        "allowed_candidate_ids": allowed_candidates,
        "unit": unit,
        "stage2_validation": stage2_validation,
    }


def _approval_artifact(paths: dict[str, Path]) -> Path:
    path = paths["active"] / "patent_stage3a_recovery_budget_approval.json"
    _write_once(
        path,
        _canonical_bytes(
            {
                "version": "patent-stage3a-recovery-budget-approval-v1",
                "document_id": DOCUMENT_ID,
                "approved_execution_id": EXECUTION_ID,
                "approved_artifact_sha256": APPROVED_HASHES,
                "source_sha256": APPROVED_SOURCE_SHA256,
                "ledger_baseline_sha256": APPROVED_LEDGER_SHA256,
                "ledger_baseline": BASELINE_USAGE,
                "cumulative_hard_limits": HARD_LIMITS,
                "request_sha256": APPROVED_REQUEST_SHA256,
                "cache_key": APPROVED_CACHE_KEY,
                "route": {
                    "provider": "deepseek",
                    "model_tier": "pro",
                    "thinking": "enabled",
                    "reasoning_effort": "medium",
                    "configured_output_tokens": 6000,
                },
                "transport_retry_policy": "transport-retry-policy-v2",
                "transport_retry_reserve": 3,
                "stage3b_authorized": False,
            }
        ),
    )
    return path


def _attempt_checkpoint(
    paths: dict[str, Path],
    attempts: list[dict[str, Any]],
    cumulative: dict[str, int],
) -> None:
    _atomic_write(
        paths["active"] / "patent_stage3a_recovery_execution_checkpoint.json",
        _canonical_bytes(
            {
                "version": POLICY_VERSION,
                "document_id": DOCUMENT_ID,
                "execution_id": EXECUTION_ID,
                "request_sha256": APPROVED_REQUEST_SHA256,
                "cache_key": APPROVED_CACHE_KEY,
                "attempts": attempts,
                "cumulative_usage": cumulative,
                "completed": bool(attempts and attempts[-1]["status"] == "succeeded"),
            }
        ),
    )


def _execute_provider(
    settings: Settings, preflight: dict[str, Any]
) -> dict[str, Any]:
    paths = preflight["paths"]
    routed = _execution_settings(settings, paths["stage3a"])
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed, cast(Any, _NoEmbedding())),
        RealAPIBudget(
            max_billable_calls=HARD_LIMITS["provider_calls"]
            - BASELINE_USAGE["provider_calls"],
            max_input_tokens=HARD_LIMITS["input_tokens"]
            - BASELINE_USAGE["input_tokens"],
            max_output_tokens=HARD_LIMITS["output_tokens"]
            - BASELINE_USAGE["output_tokens"],
        ),
    )
    capturing = RawCapturingRoutedProvider(
        budgeted,
        capture_root=paths["active"] / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    executor = create_routed_executor(routed, provider=capturing)
    attempts: list[dict[str, Any]] = []
    call_number = 0
    captures: list[dict[str, Any]] = []

    def identity() -> RequestIdentity:
        runtime = _build_runtime_request(settings, paths)[3]
        decision = runtime["route"]
        return RequestIdentity(
            canonical_request_sha256=str(runtime["request_sha256"]),
            cache_key=str(runtime["cache_key"]),
            dependency_hash=str(preflight["unit"]["dependency_hash"]),
            model_name=str(decision.model_name),
            model_tier=decision.model_tier.value,
            thinking_mode=decision.thinking_mode.value,
            reasoning_effort=decision.reasoning_effort,
            configured_max_output_tokens=decision.max_output_tokens,
        )

    frozen_identity = identity()

    def call() -> Any:
        nonlocal call_number
        call_number += 1
        capturing.bind(
            RawCaptureContext(
                document_id=DOCUMENT_ID,
                execution_unit_id=EXECUTION_ID,
                attempt_id=f"{EXECUTION_ID}-attempt-{call_number}",
                canonical_request_sha256=APPROVED_REQUEST_SHA256,
                cache_key=APPROVED_CACHE_KEY,
                provider="deepseek",
                model=str(preflight["runtime"]["route"].model_name),
                route={
                    "model_tier": "pro",
                    "thinking_mode": "enabled",
                    "reasoning_effort": "medium",
                },
                thinking={
                    "mode": "enabled",
                    "reasoning_effort": "medium",
                    "max_tokens": 6000,
                },
            )
        )
        result = executor.execute(
            context=preflight["context"],
            messages=preflight["messages"],
            response_model=PatentInheritanceResponse,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            allow_model_fallback=False,
            bypass_cache=True,
            write_cache=True,
            parsed_result_validator=lambda response: validate_inheritance_response(
                response,
                allowed_candidate_ids=preflight["allowed_candidate_ids"],
            ),
        )
        if capturing.last_capture is None:
            raise PatentRecoveryExecutionError("raw response was not captured")
        captures.append(dict(capturing.last_capture))
        return result

    def on_attempt(row: dict[str, Any]) -> None:
        attempts.append(dict(row))
        cumulative = _persist_ledger(paths["ledger"], budgeted)
        _attempt_checkpoint(paths, attempts, cumulative)

    try:
        outcome = execute_with_transport_retry(
            call=call,
            identity=frozen_identity,
            current_identity=identity,
            retry_pool=TransportRetryPool(limit=3),
            max_transport_retries=3,
            usage_snapshot=budgeted.snapshot,
            on_attempt=on_attempt,
            delays=(3.0, 10.0, 30.0),
        )
    except TransportRetryStopped as exc:
        failure = {
            "version": POLICY_VERSION,
            "document_id": DOCUMENT_ID,
            "execution_id": EXECUTION_ID,
            "status": "provider_failed",
            "error_type": type(exc.cause).__name__,
            "error": str(exc.cause),
            "attempts": exc.attempts,
            "raw_captures": captures,
            "cumulative_usage": _ledger_usage(paths["ledger"]),
            "retry_scope": "transport_only",
            "stage3b_started": False,
        }
        _write_once(
            paths["active"] / "patent_stage3a_recovery_failure.json",
            _canonical_bytes(failure),
        )
        raise PatentRecoveryExecutionError(str(exc)) from exc
    result = outcome.value
    if (
        result.parsed_result is None
        or result.cache_hit
        or result.fallback_used
        or not captures
    ):
        raise PatentRecoveryExecutionError("provider success contract violated")
    cumulative = _persist_ledger(paths["ledger"], budgeted)
    response_payload = result.parsed_result.model_dump(mode="json")
    provider_result = {
        "version": "patent-stage3a-recovery-provider-result-v1",
        "document_id": DOCUMENT_ID,
        "execution_id": EXECUTION_ID,
        "status": "provider_completed",
        "request_sha256": APPROVED_REQUEST_SHA256,
        "cache_key": APPROVED_CACHE_KEY,
        "response": response_payload,
        "response_sha256": _canonical_hash(response_payload),
        "raw_capture": captures[-1],
        "attempts": outcome.attempts,
        "route": {
            "model": result.model_name,
            "model_tier": result.route_decision.model_tier.value,
            "thinking": result.thinking_mode.value,
            "reasoning_effort": result.reasoning_effort,
        },
        "provider_provenance": [
            row.model_dump(mode="json") for row in result.provider_provenance
        ],
        "usage_delta": budgeted.snapshot(),
        "cumulative_usage": cumulative,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "reasoning_content_used_as_answer": False,
    }
    result_path = paths["active"] / "patent_stage3a_recovery_provider_result.json"
    _write_once(result_path, _canonical_bytes(provider_result))
    return provider_result


def _final_dispositions(
    planning_dispositions: list[dict[str, Any]],
    response: PatentInheritanceResponse,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    decisions = {decision.evidence_id: decision for decision in response.decisions}
    final: list[dict[str, Any]] = []
    field_trace: dict[str, list[dict[str, Any]]] = {
        "inherited_fields": [],
        "override_fields": [],
        "unchanged_fields": [],
        "unresolved_fields": [],
    }
    mapping = {
        "excluded_claims_range": "excluded_claim",
        "excluded_secondary": "excluded_secondary",
        "context_only_advisory_range": "context_only",
        "unresolved_source_table_cells_missing": "unresolved_table_cell",
    }
    for row in planning_dispositions:
        evidence_id = str(row["evidence_id"])
        if not row["provider_required"]:
            final.append(
                {
                    **row,
                    "final_disposition": mapping[str(row["disposition"])],
                    "candidate_ids": [],
                    "candidate_created": False,
                    "source": "python_deterministic",
                }
            )
            continue
        decision = decisions[evidence_id]
        if decision.unresolved_inheritance or decision.disposition == "unresolved_inheritance":
            disposition = "unresolved_inheritance"
        elif decision.overrides:
            disposition = "overridden"
        elif decision.unchanged_fields or decision.inherited_from_example:
            disposition = "inherited"
        else:
            disposition = "unresolved_inheritance"
        evidence_ids = sorted(set(decision.evidence_ids))
        for field in decision.unchanged_fields:
            trace = {"field": field, "evidence_ids": evidence_ids}
            field_trace["inherited_fields"].append(trace)
            field_trace["unchanged_fields"].append(trace)
        for field in decision.overrides:
            field_trace["override_fields"].append(
                {"field": field, "evidence_ids": evidence_ids}
            )
        if disposition == "unresolved_inheritance":
            field_trace["unresolved_fields"].append(
                {
                    "field": "unspecified_inheritance_scope",
                    "evidence_ids": evidence_ids,
                }
            )
        final.append(
            {
                **row,
                "final_disposition": disposition,
                "candidate_ids": list(decision.existing_candidate_ids),
                "candidate_created": False,
                "source": "deepseek_then_python_validated",
                "llm_decision": decision.model_dump(mode="json"),
            }
        )
    final.sort(key=lambda row: str(row["evidence_id"]))
    if (
        len(final) != 94
        or len({str(row["evidence_id"]) for row in final}) != 94
    ):
        raise PatentRecoveryExecutionError("94/94 evidence disposition closure failed")
    return final, field_trace


def _materialize_active_revision(
    settings: Settings,
    preflight: dict[str, Any],
    provider_result: dict[str, Any],
) -> dict[str, Any]:
    paths = preflight["paths"]
    active = paths["active"]
    planning_snapshot = _read_json(
        paths["planning"] / "patent_stage3a_recovery_input_snapshot.json"
    )
    response = PatentInheritanceResponse.model_validate(provider_result["response"])
    dispositions, field_trace = _final_dispositions(
        planning_snapshot["evidence_disposition_plan"], response
    )
    source_candidates = _read_jsonl(paths["stage3a"] / "extraction_candidates.jsonl")
    ids = [str(row["candidate_id"]) for row in source_candidates]
    payload_hash_by_id: dict[str, str] = {}
    same_id_different_payload = 0
    for row in source_candidates:
        candidate_id = str(row["candidate_id"])
        digest = _canonical_hash(row)
        if candidate_id in payload_hash_by_id and payload_hash_by_id[candidate_id] != digest:
            same_id_different_payload += 1
        payload_hash_by_id[candidate_id] = digest
    if len(ids) != len(set(ids)) or same_id_different_payload:
        raise PatentRecoveryExecutionError("candidate identity conflict detected")

    _write_once(
        active / "extraction_candidates.jsonl",
        (paths["stage3a"] / "extraction_candidates.jsonl").read_bytes(),
    )
    _write_once(
        active / "extraction_issues.jsonl",
        (paths["stage3a"] / "extraction_issues.jsonl").read_bytes(),
    )
    coverage = _read_json(paths["stage3a"] / "extraction_coverage.json")
    coverage["missed_evidence_ids"] = []
    coverage["recovery_evidence_disposition_count"] = 94
    coverage["recovery_evidence_disposition_counts"] = dict(
        sorted(Counter(row["final_disposition"] for row in dispositions).items())
    )
    coverage["recovery_plan_version"] = PLAN_VERSION
    _write_once(active / "extraction_coverage.json", _canonical_bytes(coverage))

    usage = _read_json(paths["stage3a"] / "usage_report.json")
    delta = provider_result["usage_delta"]
    usage["provider_calls"] = int(usage.get("provider_calls") or 0) + int(
        delta["billable_calls"]
    )
    usage["real_provider_calls"] = int(usage.get("real_provider_calls") or 0) + int(
        delta["billable_calls"]
    )
    usage["input_tokens"] = int(usage.get("input_tokens") or 0) + int(
        delta["input_tokens"]
    )
    usage["output_tokens"] = int(usage.get("output_tokens") or 0) + int(
        delta["output_tokens"]
    )
    usage["routes"] = [
        *(usage.get("routes") or []),
        "literature_cross_pack_fact_resolution:pro:enabled:medium",
    ]
    usage["provider_runs"] = [
        *(usage.get("provider_runs") or []),
        *provider_result["provider_provenance"],
    ]
    usage["mock_calls"] = 0
    usage["fallback_calls"] = 0
    _write_once(active / "usage_report.json", _canonical_bytes(usage))

    report = _read_json(paths["stage3a"] / "stage3a_report.json")
    report["provider_runs"] = [
        *(report.get("provider_runs") or []),
        *provider_result["provider_provenance"],
    ]
    report["patent_recovery"] = {
        "plan_version": PLAN_VERSION,
        "execution_id": EXECUTION_ID,
        "evidence_disposition_count": 94,
        "field_trace": field_trace,
        "claims_promoted": 0,
        "missing_table_measurements_promoted": 0,
        "candidate_count_changed": False,
    }
    _write_once(active / "stage3a_report.json", _canonical_bytes(report))
    _write_once(
        active / "stage3a_batch_progress.json",
        (paths["stage3a"] / "stage3a_batch_progress.json").read_bytes(),
    )
    disposition_path = active / "patent_stage3a_evidence_dispositions.jsonl"
    _write_once(disposition_path, _canonical_jsonl(dispositions))

    standard_names = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_coverage.json",
        "usage_report.json",
        "stage3a_report.json",
    )
    checkpoint = {
        "version": "patent-stage3a-recovery-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "completed": True,
        "active_revision": ACTIVE_REVISION,
        "input_stage3a_sha256": {
            name: sha256_file(paths["stage3a"] / name)
            for name in standard_names
        },
        "artifacts": {
            name.removesuffix(".json").removesuffix(".jsonl"): {
                "path": name,
                "sha256": sha256_file(active / name),
            }
            for name in standard_names
        },
        "evidence_dispositions": {
            "path": disposition_path.name,
            "sha256": sha256_file(disposition_path),
            "count": 94,
        },
        "provider_result_sha256": sha256_file(
            active / "patent_stage3a_recovery_provider_result.json"
        ),
    }
    _write_once(active / "stage3a_checkpoint.json", _canonical_bytes(checkpoint))

    validation = validate_stage3a_artifact_set(active)
    if not validation.get("valid"):
        raise PatentRecoveryExecutionError(
            "active Stage 3A revision invalid: "
            + "; ".join(validation.get("issues") or [])
        )
    type_counts = Counter(str(row["candidate_type"]) for row in source_candidates)
    status_counts = Counter(str(row["validation_status"]) for row in source_candidates)
    reconciliation = {
        "version": "patent-stage3a-recovery-reconciliation-v1",
        "document_id": DOCUMENT_ID,
        "status": "valid",
        "active_revision": ACTIVE_REVISION,
        "evidence_disposition_count": len(dispositions),
        "evidence_disposition_counts": dict(
            sorted(Counter(row["final_disposition"] for row in dispositions).items())
        ),
        "candidate_count": len(source_candidates),
        "candidate_type_counts": dict(sorted(type_counts.items())),
        "candidate_validation_status_counts": dict(sorted(status_counts.items())),
        "candidate_id_unique": len(ids) == len(set(ids)),
        "same_id_different_payload_count": same_id_different_payload,
        "candidate_created_count": 0,
        "claims_promoted_count": 0,
        "missing_table_measurement_promoted_count": 0,
        "inheritance_field_trace": field_trace,
        "stage3a_validation": validation,
        "stage3b_started": False,
        "database_writes": 0,
        "review_workbook_generated": False,
        "release_attestation_generated": False,
    }
    _write_once(
        active / "patent_stage3a_reconciliation_report.json",
        _canonical_bytes(reconciliation),
    )
    manifest_names = [
        *standard_names,
        "stage3a_batch_progress.json",
        "stage3a_checkpoint.json",
        "patent_stage3a_evidence_dispositions.jsonl",
        "patent_stage3a_recovery_provider_result.json",
        "patent_stage3a_reconciliation_report.json",
        "patent_stage3a_recovery_budget_approval.json",
        "patent_stage3a_recovery_execution_checkpoint.json",
    ]
    manifest = {
        "version": "patent-stage3a-recovery-artifact-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "revision": ACTIVE_REVISION,
        "source_sha256": APPROVED_SOURCE_SHA256,
        "planning_artifact_sha256": APPROVED_HASHES,
        "artifacts": {
            name: {"sha256": sha256_file(active / name)}
            for name in manifest_names
        },
        "validator": validation,
    }
    _write_once(
        active / "patent_stage3a_artifact_manifest.json",
        _canonical_bytes(manifest),
    )
    pointer = {
        "version": "stage3a-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "active_revision": ACTIVE_REVISION,
        "revision_path": active.relative_to(paths["stage3a"]).as_posix(),
        "manifest_sha256": sha256_file(
            active / "patent_stage3a_artifact_manifest.json"
        ),
        "status": "valid",
    }
    _atomic_write(paths["pointer"], _canonical_bytes(pointer))
    return reconciliation


def _resume_only(settings: Settings) -> dict[str, Any]:
    paths = _paths(settings)
    pointer = _read_json(paths["pointer"])
    if pointer.get("active_revision") != ACTIVE_REVISION:
        raise PatentRecoveryExecutionError("active Stage 3A revision pointer changed")
    active = paths["active"]
    manifest = _read_json(active / "patent_stage3a_artifact_manifest.json")
    protected_names = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_coverage.json",
        "usage_report.json",
        "stage3a_report.json",
        "stage3a_checkpoint.json",
        "patent_stage3a_evidence_dispositions.jsonl",
        "patent_stage3a_recovery_provider_result.json",
        "patent_stage3a_reconciliation_report.json",
        "patent_stage3a_artifact_manifest.json",
    )
    before = {
        "ledger": sha256_file(paths["ledger"]),
        "routing_log": sha256_file(paths["routing"]),
        **{name: sha256_file(active / name) for name in protected_names},
    }
    for name, metadata in (manifest.get("artifacts") or {}).items():
        path = active / name
        if not path.is_file() or sha256_file(path) != metadata.get("sha256"):
            raise PatentRecoveryExecutionError(f"resume manifest mismatch: {name}")
    validation = validate_stage3a_artifact_set(active)
    after = {
        "ledger": sha256_file(paths["ledger"]),
        "routing_log": sha256_file(paths["routing"]),
        **{name: sha256_file(active / name) for name in protected_names},
    }
    proof = {
        "version": "patent-stage3a-recovery-resume-proof-v1",
        "document_id": DOCUMENT_ID,
        "resumed": bool(validation.get("valid")),
        "new_provider_calls": 0,
        "ledger_sha_unchanged": before["ledger"] == after["ledger"],
        "routing_log_sha_unchanged": before["routing_log"]
        == after["routing_log"],
        "artifact_hashes_unchanged": before == after,
        "before": before,
        "after": after,
        "validation": validation,
    }
    if not all(
        (
            proof["resumed"],
            proof["ledger_sha_unchanged"],
            proof["routing_log_sha_unchanged"],
            proof["artifact_hashes_unchanged"],
        )
    ):
        raise PatentRecoveryExecutionError("Stage3A-only resume proof failed")
    _write_once(
        active / "patent_stage3a_resume_proof.json",
        _canonical_bytes(proof),
    )
    return proof


def execute(
    settings: Settings,
    *,
    allow_real_api: bool,
    preflight_only: bool = False,
) -> dict[str, Any]:
    preflight = _preflight(settings)
    if preflight_only:
        return {
            "status": "preflight_valid",
            "document_id": DOCUMENT_ID,
            "provider_calls": 0,
            "request_sha256": APPROVED_REQUEST_SHA256,
            "cache_key": APPROVED_CACHE_KEY,
            "stage2_validation": preflight["stage2_validation"],
        }
    if not allow_real_api:
        raise PatentRecoveryExecutionError("--allow-real-api is required")
    paths = preflight["paths"]
    _approval_artifact(paths)
    with RunLock(paths["stage3a"] / "run.lock", POLICY_VERSION):
        provider_result = _execute_provider(settings, preflight)
        reconciliation = _materialize_active_revision(
            settings, preflight, provider_result
        )
    resume = _resume_only(settings)
    global_rows = ArtifactManifestService(settings).validate()
    global_valid = all(bool(row.get("passed")) for row in global_rows)
    if not global_valid:
        raise PatentRecoveryExecutionError("global artifacts validation failed")
    report = {
        "version": POLICY_VERSION,
        "document_id": DOCUMENT_ID,
        "status": "stage3a_recovery_completed",
        "provider_result_sha256": sha256_file(
            paths["active"] / "patent_stage3a_recovery_provider_result.json"
        ),
        "raw_response_sha256": provider_result["raw_capture"][
            "raw_content_sha256"
        ],
        "provider_attempts": len(provider_result["attempts"]),
        "transport_retries": sum(
            bool(row.get("retry_scheduled")) for row in provider_result["attempts"]
        ),
        "usage_delta": provider_result["usage_delta"],
        "cumulative_usage": provider_result["cumulative_usage"],
        "reconciliation": reconciliation,
        "active_stage3a_validation": validate_stage3a_artifact_set(paths["active"]),
        "global_artifacts_validation": "valid",
        "global_validation_row_count": len(global_rows),
        "resume_proof": resume,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3b_started": False,
        "database_writes": 0,
        "review_workbook_generated": False,
        "release_attestation_generated": False,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _write_once(
        paths["active"] / "patent_stage3a_recovery_execution_report.json",
        _canonical_bytes(report),
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-only", "--resume", action="store_true")
    parser.add_argument("--allow-real-api", action="store_true")
    args = parser.parse_args()
    settings = Settings(project_root=args.project_root.resolve())
    try:
        if args.resume_only:
            result = _resume_only(settings)
        else:
            result = execute(
                settings,
                allow_real_api=args.allow_real_api,
                preflight_only=args.preflight_only,
            )
    except PatentRecoveryExecutionError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
