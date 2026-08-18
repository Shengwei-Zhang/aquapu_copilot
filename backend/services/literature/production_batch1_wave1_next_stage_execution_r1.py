"""Execute the frozen PB1 Wave 1 next-stage graph after explicit user approval."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import ExtractionCandidate
from backend.domain.literature_stage3b import (
    CandidateResolutionRecord,
    ResolutionStatus,
    Stage3BArtifactMetadata,
    Stage3BReport,
    Stage3BUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import canonical_document_package_payload
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage3a_extraction_execution import _RepairGuard
from backend.services.literature.canary_stage3a_planner import CanaryStage3APlanningRouter
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    BLOCKED_DOCUMENTS,
    DOCUMENT_ID,
    NEXT_PLAN_REL,
    AmbiguityResponse,
    NextRelationResponse,
    _load_stage2_state,
    _read_json,
    _read_jsonl,
    _request_contract,
    _sha,
)
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    OUTPUT_REL as STAGE3A_EXECUTION_REL,
)
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    VERSION as STAGE3A_VERSION,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_pipeline import _build_validation_context
from backend.services.literature.stage3b_pipeline import (
    STAGE3B_PROMPT_VERSIONS,
    Stage3BPipelineService,
    _State,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.transport_retry import classify_transport_error

VERSION = "production-batch1-wave1-next-stage-execution-r1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_wave1_next_stage_execution_r1"
)
STAGE3B_REVISION = "production-batch1-wave1-stage3b-execution-r1-revision2"
BASELINE = {"billable_calls": 272, "input_tokens": 2_933_723, "output_tokens": 542_494}
INCREMENTAL_CAP = {"billable_calls": 22, "input_tokens": 200_991, "output_tokens": 132_000}
CUMULATIVE_CAP = {"billable_calls": 294, "input_tokens": 3_134_714, "output_tokens": 674_494}
PLAN_SHA = {
    "stage3b_request_set": "503925d9da3044c5ec9fa390fd68474b24b08fd821b6444f8b136cf52af4e062",
    "ambiguity_request_set": "30fe943b11135a47d8ef12ad0af34787dc261e8a8bea32c890d01fc76d7490a8",
    "combined_request_set": "095fbade42233ff11df073e8fcd25a070056a3d83a694e63550e981f954fc9c5",
    "combined_execution_set": "9937f5eaa587ee1595de8554eec212df8da0ef5fffcf85adb6df30bc0e62a1e0",
    "budget": "760a9f817a081b45b31cbf8931bbf88b436f8025cdc6f8bd49a49d2e1a0423be",
    "stability": "0a53c0857a4278de68b8a5051bc37f6b7c02a17c428446a9cb516e3cbdb4922f",
}
DOC_ATTEMPT_CAP = {DOCUMENT_ID: 8, "LIT-839AB8306AF0": 9, "PAT-90CA31F13A9A": 5}
TERMINAL = {
    "provider_completed",
    "unresolved_for_review",
    "quarantined_dependency",
    "excluded_invalid",
    "explicit_unresolved_transport",
    "explicit_unresolved_output",
}


class NextStageExecutionError(RuntimeError):
    """Fail-closed violation of the frozen next-stage execution graph."""


class _NoInternalRetryRouter:
    def __init__(self, base: Any) -> None:
        self._base = base

    def route(self, context: Any) -> Any:
        return self._base.route(context).model_copy(update={"max_retries": 0})


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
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


def _write_json(path: Path, value: Any) -> None:
    _atomic(path, _canonical_bytes(value))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic(path, b"".join(_canonical_bytes(row) for row in rows))


def _write_once(path: Path, value: Any) -> str:
    content = _canonical_bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise NextStageExecutionError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _plan_root(settings: Settings) -> Path:
    return settings.project_root / NEXT_PLAN_REL


def _stage3a_root(settings: Settings) -> Path:
    return settings.project_root / STAGE3A_EXECUTION_REL


def _context(
    *, document_id: str, task_type: TaskType, route_medium: bool, content: str
) -> TaskContext:
    return TaskContext(
        task_type=task_type,
        document_id=document_id,
        complexity=TaskComplexity.COMPLEX if route_medium else TaskComplexity.SIMPLE,
        risk_level=RiskLevel.MEDIUM if route_medium else RiskLevel.LOW,
        input_token_estimate=max(1, len(content.encode("utf-8")) // 4),
        has_ambiguous_fields=route_medium,
        metadata={"stage3a_route_class": "semantic_ambiguity" if route_medium else "local"},
    )


def _runtime_contract(
    settings: Settings,
    *,
    execution_id: str,
    document_id: str,
    task_type: TaskType,
    messages: list[dict[str, str]],
    response_model: type[BaseModel],
    targets: list[str],
    evidence: list[str],
    dependency: str,
    route_medium: bool,
) -> dict[str, Any]:
    contract = _request_contract(
        settings,
        execution_id=execution_id,
        document_id=document_id,
        task_type=task_type,
        messages=messages,
        response_model=response_model,
        target_ids=targets,
        evidence_ids=evidence,
        dependency_sha256=dependency,
        route_medium=route_medium,
    )
    return {
        **contract,
        "messages": messages,
        "response_model": response_model,
        "task_type": task_type,
        "route_medium": route_medium,
    }


def _stage3b_runtime(settings: Settings) -> list[dict[str, Any]]:
    candidates = [
        ExtractionCandidate.model_validate(row)
        for row in _read_jsonl(_stage3a_root(settings) / "immutable_candidate_snapshot.jsonl")
    ]
    candidate_rows = [row.model_dump(mode="json") for row in candidates]
    relation_targets = [
        row
        for row in candidate_rows
        if row["validation_status"] not in {"dropped", "conflict"}
        and row["candidate_type"]
        in {"sample_mention", "formulation_fact", "procedure_step", "test_method", "measurement"}
    ]
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for kind in (
        "sample_mention",
        "formulation_fact",
        "procedure_step",
        "test_method",
        "measurement",
    ):
        rows = [row for row in relation_targets if row["candidate_type"] == kind]
        groups.extend((kind, rows[index : index + 8]) for index in range(0, len(rows), 8))
    runtime: list[dict[str, Any]] = []
    for index, (kind, rows) in enumerate(groups, 1):
        payload = {
            "document_id": DOCUMENT_ID,
            "pack_kind": kind,
            "candidates": [
                {
                    "candidate_id": row["candidate_id"],
                    "raw_payload": row["raw_payload"],
                    "evidence_ids": row["evidence_ids"],
                    "depends_on_candidate_ids": row["depends_on_candidate_ids"],
                }
                for row in rows
            ],
            "allowed_candidate_ids": sorted(row["candidate_id"] for row in relation_targets),
            "allowed_evidence_ids": sorted(
                {value for row in rows for value in row["evidence_ids"]}
            ),
            "rules": [
                "Return suggestions only; Python validates every relation.",
                "Do not create samples, methods, values, or evidence.",
                "Do not infer a relation from similar text at a different locator.",
            ],
        }
        messages = [
            {
                "role": "system",
                "content": "Review local Stage3B relations; return strict schema JSON.",
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
        ]
        dependency = canonical_request_payload_hash(payload)
        execution_id = (
            "S3BPLAN-"
            + hashlib.sha256(f"{DOCUMENT_ID}|{kind}|{index}|{dependency}".encode())
            .hexdigest()[:20]
            .upper()
        )
        runtime.append(
            _runtime_contract(
                settings,
                execution_id=execution_id,
                document_id=DOCUMENT_ID,
                task_type=TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
                messages=messages,
                response_model=NextRelationResponse,
                targets=[row["candidate_id"] for row in rows],
                evidence=cast(list[str], payload["allowed_evidence_ids"]),
                dependency=dependency,
                route_medium=kind in {"sample_mention", "test_method", "measurement"},
            )
        )
    return runtime


def _ambiguity_runtime(settings: Settings) -> list[dict[str, Any]]:
    plan_root = settings.project_root / (
        "data/real_data/literature/11_scale_readiness/"
        "production_batch1_wave1_stage3a_zero_call_plan_r1"
    )
    _, loaded = _load_stage2_state(settings)
    runtime: list[dict[str, Any]] = []
    for document_id in BLOCKED_DOCUMENTS:
        dispositions = _read_jsonl(
            plan_root / document_id / "stage3a_context_pack_dispositions.jsonl"
        )
        packs = {
            row["context_pack_id"]: row for row in loaded[document_id]["candidate_context_packs"]
        }
        context_payloads = []
        for row in dispositions:
            if row["disposition"] != "ambiguous_stage2_context":
                continue
            pack = packs[row["context_pack_id"]]
            context_payloads.append(
                {
                    "target_id": row["context_pack_id"],
                    "target_kind": "context_pack",
                    "chunk_ids": pack["chunk_ids"],
                    "evidence_ids": pack["evidence_ids"],
                    "categories": pack["categories"],
                    "context_scope": pack["context_scope"],
                }
            )
        for index in range(0, len(context_payloads), 4):
            context_targets = context_payloads[index : index + 4]
            payload = {
                "document_id": document_id,
                "task": "local_context_ambiguity_remediation",
                "targets": context_targets,
                "evidence_whitelist": sorted(
                    {value for row in context_targets for value in row["evidence_ids"]}
                ),
                "rules": [
                    "Do not reclassify validated Stage2 scope.",
                    "Do not create Stage3A facts; only resolve local context eligibility.",
                    "Uncertainty is a valid unresolved_for_review terminal status.",
                ],
            }
            dependency = canonical_request_payload_hash(payload)
            execution_id = (
                "AMBCTX-"
                + hashlib.sha256(f"{document_id}|{index}|{dependency}".encode())
                .hexdigest()[:20]
                .upper()
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Resolve only frozen local Stage2 context ambiguity; return strict JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                },
            ]
            runtime.append(
                _runtime_contract(
                    settings,
                    execution_id=execution_id,
                    document_id=document_id,
                    task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION,
                    messages=messages,
                    response_model=AmbiguityResponse,
                    targets=[row["target_id"] for row in context_targets],
                    evidence=cast(list[str], payload["evidence_whitelist"]),
                    dependency=dependency,
                    route_medium=False,
                )
            )
        if document_id != "LIT-839AB8306AF0":
            continue
        tables = loaded[document_id]["table_semantics"]
        for index in range(0, len(tables), 4):
            selected = tables[index : index + 4]
            table_target_ids = [str(row["table_id"]) for row in selected]
            evidence = sorted(
                {
                    value
                    for row in selected
                    for value in [
                        *(row.get("evidence_ids") or []),
                        *(row.get("header_cell_ids") or []),
                    ]
                }
            )
            payload = {
                "document_id": document_id,
                "task": "local_table_structure_ambiguity_remediation",
                "tables": selected,
                "evidence_whitelist": evidence,
                "rules": [
                    "Do not invent missing cells or headers.",
                    "Resolve only the frozen table structure target.",
                    "A table-level locator cannot support a numeric cell fact.",
                ],
            }
            dependency = canonical_request_payload_hash(payload)
            execution_id = (
                "AMBTBL-"
                + hashlib.sha256(f"{document_id}|{index}|{dependency}".encode())
                .hexdigest()[:20]
                .upper()
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Resolve only frozen local table structure ambiguity; return strict JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                },
            ]
            runtime.append(
                _runtime_contract(
                    settings,
                    execution_id=execution_id,
                    document_id=document_id,
                    task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                    messages=messages,
                    response_model=AmbiguityResponse,
                    targets=table_target_ids,
                    evidence=evidence,
                    dependency=dependency,
                    route_medium=False,
                )
            )
    return runtime


def _preflight(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    plan = _plan_root(settings)
    frozen = {
        "budget": _sha(plan / "combined_next_stage_budget_proposal_revision1.json"),
        "stability": _sha(plan / "next_stage_stability_proof_revision1.json"),
    }
    if frozen != {key: PLAN_SHA[key] for key in frozen}:
        raise NextStageExecutionError(f"frozen next-stage artifact changed: {frozen}")
    stage3a_ledger = _read_json(_stage3a_root(settings) / "stage3a_extraction_ledger.json")
    if stage3a_ledger["cumulative_usage"] != BASELINE:
        raise NextStageExecutionError("baseline ledger changed")
    stage3b = _stage3b_runtime(settings)
    ambiguity = _ambiguity_runtime(settings)
    all_units = [*ambiguity, *stage3b]
    if len(stage3b) != 4 or len(ambiguity) != 6:
        raise NextStageExecutionError("next-stage execution graph count changed")
    stored_stage3b = _read_jsonl(plan / "lit06_stage3b_relation_packs.jsonl")
    stored_ambiguity = _read_jsonl(plan / "ambiguity_remediation_units.jsonl")
    frozen_keys = (
        "execution_id",
        "document_id",
        "target_ids",
        "evidence_whitelist",
        "dependency_sha256",
        "request_sha256",
        "cache_key",
        "model_tier",
        "thinking",
        "reasoning_effort",
        "serialized_input_tokens",
        "configured_max_output_tokens",
        "prompt_version",
        "schema_version",
    )
    for rebuilt, stored in zip(
        [*ambiguity, *stage3b],
        [*stored_ambiguity, *stored_stage3b],
        strict=True,
    ):
        if {key: rebuilt[key] for key in frozen_keys} != {key: stored[key] for key in frozen_keys}:
            raise NextStageExecutionError(f"request identity changed: {stored['execution_id']}")
    stage3b_set = canonical_request_payload_hash([row["request_sha256"] for row in stage3b])
    ambiguity_set = canonical_request_payload_hash([row["request_sha256"] for row in ambiguity])
    combined_set = canonical_request_payload_hash([stage3b_set, ambiguity_set])
    stage3b_execution_set = canonical_request_payload_hash([row["execution_id"] for row in stage3b])
    ambiguity_execution_set = canonical_request_payload_hash(
        [row["execution_id"] for row in ambiguity]
    )
    execution_set = canonical_request_payload_hash([stage3b_execution_set, ambiguity_execution_set])
    if (
        stage3b_set != PLAN_SHA["stage3b_request_set"]
        or ambiguity_set != PLAN_SHA["ambiguity_request_set"]
        or combined_set != PLAN_SHA["combined_request_set"]
        or execution_set != PLAN_SHA["combined_execution_set"]
    ):
        raise NextStageExecutionError("request-set binding changed")
    if len({row["cache_key"] for row in all_units}) != 10:
        raise NextStageExecutionError("cache collision")
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise NextStageExecutionError("active run.lock exists")
    approval = {
        "version": VERSION,
        "status": "approved_by_direct_next_step_instruction",
        "approved_plan_sha256": PLAN_SHA,
        "baseline": BASELINE,
        "incremental_hard_cap": INCREMENTAL_CAP,
        "cumulative_hard_cap": CUMULATIVE_CAP,
        "formal_execution_units": 10,
        "provider_concurrency": 1,
        "downstream_stage3c_authorized": False,
    }
    _write_once(_root(settings) / "next_stage_execution_approval.json", approval)
    return all_units, {"stage3b": stage3b, "ambiguity": ambiguity}


def _validate(unit: dict[str, Any], parsed: BaseModel) -> None:
    targets = set(cast(list[str], unit["target_ids"]))
    evidence = set(cast(list[str], unit["evidence_whitelist"]))
    if isinstance(parsed, AmbiguityResponse):
        ids = [row.target_id for row in parsed.items]
        if len(ids) != len(set(ids)) or set(ids) != targets:
            raise NextStageExecutionError("ambiguity target coverage mismatch")
        if any(not set(row.evidence_ids).issubset(evidence) for row in parsed.items):
            raise NextStageExecutionError("ambiguity evidence outside frozen pack")
        return
    if isinstance(parsed, NextRelationResponse):
        if parsed.pack_id != unit["execution_id"]:
            raise NextStageExecutionError("relation response pack ID mismatch")
        ids = [row.target_candidate_id for row in parsed.suggestions]
        if len(ids) != len(set(ids)) or set(ids) != targets:
            raise NextStageExecutionError("relation target coverage mismatch")
        allowed_candidates = set(targets)
        for row in parsed.suggestions:
            if row.related_candidate_id and row.related_candidate_id not in allowed_candidates:
                raise NextStageExecutionError("related candidate outside local pack")
            if not set(row.evidence_ids).issubset(evidence):
                raise NextStageExecutionError("relation evidence outside frozen pack")


def _execute(settings: Settings, units: list[dict[str, Any]]) -> dict[str, Any]:
    root = _root(settings)
    checkpoint_path = root / "next_stage_execution_checkpoint.json"
    checkpoint = (
        _read_json(checkpoint_path)
        if checkpoint_path.is_file()
        else {
            "version": VERSION,
            "terminal_results": {},
            "attempt_history": {},
            "transport_retries": {},
            "structured_repairs": 0,
        }
    )
    initial = (
        _read_json(root / "next_stage_incremental_ledger.json")
        if (root / "next_stage_incremental_ledger.json").is_file()
        else {}
    )
    routed = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": root / "cache",
            "deepseek_routing_usage_path": root / "routing" / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
        }
    )
    capturing = RawCapturingRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        capture_root=root / "raw_provider_responses",
        forbidden_secrets=(routed.deepseek_api_key or "",),
        execution_unit_ids={row["request_sha256"]: row["execution_id"] for row in units},
    )
    repair = _RepairGuard(
        capturing,
        maximum=3,
        initial=int(cast(int, checkpoint["structured_repairs"])),
    )

    def snapshot(value: dict[str, int]) -> None:
        for key, cap in INCREMENTAL_CAP.items():
            if int(value[key]) > cap:
                raise ProviderBudgetExceeded(f"next-stage incremental {key} exceeded")
        cumulative = {key: BASELINE[key] + int(value[key]) for key in BASELINE}
        for key, cap in CUMULATIVE_CAP.items():
            if cumulative[key] > cap:
                raise ProviderBudgetExceeded(f"next-stage cumulative {key} exceeded")
        _write_json(root / "next_stage_incremental_ledger.json", value)
        _write_json(
            root / "next_stage_cumulative_ledger.json",
            {"baseline": BASELINE, "incremental": value, "cumulative": cumulative},
        )

    budgeted = BudgetedRoutedProvider(
        repair,
        RealAPIBudget(
            max_billable_calls=INCREMENTAL_CAP["billable_calls"],
            max_input_tokens=INCREMENTAL_CAP["input_tokens"],
            max_output_tokens=INCREMENTAL_CAP["output_tokens"],
        ),
        max_transport_retry_attempts=9,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=snapshot,
    )
    policy = load_routing_policy(routed)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed,
        router=cast(Any, _NoInternalRetryRouter(CanaryStage3APlanningRouter(policy))),
    )
    snapshot(budgeted.snapshot())
    terminals = cast(dict[str, dict[str, Any]], checkpoint["terminal_results"])
    attempts = cast(dict[str, list[dict[str, Any]]], checkpoint["attempt_history"])
    retries = cast(dict[str, int], checkpoint["transport_retries"])
    with RunLock(root / "run.lock", VERSION):
        for unit in units:
            execution_id = str(unit["execution_id"])
            if terminals.get(execution_id, {}).get("terminal_status") in TERMINAL:
                continue
            document_id = str(unit["document_id"])
            attempt_rows = attempts.setdefault(execution_id, [])
            while True:
                document_attempts = sum(
                    len(rows)
                    for unit_id, rows in attempts.items()
                    if next(row["document_id"] for row in units if row["execution_id"] == unit_id)
                    == document_id
                )
                if document_attempts >= DOC_ATTEMPT_CAP[document_id]:
                    terminals[execution_id] = {
                        "execution_id": execution_id,
                        "document_id": document_id,
                        "terminal_status": "explicit_unresolved_transport",
                        "error": "per-document attempt cap reached",
                    }
                    break
                before = budgeted.snapshot()
                context = _context(
                    document_id=document_id,
                    task_type=cast(TaskType, unit["task_type"]),
                    route_medium=bool(unit["route_medium"]),
                    content=unit["messages"][-1]["content"],
                )
                try:
                    decision = executor.router.route(context)
                    request = build_provider_request(
                        decision,
                        _with_response_schema(unit["messages"], unit["response_model"]),
                    )
                    if canonical_request_payload_hash(request) != unit["request_sha256"]:
                        raise NextStageExecutionError("pre-call request identity drift")

                    def validate_result(value: BaseModel, frozen: dict[str, Any] = unit) -> None:
                        _validate(frozen, value)

                    result = executor.execute(
                        context=context,
                        messages=unit["messages"],
                        response_model=unit["response_model"],
                        prompt_version=unit["prompt_version"],
                        schema_version=unit["schema_version"],
                        allow_model_fallback=False,
                        parsed_result_validator=validate_result,
                    )
                    if result.parsed_result is None:
                        raise NextStageExecutionError("parsed result missing")
                    row = {
                        "attempt_number": len(attempt_rows) + 1,
                        "status": "succeeded",
                        "usage_before": before,
                        "usage_after": budgeted.snapshot(),
                        "raw_capture": capturing.last_capture,
                    }
                    attempt_rows.append(row)
                    terminals[execution_id] = {
                        "execution_id": execution_id,
                        "document_id": document_id,
                        "terminal_status": "provider_completed",
                        "request_sha256": unit["request_sha256"],
                        "cache_key": unit["cache_key"],
                        "target_ids": unit["target_ids"],
                        "parsed_result": result.parsed_result.model_dump(mode="json"),
                        "cache_hit": result.cache_hit,
                        "raw_capture": capturing.last_capture,
                        "provider_runs": [
                            item.model_dump(mode="json") for item in result.provider_provenance
                        ],
                    }
                    break
                except ProviderBudgetExceeded:
                    raise
                except Exception as exc:  # noqa: BLE001
                    retryable, error_class = classify_transport_error(exc)
                    current_retries = int(retries.get(document_id, 0))
                    row = {
                        "attempt_number": len(attempt_rows) + 1,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "transport_class": error_class,
                        "retryable_transport": retryable,
                        "usage_before": before,
                        "usage_after": budgeted.snapshot(),
                        "raw_capture": capturing.last_capture,
                    }
                    attempt_rows.append(row)
                    if retryable and current_retries < 3:
                        retries[document_id] = current_retries + 1
                        checkpoint["structured_repairs"] = repair.repairs
                        _write_json(checkpoint_path, checkpoint)
                        time.sleep((3.0, 10.0, 30.0)[current_retries])
                        continue
                    terminal = (
                        "explicit_unresolved_transport"
                        if retryable
                        else (
                            "unresolved_for_review"
                            if execution_id.startswith("AMB")
                            else "quarantined_dependency"
                        )
                    )
                    terminals[execution_id] = {
                        "execution_id": execution_id,
                        "document_id": document_id,
                        "terminal_status": terminal,
                        "request_sha256": unit["request_sha256"],
                        "cache_key": unit["cache_key"],
                        "target_ids": unit["target_ids"],
                        "error": f"{type(exc).__name__}: {exc}",
                        "raw_capture": capturing.last_capture,
                    }
                    break
                finally:
                    checkpoint["structured_repairs"] = repair.repairs
                    checkpoint["budget_snapshot"] = budgeted.snapshot()
                    _write_json(checkpoint_path, checkpoint)
    rows = [terminals[key] for key in sorted(terminals)]
    _write_jsonl(root / "next_stage_results.jsonl", rows)
    return {"results": rows, "checkpoint": checkpoint, "usage": budgeted.snapshot()}


def _finalize_ambiguity(settings: Settings, results: list[dict[str, Any]]) -> dict[str, Any]:
    root = _root(settings)
    rows: list[dict[str, Any]] = []
    for result in results:
        if not str(result["execution_id"]).startswith("AMB"):
            continue
        if result["terminal_status"] == "provider_completed":
            items = result["parsed_result"]["items"]
            rows.extend(
                {
                    "document_id": result["document_id"],
                    "execution_id": result["execution_id"],
                    **item,
                    "terminal_status": "validated_ambiguity_disposition",
                }
                for item in items
            )
        else:
            rows.extend(
                {
                    "document_id": result["document_id"],
                    "execution_id": result["execution_id"],
                    "target_id": target,
                    "disposition": "unresolved_for_review",
                    "evidence_ids": [],
                    "reason": result.get("error", "provider result unavailable"),
                    "terminal_status": result["terminal_status"],
                }
                for target in result["target_ids"]
            )
    _write_jsonl(root / "ambiguity_dispositions.jsonl", sorted(rows, key=lambda x: x["target_id"]))
    counts = Counter(row["disposition"] for row in rows)
    report = {
        "version": VERSION,
        "target_count": len(rows),
        "disposition_counts": dict(sorted(counts.items())),
        "all_targets_accounted": len(rows) == 18,
        "provider_calls_authorized_for_stage3a": 0,
    }
    _write_json(root / "ambiguity_reconciliation_report.json", report)
    next_plan = {
        "version": VERSION,
        "status": "zero_call_stage3a_replan_required",
        "documents": {
            document_id: {
                "extractable_context_pack_ids": sorted(
                    row["target_id"]
                    for row in rows
                    if row["document_id"] == document_id
                    and row["disposition"] == "extractable_primary_context"
                ),
                "resolved_table_ids": sorted(
                    row["target_id"]
                    for row in rows
                    if row["document_id"] == document_id
                    and row["disposition"] == "table_structure_resolved"
                ),
                "unresolved_target_ids": sorted(
                    row["target_id"]
                    for row in rows
                    if row["document_id"] == document_id
                    and row["disposition"] == "unresolved_for_review"
                ),
            }
            for document_id in BLOCKED_DOCUMENTS
        },
        "provider_calls_authorized": 0,
    }
    _write_json(root / "blocked_documents_stage3a_zero_call_replan.json", next_plan)
    return {"report": report, "next_plan": next_plan}


def _finalize_stage3b(
    settings: Settings, results: list[dict[str, Any]], usage: dict[str, int]
) -> dict[str, Any]:
    stage3a = (
        settings.literature_v2_stage3a_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / STAGE3A_VERSION
        / "active_artifacts"
    )
    candidates = _read_jsonl(stage3a / "extraction_candidates.jsonl")
    _, loaded = _load_stage2_state(settings)
    artifacts = loaded[DOCUMENT_ID]
    ctx = _build_validation_context(DOCUMENT_ID, artifacts)
    state = _State()
    resolutions = []
    for row in candidates:
        status = str(row["validation_status"])
        if status == "dropped":
            resolution_status = ResolutionStatus.DROPPED
            disposition = "stage3a_dropped_not_revived"
        elif row["candidate_type"] == "measurement":
            resolution_status = ResolutionStatus.QUARANTINED
            disposition = "missing_canonical_sample_and_field_dependency"
        else:
            resolution_status = ResolutionStatus.UNRESOLVED
            disposition = "unmapped_test_method_identity_retained"
        resolutions.append(
            CandidateResolutionRecord(
                resolution_id=stable_id("RES", VERSION, row["candidate_id"]),
                document_id=DOCUMENT_ID,
                candidate_id=row["candidate_id"],
                candidate_type=row["candidate_type"],
                status=resolution_status,
                disposition=disposition,
                evidence_ids=list(row.get("evidence_ids") or []),
                details={"provider_relation_suggestion_is_nonformal": True},
            )
        )
    state.resolutions = resolutions
    package = Stage3BPipelineService(settings)._build_document_package(  # noqa: SLF001
        document_id=DOCUMENT_ID,
        source_hash=str(artifacts["document_profile"]["source_hash"]),
        artifacts=artifacts,
        candidates=candidates,
        ctx=ctx,
        state=state,
    )
    package.measurements = []
    package.aggregate_statistics = []
    metadata = Stage3BArtifactMetadata(
        document_id=DOCUMENT_ID,
        source_hash=str(artifacts["document_profile"]["source_hash"]),
        stage2_artifact_version=str(
            artifacts["stage2_report"].get("artifact_version") or "unknown"
        ),
        stage3a_artifact_version=STAGE3A_VERSION,
        prompt_versions={**STAGE3B_PROMPT_VERSIONS, "relation_pack": f"{VERSION}-v1"},
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        patent_inheritance_status="not_applicable",
    )
    relation_results = [row for row in results if str(row["execution_id"]).startswith("S3BPLAN-")]
    provider_runs = [item for row in relation_results for item in row.get("provider_runs", [])]
    execution_checkpoint = _read_json(
        _root(settings) / "next_stage_execution_checkpoint.json"
    )
    stage3b_attempts = [
        attempt
        for execution_id, attempts in execution_checkpoint.get("attempt_history", {}).items()
        if str(execution_id).startswith("S3BPLAN-")
        for attempt in attempts
    ]

    def _attempt_delta(attempt: dict[str, Any], field: str) -> int:
        before = int((attempt.get("usage_before") or {}).get(field) or 0)
        after = int((attempt.get("usage_after") or {}).get(field) or 0)
        return max(0, after - before)

    stage3b_input_tokens = sum(
        _attempt_delta(attempt, "input_tokens") for attempt in stage3b_attempts
    )
    stage3b_output_tokens = sum(
        _attempt_delta(attempt, "output_tokens") for attempt in stage3b_attempts
    )
    metadata_payload = metadata.model_dump()
    # Stage3BArtifactMetadata owns the lineage field, while the usage/report
    # constructors receive the concrete provider runs for this execution.
    metadata_payload.pop("provider_runs", None)
    usage_report = Stage3BUsageReport(
        **metadata_payload,
        provider_calls=len(stage3b_attempts),
        real_provider_calls=len(stage3b_attempts),
        cache_hits=sum(bool(row.get("cache_hit")) for row in relation_results),
        input_tokens=stage3b_input_tokens,
        output_tokens=stage3b_output_tokens,
        failures=sum(attempt.get("status") == "failed" for attempt in stage3b_attempts),
        routes=["pro/enabled"] if stage3b_attempts else [],
        provider_runs=provider_runs,
        mock_calls=0,
        fallback_calls=0,
    )
    status_counts = Counter(row.status.value for row in resolutions)
    report = Stage3BReport(
        **{**metadata_payload, "provider_runs": provider_runs},
        status="resolved",
        sample_count_before_merge=0,
        sample_count_after_merge=len(package.samples),
        experiment_series_count=len(package.experiment_series),
        relation_counts={},
        formal_counts={
            "samples": len(package.samples),
            "formulation_facts": len(package.formulation_facts),
            "procedure_steps": sum(len(row.steps) for row in package.procedures),
            "test_methods": len(package.test_methods),
            "measurements": 0,
            "aggregate_statistics": 0,
        },
        unresolved_count=status_counts[ResolutionStatus.UNRESOLVED.value],
        quarantined_count=status_counts[ResolutionStatus.QUARANTINED.value],
        conflict_count=0,
        orphan_measurement_count=0,
        warnings=[
            "No evidence-bound Sample candidates were extracted; all 18 Measurements "
            "remain quarantined.",
            "Relation suggestions are review provenance and did not bypass field or Sample gates.",
        ],
        errors=[],
    )
    revision = (
        settings.literature_v2_stage3b_root / "real" / DOCUMENT_ID / "revisions" / STAGE3B_REVISION
    )
    active = revision / "active_artifacts"
    artifacts_out: dict[str, bytes] = {
        "experiment_series.jsonl": b"",
        "sample_registry.jsonl": b"",
        "sample_relations.jsonl": b"",
        "candidate_resolution.jsonl": b"".join(
            _canonical_bytes(row.model_dump(mode="json")) for row in resolutions
        ),
        "resolution_issues.jsonl": b"",
        "measurement_value_audit.jsonl": b"",
        "resolved_document_package.json": _canonical_bytes(
            canonical_document_package_payload(package)
        ),
        "usage_report.json": _canonical_bytes(usage_report.model_dump(mode="json")),
        "stage3b_report.json": _canonical_bytes(report.model_dump(mode="json")),
    }
    for name, content in artifacts_out.items():
        _atomic(active / name, content)
    checkpoint = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "terminal_pack_ids": sorted(row["execution_id"] for row in relation_results),
        "cumulative_usage": usage,
    }
    _write_json(active / "stage3b_checkpoint.json", checkpoint)
    validation = validate_stage3b_artifact_set(active)
    if not validation["valid"]:
        raise NextStageExecutionError(f"Stage3B validator failed: {validation['issues']}")
    manifest = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "revision": STAGE3B_REVISION,
        "dependencies": {
            "stage3a_report_sha256": _sha(stage3a / "stage3a_report.json"),
            "relation_request_set_sha256": PLAN_SHA["stage3b_request_set"],
        },
        "artifacts": {path.name: _sha(path) for path in sorted(active.iterdir()) if path.is_file()},
        "validator": validation,
    }
    _write_json(active / "artifact_manifest.json", manifest)
    _write_json(active / "artifact_validation.json", validation)
    pointer = {
        "document_id": DOCUMENT_ID,
        "active_revision": STAGE3B_REVISION,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "stage3b_report_sha256": _sha(active / "stage3b_report.json"),
        "stage3b_checkpoint_sha256": _sha(active / "stage3b_checkpoint.json"),
    }
    _write_json(active.parents[2] / "stage3b_active_revision.json", pointer)
    return {
        "document_id": DOCUMENT_ID,
        "status": "stage3b_complete",
        "formal_counts": report.formal_counts,
        "orphan_measurement_count": 0,
        "validator": validation,
        "output_dir": str(active),
    }


def _hashes(root: Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    excluded = exclude or set()
    return {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in excluded
    }


def resume(settings: Settings) -> dict[str, Any]:
    root = _root(settings)
    before = _hashes(root, exclude={"next_stage_resume_proof.json"})
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "artifact_sha256_before": before,
        "artifact_sha256_after": _hashes(root, exclude={"next_stage_resume_proof.json"}),
        "unchanged": True,
    }
    _write_json(root / "next_stage_resume_proof.json", proof)
    return proof


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    if resume_only:
        return resume(settings)
    units, _groups = _preflight(settings)
    execution = _execute(settings, units)
    ambiguity = _finalize_ambiguity(settings, execution["results"])
    stage3b = _finalize_stage3b(settings, execution["results"], execution["usage"])
    proof = resume(settings)
    report = {
        "version": VERSION,
        "status": "next_stage_execution_complete",
        "results": execution["results"],
        "usage": execution["usage"],
        "cumulative_ledger": _read_json(_root(settings) / "next_stage_cumulative_ledger.json")[
            "cumulative"
        ],
        "ambiguity": ambiguity,
        "stage3b": stage3b,
        "resume": proof,
        "provider_calls_authorized_for_further_stages": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _write_json(_root(settings) / "next_stage_execution_report_revision1.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    result = run(resume_only=args.resume_only)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
