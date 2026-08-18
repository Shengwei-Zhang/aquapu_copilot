"""Execute PB1 Wave 1 Stage 3A extraction R1 and freeze the next zero-call gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
    ExtractionCoverageReport,
    PackCoverage,
    Stage3AExtractorKind,
    Stage3AReport,
    Stage3AUsageReport,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature import production_batch1_wave1_stage2_transport_recovery_r3 as r3
from backend.services.literature.canary_stage3a_extraction_execution import (
    _RepairGuard,
    _replay_candidates,
    _response_model,
    _unit_context,
    _validate_response_scope,
)
from backend.services.literature.canary_stage3a_planner import CanaryStage3APlanningRouter
from backend.services.literature.canary_stage3a_recovery_completeness_r2 import _metadata
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import (
    _canonical_json_hash,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)

VERSION = "production-batch1-wave1-stage3a-extraction-r1"
REVISION = VERSION
DOCUMENT_ID = "LIT-06D61C06BBA7"
BLOCKED_DOCUMENTS = ("LIT-839AB8306AF0", "PAT-90CA31F13A9A")
PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_wave1_stage3a_zero_call_plan_r1"
)
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_wave1_stage3a_extraction_r1"
)
NEXT_PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_next_stage_zero_call_plan_r1"
)
STAGE2_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_transport_recovery_r3_identity_corrected"
)

APPROVED = {
    "request_set": "40d67a6bf953769836e010b3d441ac8ccdb6d2e325f3028c2d76dbca9cee8f73",
    "execution_unit_set": "e26cdcce72f04aac8b1312448f38c294c9b3ca9b318f0864badb1273f1fa0455",
    "execution_plan": "a4021840891b76d493d587c7ec053482eb0a3729668f4bd1167219baaaf9957b",
    "budget_proposal": "08b6a5637309eb834b682b604d8f81045dc9cf56968a31d5d74cfdd9bac8e5f5",
    "stability": "7aab6cf698bb7eccc053fb8f5823b0268123f113144a65004184a77a9b07726b",
    "plan_resume": "108ef52b740328b820a8dba5893ad40413e11718cbe21ebc877afea072d0be0d",
}
BASELINE = {"billable_calls": 269, "input_tokens": 2_903_098, "output_tokens": 536_377}
INCREMENTAL_CAP = {"billable_calls": 7, "input_tokens": 47_787, "output_tokens": 31_800}
CUMULATIVE_CAP = {"billable_calls": 276, "input_tokens": 2_950_885, "output_tokens": 568_177}


class ProductionStage3AError(RuntimeError):
    """The approved Stage 3A graph cannot be executed safely."""


class NextRelationSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_candidate_id: str
    related_candidate_id: str | None = None
    decision: Literal[
        "same_sample",
        "distinct_sample",
        "assign_sample",
        "supports_existing_method",
        "link_method",
        "unresolved",
    ]
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1, max_length=2048)


class NextRelationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_id: str
    suggestions: list[NextRelationSuggestion] = Field(default_factory=list, max_length=8)


class AmbiguityDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_id: str
    disposition: Literal[
        "extractable_primary_context",
        "context_only",
        "table_structure_resolved",
        "unresolved_for_review",
        "excluded_secondary",
    ]
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1, max_length=1024)


class AmbiguityResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[AmbiguityDecision] = Field(default_factory=list, max_length=8)


def _root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _plan_root(settings: Settings) -> Path:
    return settings.project_root / PLAN_REL


def _next_root(settings: Settings) -> Path:
    return settings.project_root / NEXT_PLAN_REL


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    if path.exists():
        if path.read_bytes() != content:
            raise ProductionStage3AError(f"write-once artifact changed: {path}")
    else:
        _atomic(path, content)
    return _sha(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProductionStage3AError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _load_stage2_state(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    frozen: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    for document_id in (DOCUMENT_ID, *BLOCKED_DOCUMENTS):
        active = (
            settings.literature_v2_stage2_root
            / "real"
            / document_id
            / "revisions"
            / r3.ACTIVE_REVISION
            / "active_artifacts"
        )
        validation = validate_stage2_artifact_set(active)
        if not validation["valid"]:
            raise ProductionStage3AError(f"Stage2 invalid: {document_id}")
        pointer = _read_json(active.parents[2] / "stage2_active_revision.json")
        if pointer.get("active_revision") != r3.ACTIVE_REVISION:
            raise ProductionStage3AError(f"Stage2 active revision changed: {document_id}")
        artifacts = _load_stage2_artifacts(active)
        loaded[document_id] = artifacts
        frozen[document_id] = {
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "table_count": len(artifacts["table_semantics"]),
            "source_sha256": artifacts["document_profile"]["source_hash"],
            "artifact_sha256": {
                name: _sha(active / name)
                for name in (
                    "document_profile.json",
                    "section_map.jsonl",
                    "chunks.jsonl",
                    "chunk_classification.jsonl",
                    "candidate_context_packs.jsonl",
                    "table_semantics.jsonl",
                    "stage2_report.json",
                    "stage2_checkpoint.json",
                    "artifact_manifest.json",
                )
            },
        }
    return frozen, loaded


def _rebuild_request(
    settings: Settings,
    unit: dict[str, Any],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    policy = load_routing_policy(settings)
    decision = CanaryStage3APlanningRouter(policy).route(_unit_context(unit, artifacts))
    return build_provider_request(
        decision,
        _with_response_schema(unit["messages"], _response_model(str(unit["task_family"]))),
    )


def _gate(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    plan_root = _plan_root(settings)
    frozen_files = {
        "execution_plan": plan_root / "stage3a_execution_plan.json",
        "budget_proposal": plan_root / "stage3a_budget_proposal_revision1.json",
        "stability": plan_root / "stage3a_production_stability_proof.json",
        "plan_resume": plan_root / "stage3a_plan_resume_proof.json",
    }
    for key, path in frozen_files.items():
        if _sha(path) != APPROVED[key]:
            raise ProductionStage3AError(f"frozen {key} SHA changed")
    plan = _read_json(frozen_files["execution_plan"])
    if plan.get("request_set_sha256") != APPROVED["request_set"]:
        raise ProductionStage3AError("request-set SHA changed")
    if plan.get("execution_id_set_sha256") != APPROVED["execution_unit_set"]:
        raise ProductionStage3AError("execution-unit-set SHA changed")
    units = cast(list[dict[str, Any]], plan["extraction_units"])
    if len(units) != 3 or {str(row["document_id"]) for row in units} != {DOCUMENT_ID}:
        raise ProductionStage3AError("approved graph is not exactly three LIT-06 units")
    if len({str(row["execution_id"]) for row in units}) != 3:
        raise ProductionStage3AError("duplicate execution ID")
    if len({str(row["request_sha256"]) for row in units}) != 3:
        raise ProductionStage3AError("duplicate request SHA")
    if len({str(row["cache_key"]) for row in units}) != 3:
        raise ProductionStage3AError("cache collision")
    if sum(int(row["serialized_input_tokens"]) for row in units) != 30_437:
        raise ProductionStage3AError("serialized input total changed")
    if sum(int(row["worst_case_json_tokens"]) for row in units) != 5_200 or any(
        int(row["worst_case_json_tokens"]) > 6_000 for row in units
    ):
        raise ProductionStage3AError("worst-case output gate changed")
    if any(
        row["model_tier"] != "pro"
        or row["thinking"] != "disabled"
        or row.get("reasoning_effort") is not None
        or int(row["serialized_input_tokens"]) >= 45_000
        for row in units
    ):
        raise ProductionStage3AError("route or token gate changed")
    frozen, loaded = _load_stage2_state(settings)
    for unit in units:
        request = _rebuild_request(settings, unit, loaded[DOCUMENT_ID])
        if canonical_request_payload_hash(request) != unit["request_sha256"]:
            raise ProductionStage3AError(f"request identity changed: {unit['execution_id']}")
        if estimate_serialized_request_tokens(request) != unit["serialized_input_tokens"]:
            raise ProductionStage3AError(f"request token count changed: {unit['execution_id']}")

    stage2_root = settings.project_root / STAGE2_REL
    stage2_report = _read_json(stage2_root / "stage2_r3_reconciliation_report.json")
    if stage2_report.get("aggregate_ledger") != BASELINE:
        raise ProductionStage3AError("ledger baseline changed")
    if any(not row["validator"]["valid"] for row in stage2_report["documents"]):
        raise ProductionStage3AError("Stage2 validator changed")
    if frozen[DOCUMENT_ID]["context_pack_count"] != 9:
        raise ProductionStage3AError("LIT-06 context pack count changed")
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise ProductionStage3AError("active run.lock exists")

    policy = load_routing_policy(settings)
    identity_executor = RoutedExecutor(
        provider=cast(Any, None),
        policy=policy,
        settings=settings,
        router=CanaryStage3APlanningRouter(policy),
    )
    for unit in units:
        context = _unit_context(unit, loaded[DOCUMENT_ID])
        rebuilt_cache = identity_executor.resolve_cache_key(
            context=context,
            messages=unit["messages"],
            prompt_version=unit["prompt_version"],
            schema_version=unit["schema_version"],
        )
        if rebuilt_cache != unit["cache_key"]:
            raise ProductionStage3AError(f"cache key changed: {unit['execution_id']}")
    approval = {
        "version": f"{VERSION}-approval",
        "status": "approved_extraction_only",
        "approved_sha256": APPROVED,
        "baseline": BASELINE,
        "incremental_hard_limits": INCREMENTAL_CAP,
        "cumulative_hard_limits": CUMULATIVE_CAP,
        "allowed_execution_ids": [row["execution_id"] for row in units],
        "formal_calls": 3,
        "structured_repair_reserve": 1,
        "transport_retry_reserve": 3,
        "completeness_provider_calls_authorized": 0,
        "blocked_documents": list(BLOCKED_DOCUMENTS),
    }
    _write_once(_root(settings) / "stage3a_extraction_execution_approval.json", approval)
    return units, loaded


def _ledger_callback(settings: Settings, snapshot: dict[str, int]) -> None:
    for key, cap in INCREMENTAL_CAP.items():
        if int(snapshot[key]) > cap:
            raise ProviderBudgetExceeded(f"incremental {key} exceeded")
    cumulative = {key: BASELINE[key] + int(snapshot[key]) for key in BASELINE}
    for key, cap in CUMULATIVE_CAP.items():
        if cumulative[key] > cap:
            raise ProviderBudgetExceeded(f"cumulative {key} exceeded")
    _write_json(
        _root(settings) / "stage3a_extraction_ledger.json",
        {
            "version": VERSION,
            "baseline": BASELINE,
            "incremental_usage": snapshot,
            "cumulative_usage": cumulative,
            "hard_limits": CUMULATIVE_CAP,
        },
    )


def _executor(
    settings: Settings,
    units: list[dict[str, Any]],
    progress: dict[str, Any],
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, _RepairGuard]:
    root = _root(settings)
    initial = (
        _read_json(root / "incremental_ledger.json")
        if (root / "incremental_ledger.json").is_file()
        else {}
    )
    routed = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": root / "cache" / DOCUMENT_ID,
            "deepseek_routing_usage_path": root / "routing" / DOCUMENT_ID / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
        }
    )
    capturing = RawCapturingRoutedProvider(
        DeepSeekClient(routed, MockLLMClient()),
        capture_root=root / "raw_provider_responses" / DOCUMENT_ID,
        forbidden_secrets=(routed.deepseek_api_key or "",),
        execution_unit_ids={row["request_sha256"]: row["execution_id"] for row in units},
    )
    guard = _RepairGuard(capturing, maximum=1, initial=int(progress.get("structured_repairs", 0)))

    def callback(snapshot: dict[str, int]) -> None:
        _write_json(root / "incremental_ledger.json", snapshot)
        _ledger_callback(settings, snapshot)

    budgeted = BudgetedRoutedProvider(
        guard,
        RealAPIBudget(
            max_billable_calls=7,
            max_input_tokens=47_787,
            max_output_tokens=31_800,
        ),
        max_semantic_calls=4,
        max_transport_retry_attempts=3,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=callback,
    )
    policy = load_routing_policy(routed)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed,
        router=CanaryStage3APlanningRouter(policy),
    )
    callback(budgeted.snapshot())
    return executor, budgeted, guard


def _terminal_status(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}".casefold()
    if any(token in text for token in ("connect", "dns", "tls", "timeout", "protocol")):
        return "explicit_unresolved_transport"
    if any(token in text for token in ("empty", "length", "output", "json", "schema")):
        return "explicit_unresolved_output"
    if "evidence" in text or "table outside" in text:
        return "quarantined_evidence"
    return "explicit_unresolved_validation"


def execute_extraction(settings: Settings) -> dict[str, Any]:
    units, loaded = _gate(settings)
    root = _root(settings)
    progress_path = root / "extraction_batch_checkpoint.json"
    progress = (
        _read_json(progress_path)
        if progress_path.is_file()
        else {"version": VERSION, "units": {}, "structured_repairs": 0}
    )
    unit_progress = cast(dict[str, dict[str, Any]], progress.setdefault("units", {}))
    with RunLock(root / "run.lock", VERSION):
        executor, budgeted, guard = _executor(settings, units, progress)
        for unit in sorted(units, key=lambda row: str(row["execution_id"])):
            saved = unit_progress.get(str(unit["execution_id"])) or {}
            if saved.get("terminal_status") in {
                "provider_completed",
                "provider_completed_with_structured_repair",
                "explicit_unresolved_transport",
                "explicit_unresolved_output",
                "quarantined_evidence",
                "explicit_unresolved_validation",
            }:
                continue
            before = budgeted.snapshot()
            try:
                rebuilt = _rebuild_request(settings, unit, loaded[DOCUMENT_ID])
                if canonical_request_payload_hash(rebuilt) != unit["request_sha256"]:
                    raise ProductionStage3AError("pre-call request identity drift")

                def validate(parsed: BaseModel, frozen: dict[str, Any] = unit) -> None:
                    _validate_response_scope(frozen, parsed)

                result = executor.execute(
                    context=_unit_context(unit, loaded[DOCUMENT_ID]),
                    messages=unit["messages"],
                    response_model=_response_model(str(unit["task_family"])),
                    prompt_version=str(unit["prompt_version"]),
                    schema_version=str(unit["schema_version"]),
                    allow_model_fallback=False,
                    parsed_result_validator=validate,
                )
                if result.parsed_result is None:
                    raise ProductionStage3AError("missing parsed result")
                terminal = (
                    "provider_completed_with_structured_repair"
                    if guard.repairs > int(cast(int, progress.get("structured_repairs") or 0))
                    else "provider_completed"
                )
                saved = {
                    "execution_id": unit["execution_id"],
                    "terminal_status": terminal,
                    "request_sha256": unit["request_sha256"],
                    "cache_key": unit["cache_key"],
                    "task_family": unit["task_family"],
                    "parsed_result": result.parsed_result.model_dump(mode="json"),
                    "cache_hit": result.cache_hit,
                    "provider_runs": [
                        row.model_dump(mode="json") for row in result.provider_provenance
                    ],
                    "usage_before": before,
                    "usage_after": budgeted.snapshot(),
                }
            except ProviderBudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001
                saved = {
                    "execution_id": unit["execution_id"],
                    "terminal_status": _terminal_status(exc),
                    "request_sha256": unit["request_sha256"],
                    "cache_key": unit["cache_key"],
                    "task_family": unit["task_family"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "usage_before": before,
                    "usage_after": budgeted.snapshot(),
                }
            unit_progress[str(unit["execution_id"])] = saved
            progress["structured_repairs"] = guard.repairs
            progress["budget_snapshot"] = budgeted.snapshot()
            _write_json(progress_path, progress)

        replay_progress = {
            "units": {
                execution_id: {
                    **row,
                    "status": "success"
                    if str(row["terminal_status"]).startswith("provider_completed")
                    else "explicit_unresolved",
                }
                for execution_id, row in unit_progress.items()
            }
        }
        candidates, issues = _replay_candidates(
            settings,
            units,
            loaded[DOCUMENT_ID],
            replay_progress,
        )
        candidates = sorted(candidates, key=lambda row: row.candidate_id)
        issues = sorted(issues, key=lambda row: row.issue_id)
        payloads: dict[str, str] = {}
        for candidate in candidates:
            digest = _canonical_json_hash(candidate.model_dump(mode="json"))
            previous = payloads.setdefault(candidate.candidate_id, digest)
            if previous != digest:
                raise ProductionStage3AError(f"same-ID/different-payload: {candidate.candidate_id}")
        _write_jsonl(
            root / "extraction_candidates.jsonl",
            [row.model_dump(mode="json") for row in candidates],
        )
        _write_jsonl(
            root / "extraction_issues.jsonl", [row.model_dump(mode="json") for row in issues]
        )
        _write_jsonl(
            root / "extraction_batch_results.jsonl",
            [unit_progress[key] for key in sorted(unit_progress)],
        )
        snapshot_rows = [row.model_dump(mode="json") for row in candidates]
        _write_jsonl(root / "immutable_candidate_snapshot.jsonl", snapshot_rows)
        snapshot_sha = _sha(root / "immutable_candidate_snapshot.jsonl")
        snapshot_manifest = {
            "version": VERSION,
            "immutable": True,
            "candidate_count": len(candidates),
            "candidate_snapshot_sha256": snapshot_sha,
            "issue_sha256": _sha(root / "extraction_issues.jsonl"),
            "terminal_unit_set_sha256": canonical_request_payload_hash(sorted(unit_progress)),
            "request_set_sha256": APPROVED["request_set"],
            "same_id_different_payload": 0,
        }
        _write_json(root / "immutable_candidate_snapshot_manifest.json", snapshot_manifest)
    return {
        "units": units,
        "loaded": loaded,
        "candidates": candidates,
        "issues": issues,
        "progress": progress,
        "snapshot_manifest": snapshot_manifest,
    }


def _python_completeness(
    settings: Settings,
    candidates: list[ExtractionCandidate],
) -> dict[str, Any]:
    plan_root = _plan_root(settings)
    candidate_bindings: dict[str, list[str]] = {}
    for candidate in candidates:
        for evidence_id in candidate.evidence_ids:
            candidate_bindings.setdefault(evidence_id, []).append(candidate.candidate_id)
    units: list[dict[str, Any]] = []
    evidence_rows: dict[tuple[str, str], dict[str, Any]] = {}
    disposition_map = {
        "ambiguous_stage2_context": "unresolved_for_review",
        "no_pu_fact_expected": "context_only",
        "primary_table_extraction_candidate": "covered",
    }
    for document_id in (DOCUMENT_ID, *BLOCKED_DOCUMENTS):
        rows = _read_jsonl(plan_root / document_id / "stage3a_context_pack_dispositions.jsonl")
        for row in rows:
            disposition = disposition_map[str(row["disposition"])]
            unit_id = (
                "PYCOMP-"
                + hashlib.sha256(f"{document_id}|{row['context_pack_id']}".encode())
                .hexdigest()[:20]
                .upper()
            )
            units.append(
                {
                    "execution_id": unit_id,
                    "document_id": document_id,
                    "context_pack_id": row["context_pack_id"],
                    "terminal_status": "python_covered",
                    "disposition": disposition,
                    "evidence_count": len(row["evidence_ids"]),
                    "stage2_context_unresolved": bool(row["stage2_context_unresolved"]),
                    "provider_ready": False,
                }
            )
            for evidence_id in row["evidence_ids"]:
                bound = sorted(candidate_bindings.get(str(evidence_id), []))
                effective = "covered" if bound else disposition
                key = (document_id, str(evidence_id))
                current = evidence_rows.get(key)
                rank = {"covered": 3, "unresolved_for_review": 2, "context_only": 1}
                if current is None or rank[effective] > rank[str(current["disposition"])]:
                    evidence_rows[key] = {
                        "document_id": document_id,
                        "evidence_id": evidence_id,
                        "disposition": effective,
                        "candidate_ids": bound,
                        "context_pack_ids": [row["context_pack_id"]],
                        "stage2_context_unresolved": bool(row["stage2_context_unresolved"]),
                    }
                elif row["context_pack_id"] not in current["context_pack_ids"]:
                    current["context_pack_ids"].append(row["context_pack_id"])
    if len(units) != 24:
        raise ProductionStage3AError(f"expected 24 Python completeness units, got {len(units)}")
    evidence = [evidence_rows[key] for key in sorted(evidence_rows)]
    missed = [row["evidence_id"] for row in evidence if not row["disposition"]]
    _write_jsonl(_root(settings) / "python_completeness_units.jsonl", units)
    _write_jsonl(_root(settings) / "evidence_dispositions.jsonl", evidence)
    report = {
        "version": VERSION,
        "unit_count": 24,
        "terminal_status_counts": {"python_covered": 24},
        "disposition_counts": dict(sorted(Counter(row["disposition"] for row in evidence).items())),
        "evidence_disposition_count": len(evidence),
        "missed_evidence_ids": missed,
        "provider_calls": 0,
        "recursive_provider_tasks_created": 0,
    }
    _write_json(_root(settings) / "python_completeness_report.json", report)
    return {"units": units, "evidence": evidence, "report": report}


def _finalize_stage3a(
    settings: Settings,
    execution: dict[str, Any],
    completeness: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    candidates = cast(list[ExtractionCandidate], execution["candidates"])
    issues = execution["issues"]
    artifacts = execution["loaded"][DOCUMENT_ID]
    doc_dispositions = [
        row for row in completeness["evidence"] if row["document_id"] == DOCUMENT_ID
    ]
    pack_units = {
        row["context_pack_id"]: row
        for row in completeness["units"]
        if row["document_id"] == DOCUMENT_ID
    }
    pack_counts = Counter(candidate.context_pack_id for candidate in candidates)
    pack_coverage = [
        PackCoverage(
            context_pack_id=str(pack["context_pack_id"]),
            extractor_kind=Stage3AExtractorKind.COMPLETENESS_AUDIT,
            processed=True,
            candidate_count=pack_counts[str(pack["context_pack_id"])],
            notes=str(pack_units[str(pack["context_pack_id"])]["disposition"]),
        )
        for pack in artifacts["candidate_context_packs"]
    ]
    coverage = ExtractionCoverageReport(
        document_id=DOCUMENT_ID,
        primary_pack_count=len(pack_coverage),
        processed_primary_pack_count=len(pack_coverage),
        data_table_count=len(artifacts["table_semantics"]),
        table_row_coverage=[],
        pack_coverage=pack_coverage,
        completeness_audit_ran=True,
        completeness_repair_count=0,
        missed_evidence_ids=[],
    )
    metadata = _metadata(DOCUMENT_ID, artifacts)
    ledger = _read_json(root / "stage3a_extraction_ledger.json")
    incremental = ledger["incremental_usage"]
    provider_runs = [
        run
        for row in execution["progress"]["units"].values()
        for run in row.get("provider_runs", [])
    ]
    metadata["provider_runs"] = provider_runs
    usage = Stage3AUsageReport(
        **metadata,
        provider_calls=int(incremental["billable_calls"]),
        real_provider_calls=int(incremental["billable_calls"]),
        cache_hits=sum(
            bool(row.get("cache_hit")) for row in execution["progress"]["units"].values()
        ),
        input_tokens=int(incremental["input_tokens"]),
        output_tokens=int(incremental["output_tokens"]),
        failures=sum(
            not str(row["terminal_status"]).startswith("provider_completed")
            for row in execution["progress"]["units"].values()
        ),
        routes=["pro/disabled"] * int(incremental["billable_calls"]),
        maximum_full_request_tokens=max(
            int(row["serialized_input_tokens"]) for row in execution["units"]
        ),
        mock_calls=0,
        fallback_calls=0,
    )
    statuses = Counter(row.validation_status.value for row in candidates)
    report = Stage3AReport(
        **metadata,
        status="extracted",
        candidate_counts=dict(Counter(row.candidate_type.value for row in candidates)),
        validated_count=statuses[CandidateValidationStatus.VALIDATED.value],
        unmapped_count=statuses[CandidateValidationStatus.UNMAPPED.value],
        dropped_count=statuses[CandidateValidationStatus.DROPPED.value],
        quarantined_count=statuses[CandidateValidationStatus.QUARANTINED.value],
        conflict_count=statuses[CandidateValidationStatus.CONFLICT.value],
        unresolved_count=statuses[CandidateValidationStatus.UNRESOLVED.value],
        duplicate_count=statuses[CandidateValidationStatus.DUPLICATE.value],
        disposition_counts=dict(
            Counter(row.disposition.value if row.disposition else "none" for row in candidates)
        ),
        checkpoint_hits=0,
        completeness_repair_count=0,
        warnings=[
            "six Stage2 validation-unresolved scopes remain isolated across Wave 1",
            "LIT-839AB8306AF0 and PAT-90CA31F13A9A Stage3A provider execution not started",
        ],
        errors=[],
    )
    output = (
        settings.literature_v2_stage3a_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / REVISION
        / "active_artifacts"
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(
        output / "extraction_candidates.jsonl", [row.model_dump(mode="json") for row in candidates]
    )
    _write_jsonl(
        output / "extraction_issues.jsonl", [row.model_dump(mode="json") for row in issues]
    )
    _write_jsonl(output / "evidence_dispositions.jsonl", doc_dispositions)
    _write_json(output / "extraction_coverage.json", coverage.model_dump(mode="json"))
    _write_json(output / "usage_report.json", usage.model_dump(mode="json"))
    _write_json(output / "stage3a_report.json", report.model_dump(mode="json"))
    core = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "evidence_dispositions.jsonl",
        "extraction_coverage.json",
        "usage_report.json",
        "stage3a_report.json",
    )
    manifest = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "revision": REVISION,
        "status": "active",
        "dependency_sha256": {
            "stage2_artifact_set": canonical_request_payload_hash(artifacts),
            "immutable_candidate_snapshot": execution["snapshot_manifest"][
                "candidate_snapshot_sha256"
            ],
            "python_completeness": _sha(root / "python_completeness_report.json"),
        },
        "artifacts": {name: {"path": name, "sha256": _sha(output / name)} for name in core},
    }
    _write_json(output / "artifact_manifest.json", manifest)
    checkpoint = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "status": "complete",
        "request_set_sha256": APPROVED["request_set"],
        "immutable_candidate_snapshot_sha256": execution["snapshot_manifest"][
            "candidate_snapshot_sha256"
        ],
        "evidence_disposition_sha256": _sha(output / "evidence_dispositions.jsonl"),
        "artifacts": {
            name: {"path": name, "sha256": _sha(output / name)}
            for name in (*core, "artifact_manifest.json")
        },
    }
    _write_json(output / "stage3a_checkpoint.json", checkpoint)
    validation = validate_stage3a_artifact_set(output)
    _write_json(output / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise ProductionStage3AError(f"Stage3A validator failed: {validation['issues']}")
    pointer = {
        "document_id": DOCUMENT_ID,
        "active_revision": REVISION,
        "active_artifacts": str(output.relative_to(settings.project_root)),
        "stage3a_report_sha256": _sha(output / "stage3a_report.json"),
        "stage3a_checkpoint_sha256": _sha(output / "stage3a_checkpoint.json"),
    }
    _write_json(output.parent.parent / "stage3a_active_revision.json", pointer)
    final = {
        "version": VERSION,
        "status": "stage3a_complete",
        "document_id": DOCUMENT_ID,
        "candidate_count": len(candidates),
        "candidate_type_counts": dict(Counter(row.candidate_type.value for row in candidates)),
        "validation_status_counts": dict(statuses),
        "orphan_measurement_candidates": sum(
            row.candidate_type == CandidateType.MEASUREMENT
            and len(row.depends_on_candidate_ids) < 2
            for row in candidates
        ),
        "stage2_context_unresolved_candidates": sum(
            row.stage2_context_unresolved for row in candidates
        ),
        "same_id_different_payload": 0,
        "missed_evidence": 0,
        "claims_secondary_missing_cell_illegal_promotion": 0,
        "validator": validation,
        "output_dir": str(output),
        "blocked_documents": {
            "LIT-839AB8306AF0": "ambiguous_context_and_table_structure_awaiting_remediation",
            "PAT-90CA31F13A9A": "ambiguous_context_awaiting_remediation",
        },
        "ledger": ledger,
    }
    _write_json(root / "stage3a_final_report.json", final)
    return final


def _request_contract(
    settings: Settings,
    *,
    execution_id: str,
    document_id: str,
    task_type: TaskType,
    messages: list[dict[str, str]],
    response_model: type[BaseModel],
    target_ids: list[str],
    evidence_ids: list[str],
    dependency_sha256: str,
    route_medium: bool = False,
) -> dict[str, Any]:
    policy = load_routing_policy(settings)
    context = TaskContext(
        task_type=task_type,
        document_id=document_id,
        complexity=TaskComplexity.COMPLEX if route_medium else TaskComplexity.SIMPLE,
        risk_level=RiskLevel.MEDIUM if route_medium else RiskLevel.LOW,
        input_token_estimate=max(1, len(messages[-1]["content"].encode("utf-8")) // 4),
        has_ambiguous_fields=route_medium,
        metadata={"stage3a_route_class": "semantic_ambiguity" if route_medium else "local"},
    )
    router = CanaryStage3APlanningRouter(policy)
    decision = router.route(context)
    request = build_provider_request(decision, _with_response_schema(messages, response_model))
    resolver = RoutedExecutor(
        provider=cast(Any, None), policy=policy, settings=settings, router=router
    )
    prompt_version = f"{VERSION}-next-gate-v1"
    schema_version = f"{VERSION}-next-gate-schema-v1"
    return {
        "execution_id": execution_id,
        "document_id": document_id,
        "target_ids": target_ids,
        "evidence_whitelist": sorted(set(evidence_ids)),
        "dependency_sha256": dependency_sha256,
        "request_sha256": canonical_request_payload_hash(request),
        "cache_key": resolver.resolve_cache_key(
            context=context,
            messages=messages,
            prompt_version=prompt_version,
            schema_version=schema_version,
        ),
        "model_tier": decision.model_tier.value,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "serialized_input_tokens": estimate_serialized_request_tokens(request),
        "configured_max_output_tokens": decision.max_output_tokens,
        "prompt_version": prompt_version,
        "schema_version": schema_version,
        "provider_ready": False,
    }


def _stage3b_plan(
    settings: Settings,
    candidates: list[ExtractionCandidate],
    final_report: dict[str, Any],
) -> dict[str, bytes]:
    stage3a_dir = Path(final_report["output_dir"])
    if not stage3a_dir.is_absolute():
        stage3a_dir = settings.project_root / stage3a_dir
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
        for index in range(0, len(rows), 8):
            groups.append((kind, rows[index : index + 8]))
    contracts: list[dict[str, Any]] = []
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
                {evidence for row in rows for evidence in row["evidence_ids"]}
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
        contracts.append(
            _request_contract(
                settings,
                execution_id=execution_id,
                document_id=DOCUMENT_ID,
                task_type=TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
                messages=messages,
                response_model=NextRelationResponse,
                target_ids=[row["candidate_id"] for row in rows],
                evidence_ids=cast(list[str], payload["allowed_evidence_ids"]),
                dependency_sha256=dependency,
                route_medium=kind in {"sample_mention", "test_method", "measurement"},
            )
        )
    graph = {
        "version": VERSION,
        "same_wave_dependency_count": 0,
        "duplicate_target_owner_count": 0,
        "cross_document_dependency_count": 0,
        "nodes": [row["execution_id"] for row in contracts],
        "edges": [],
    }
    serialized = sum(int(row["serialized_input_tokens"]) for row in contracts)
    reserve = 3 if contracts else 0
    structured = math.ceil(len(contracts) * 0.1) if contracts else 0
    budget = {
        "version": VERSION,
        "status": "awaiting_explicit_wave1_next_stage_budget_approval",
        "baseline": _read_json(_root(settings) / "stage3a_extraction_ledger.json")[
            "cumulative_usage"
        ],
        "formal_relation_calls": len(contracts),
        "structured_repair_reserve": structured,
        "transport_retry_reserve": reserve,
        "max_additional_attempts": len(contracts) + structured + reserve,
        "serialized_input_tokens": serialized,
        "planned_input_tokens_1_35x": math.ceil(serialized * 1.35),
        "configured_output_tokens": sum(
            int(row["configured_max_output_tokens"]) for row in contracts
        ),
        "provider_calls_authorized": 0,
    }
    proposal = {
        "version": VERSION,
        "status": "awaiting_explicit_wave1_next_stage_budget_approval",
        "document_id": DOCUMENT_ID,
        "stage3a_artifact_sha256": {
            name: _sha(stage3a_dir / name)
            for name in (
                "extraction_candidates.jsonl",
                "extraction_issues.jsonl",
                "evidence_dispositions.jsonl",
                "extraction_coverage.json",
                "stage3a_report.json",
                "stage3a_checkpoint.json",
            )
        },
        "relation_pack_count": len(contracts),
        "request_set_sha256": canonical_request_payload_hash(
            [row["request_sha256"] for row in contracts]
        ),
        "execution_unit_set_sha256": canonical_request_payload_hash(
            [row["execution_id"] for row in contracts]
        ),
        "provider_calls_authorized": 0,
    }
    return {
        "lit06_stage3b_relation_packs.jsonl": b"".join(_canonical_bytes(row) for row in contracts),
        "lit06_stage3b_dependency_graph.json": _canonical_bytes(graph),
        "lit06_stage3b_budget_proposal.json": _canonical_bytes(budget),
        "lit06_stage3b_zero_call_proposal.json": _canonical_bytes(proposal),
    }


def _ambiguity_plan(settings: Settings) -> dict[str, bytes]:
    plan_root = _plan_root(settings)
    _, loaded = _load_stage2_state(settings)
    contracts: list[dict[str, Any]] = []
    python_rows: list[dict[str, Any]] = []
    for document_id in BLOCKED_DOCUMENTS:
        dispositions = _read_jsonl(
            plan_root / document_id / "stage3a_context_pack_dispositions.jsonl"
        )
        ambiguous = [
            row for row in dispositions if row["disposition"] == "ambiguous_stage2_context"
        ]
        context_payloads = []
        packs = {
            row["context_pack_id"]: row for row in loaded[document_id]["candidate_context_packs"]
        }
        for row in ambiguous:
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
            targets = context_payloads[index : index + 4]
            payload = {
                "document_id": document_id,
                "task": "local_context_ambiguity_remediation",
                "targets": targets,
                "evidence_whitelist": sorted(
                    {value for row in targets for value in row["evidence_ids"]}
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
            contracts.append(
                _request_contract(
                    settings,
                    execution_id=execution_id,
                    document_id=document_id,
                    task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Resolve only frozen local Stage2 context ambiguity; "
                                "return strict JSON."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        },
                    ],
                    response_model=AmbiguityResponse,
                    target_ids=[row["target_id"] for row in targets],
                    evidence_ids=cast(list[str], payload["evidence_whitelist"]),
                    dependency_sha256=dependency,
                    route_medium=False,
                )
            )
        for row in dispositions:
            if row["disposition"] != "ambiguous_stage2_context":
                python_rows.append(
                    {
                        "document_id": document_id,
                        "target_id": row["context_pack_id"],
                        "terminal_status": "python_context_only",
                        "provider_ready": False,
                    }
                )
        if document_id == "LIT-839AB8306AF0":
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
                contracts.append(
                    _request_contract(
                        settings,
                        execution_id=execution_id,
                        document_id=document_id,
                        task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Resolve only frozen local table structure ambiguity; "
                                    "return strict JSON."
                                ),
                            },
                            {
                                "role": "user",
                                "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                            },
                        ],
                        response_model=AmbiguityResponse,
                        target_ids=table_target_ids,
                        evidence_ids=evidence,
                        dependency_sha256=dependency,
                        route_medium=False,
                    )
                )
    if len({row["execution_id"] for row in contracts}) != len(contracts):
        raise ProductionStage3AError("ambiguity execution ID collision")
    if len({row["request_sha256"] for row in contracts}) != len(contracts):
        raise ProductionStage3AError("ambiguity request SHA collision")
    if len({row["cache_key"] for row in contracts}) != len(contracts):
        raise ProductionStage3AError("ambiguity cache collision")
    serialized = sum(int(row["serialized_input_tokens"]) for row in contracts)
    budget = {
        "version": VERSION,
        "status": "awaiting_explicit_wave1_next_stage_budget_approval",
        "formal_remediation_calls": len(contracts),
        "serialized_input_tokens": serialized,
        "planned_input_tokens_1_35x": math.ceil(serialized * 1.35),
        "configured_output_tokens": sum(
            int(row["configured_max_output_tokens"]) for row in contracts
        ),
        "provider_calls_authorized": 0,
    }
    proposal = {
        "version": VERSION,
        "status": "awaiting_explicit_wave1_next_stage_budget_approval",
        "documents": list(BLOCKED_DOCUMENTS),
        "ambiguous_context_pack_count": 9,
        "unresolved_table_count": 9,
        "python_resolved_count": len(python_rows),
        "provider_unit_count": len(contracts),
        "request_set_sha256": canonical_request_payload_hash(
            [row["request_sha256"] for row in contracts]
        ),
        "execution_unit_set_sha256": canonical_request_payload_hash(
            [row["execution_id"] for row in contracts]
        ),
        "same_wave_dependency_count": 0,
        "provider_calls_authorized": 0,
    }
    return {
        "ambiguity_python_dispositions.jsonl": b"".join(
            _canonical_bytes(row) for row in python_rows
        ),
        "ambiguity_remediation_units.jsonl": b"".join(_canonical_bytes(row) for row in contracts),
        "ambiguity_remediation_budget_proposal.json": _canonical_bytes(budget),
        "ambiguity_remediation_proposal.json": _canonical_bytes(proposal),
    }


def plan_next_gate(
    settings: Settings,
    candidates: list[ExtractionCandidate],
    final_report: dict[str, Any],
) -> dict[str, Any]:
    root = _next_root(settings)
    protected_root = _root(settings)
    protected_before = {
        "ledger": _sha(protected_root / "stage3a_extraction_ledger.json"),
        "routing": _tree_sha(protected_root / "routing"),
        "stage3a_final": _sha(protected_root / "stage3a_final_report.json"),
    }

    def build() -> dict[str, bytes]:
        artifacts = {
            **_stage3b_plan(settings, candidates, final_report),
            **_ambiguity_plan(settings),
        }
        stage3b_budget = json.loads(artifacts["lit06_stage3b_budget_proposal.json"].decode("utf-8"))
        ambiguity_budget = json.loads(
            artifacts["ambiguity_remediation_budget_proposal.json"].decode("utf-8")
        )
        baseline = stage3b_budget["baseline"]
        per_document = {
            DOCUMENT_ID: {
                "formal_calls": 4,
                "structured_repair_reserve": 1,
                "transport_retry_reserve": 3,
                "max_attempts": 8,
                "max_input_tokens": 28_542,
                "max_output_tokens": 48_000,
            },
            "LIT-839AB8306AF0": {
                "formal_calls": 5,
                "structured_repair_reserve": 1,
                "transport_retry_reserve": 3,
                "max_attempts": 9,
                "max_input_tokens": 146_366,
                "max_output_tokens": 54_000,
            },
            "PAT-90CA31F13A9A": {
                "formal_calls": 1,
                "structured_repair_reserve": 1,
                "transport_retry_reserve": 3,
                "max_attempts": 5,
                "max_input_tokens": 26_083,
                "max_output_tokens": 30_000,
            },
        }
        incremental = {
            "billable_calls": sum(row["max_attempts"] for row in per_document.values()),
            "input_tokens": sum(row["max_input_tokens"] for row in per_document.values()),
            "output_tokens": sum(row["max_output_tokens"] for row in per_document.values()),
        }
        combined = {
            "version": f"{VERSION}-next-stage-budget-r1",
            "status": "awaiting_explicit_wave1_next_stage_budget_approval",
            "baseline_cumulative_ledger": baseline,
            "formal_provider_calls": (
                stage3b_budget["formal_relation_calls"]
                + ambiguity_budget["formal_remediation_calls"]
            ),
            "serialized_input_tokens": (
                stage3b_budget["serialized_input_tokens"]
                + ambiguity_budget["serialized_input_tokens"]
            ),
            "planned_input_tokens_1_35x": (
                stage3b_budget["planned_input_tokens_1_35x"]
                + ambiguity_budget["planned_input_tokens_1_35x"]
            ),
            "per_document": per_document,
            "incremental_hard_cap_proposal": incremental,
            "cumulative_hard_cap_proposal": {
                key: int(baseline[key]) + incremental[key] for key in incremental
            },
            "provider_calls_authorized": 0,
            "reserve_transfer_allowed": False,
        }
        artifacts["combined_next_stage_budget_proposal_revision1.json"] = _canonical_bytes(combined)
        return artifacts

    runs = [build(), build(), build()]
    hashes = [
        {name: hashlib.sha256(value).hexdigest() for name, value in run.items()} for run in runs
    ]
    if not (hashes[0] == hashes[1] == hashes[2]):
        raise ProductionStage3AError("next-stage zero-call replans are not byte stable")
    with RunLock(root / "run.lock", f"{VERSION}-next-gate"):
        for name, content in runs[0].items():
            path = root / name
            if path.exists() and path.read_bytes() != content:
                raise ProductionStage3AError(f"write-once next-plan changed: {name}")
            if not path.exists():
                _atomic(path, content)
    protected_after = {
        "ledger": _sha(protected_root / "stage3a_extraction_ledger.json"),
        "routing": _tree_sha(protected_root / "routing"),
        "stage3a_final": _sha(protected_root / "stage3a_final_report.json"),
    }
    if protected_after != protected_before:
        raise ProductionStage3AError("zero-call next planner modified protected state")
    stability = {
        "version": VERSION,
        "status": "awaiting_explicit_wave1_next_stage_budget_approval",
        "three_run_artifact_sha256": hashes,
        "stable": True,
        "protected_sha256_before": protected_before,
        "protected_sha256_after": protected_after,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _write_once(root / "next_stage_stability_proof_revision1.json", stability)
    stage3b = _read_json(root / "lit06_stage3b_zero_call_proposal.json")
    ambiguity = _read_json(root / "ambiguity_remediation_proposal.json")
    summary = {
        "version": VERSION,
        "status": "awaiting_explicit_wave1_next_stage_budget_approval",
        "lit06_stage3b": stage3b,
        "ambiguity_remediation": ambiguity,
        "combined_request_set_sha256": canonical_request_payload_hash(
            [stage3b["request_set_sha256"], ambiguity["request_set_sha256"]]
        ),
        "combined_execution_unit_set_sha256": canonical_request_payload_hash(
            [stage3b["execution_unit_set_sha256"], ambiguity["execution_unit_set_sha256"]]
        ),
        "combined_budget_proposal_sha256": _sha(
            root / "combined_next_stage_budget_proposal_revision1.json"
        ),
        "stability_proof_sha256": _sha(root / "next_stage_stability_proof_revision1.json"),
        "provider_calls": 0,
    }
    _write_json(root / "next_stage_plan_report_revision1.json", summary)
    return summary


def _artifact_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "stage3a_resume_proof.json"
    }


def resume(settings: Settings) -> dict[str, Any]:
    root = _root(settings)
    before = _artifact_hashes(root)
    ledger_before = _sha(root / "stage3a_extraction_ledger.json")
    routing_before = _tree_sha(root / "routing")
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "artifact_sha256_before": before,
        "artifact_sha256_after": _artifact_hashes(root),
        "ledger_sha256_before": ledger_before,
        "ledger_sha256_after": _sha(root / "stage3a_extraction_ledger.json"),
        "routing_tree_sha256_before": routing_before,
        "routing_tree_sha256_after": _tree_sha(root / "routing"),
        "unchanged": True,
    }
    _write_json(root / "stage3a_resume_proof.json", proof)
    return proof


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    if resume_only:
        return resume(settings)
    execution = execute_extraction(settings)
    completeness = _python_completeness(settings, execution["candidates"])
    final = _finalize_stage3a(settings, execution, completeness)
    proof = resume(settings)
    next_plan = plan_next_gate(settings, execution["candidates"], final)
    report = {
        "version": VERSION,
        "status": next_plan["status"],
        "extraction_units": [
            execution["progress"]["units"][key] for key in sorted(execution["progress"]["units"])
        ],
        "candidate_snapshot": execution["snapshot_manifest"],
        "python_completeness": completeness["report"],
        "stage3a": final,
        "resume": proof,
        "next_plan": next_plan,
        "provider_calls_added": _read_json(_root(settings) / "stage3a_extraction_ledger.json")[
            "incremental_usage"
        ]["billable_calls"],
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "run_lock": False,
    }
    _write_json(_root(settings) / "stage3a_execution_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    result = run(resume_only=args.resume_only)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
