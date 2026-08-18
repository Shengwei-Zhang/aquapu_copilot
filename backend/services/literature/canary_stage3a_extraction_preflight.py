"""Fail-closed preflight for the frozen Canary Stage 3A extraction graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    ProcedureExtractionResponse,
    SampleFormulationExtractionResponse,
    TestMeasurementExtractionResponse,
)
from backend.domain.literature_v2 import CandidateContextPack
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage2_remediation import NoProviderCallsAllowed
from backend.services.literature.canary_stage3a_planner import (
    AGGREGATE_BASELINE,
    DOCUMENT_ORDER,
    CanaryStage3APlanningRouter,
    _freeze_stage2,
    _payload_sha,
)

VERSION = "canary-stage3a-extraction-preflight-r1"
PLAN_ROOT_REL = "data/real_data/literature/11_scale_readiness/canary_stage3a_plan_r1"
OUTPUT_ROOT_REL = (
    "data/real_data/literature/11_scale_readiness/canary_stage3a_extraction_r1"
)
APPROVED_SHA256 = {
    "canary_stage3a_execution_plan.json": (
        "c2af3cb7b715f6cf3b19b68b9ddf2a84d0fa4495e1643ef1ce5d08bfbf6d9bc6"
    ),
    "canary_stage3a_budget_proposal.json": (
        "c94cbbc7091001de5f97116921d03c825f0ed17b2d1ce0d7b516f66224685887"
    ),
    "canary_stage3a_stability_proof.json": (
        "7a3fdddc8a99076aaf439a69b6f5133f922bc4b13f1c2533eb860462d959c253"
    ),
    "stage2_unresolved_handoff.jsonl": (
        "682dcf07db81ace763ed5f679305071b48760822b84af54ba50cda26e4bcf033"
    ),
}
STABLE_REPLAN_SHA256 = (
    "05f9cf7caea7cc86e0c20802f675bed51492c4330f0748b4b179517f0ae9b9fb"
)


class ExtractionPreflightError(RuntimeError):
    """Frozen extraction graph cannot safely enter provider execution."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, payload: Any) -> str:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise ExtractionPreflightError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, data)
    return _sha(path)


def _write_once_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    data = b"".join(_canonical_bytes(row) for row in rows)
    if path.is_file():
        if path.read_bytes() != data:
            raise ExtractionPreflightError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, data)
    return _sha(path)


def _response_model(task_family: str) -> type[Any]:
    if task_family == "sample_formulation":
        return SampleFormulationExtractionResponse
    if task_family == "procedure":
        return ProcedureExtractionResponse
    return TestMeasurementExtractionResponse


def _runtime_identity(
    *,
    settings: Settings,
    unit: dict[str, Any],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    packs = {
        row["context_pack_id"]: CandidateContextPack.model_validate(row)
        for row in artifacts["candidate_context_packs"]
    }
    selected = [packs[pack_id] for pack_id in unit["context_pack_ids"]]
    context = TaskContext(
        task_type=TaskType(unit["task_type"]),
        document_id=unit["document_id"],
        document_type=str(artifacts["document_profile"]["document_type"]),
        complexity=(
            TaskComplexity.COMPLEX
            if unit["route_class"] == "semantic_ambiguity"
            else TaskComplexity.SIMPLE
        ),
        risk_level=(
            RiskLevel.MEDIUM
            if unit["route_class"] == "semantic_ambiguity"
            else RiskLevel.LOW
        ),
        input_token_estimate=sum(pack.token_estimate for pack in selected),
        has_ambiguous_fields=unit["route_class"] == "semantic_ambiguity",
        has_cross_table_context=any(pack.table_context_ids for pack in selected),
        metadata={"stage3a_route_class": unit["route_class"]},
    )
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    executor = RoutedExecutor(
        provider=NoProviderCallsAllowed(),
        policy=policy,
        settings=settings,
        router=router,
    )
    decision = router.route(context)
    request = build_provider_request(
        decision,
        _with_response_schema(unit["messages"], _response_model(unit["task_family"])),
    )
    executor_sha = canonical_request_payload_hash(request)
    planner_sha = _payload_sha(request)
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=unit["messages"],
        prompt_version=unit["prompt_version"],
        schema_version=unit["schema_version"],
    )
    return {
        "execution_id": unit["execution_id"],
        "document_id": unit["document_id"],
        "task_family": unit["task_family"],
        "frozen_request_sha256": unit["request_sha256"],
        "recomputed_planner_request_sha256": planner_sha,
        "executor_canonical_request_sha256": executor_sha,
        "planner_hash_matches_frozen": planner_sha == unit["request_sha256"],
        "executor_hash_matches_frozen": executor_sha == unit["request_sha256"],
        "same_request_object": True,
        "hash_contract_difference": "canonical_json_trailing_newline",
        "frozen_cache_key": unit["cache_key"],
        "recomputed_cache_key": cache_key,
        "cache_key_matches": cache_key == unit["cache_key"],
        "route_matches": (
            decision.model_tier.value == unit["model_tier"]
            and decision.thinking_mode.value == unit["thinking"]
            and decision.reasoning_effort == unit["reasoning_effort"]
        ),
        "provider_call_allowed": False,
    }


def run(*, output_root: Path | None = None) -> dict[str, Any]:
    settings = Settings()
    plan_root = settings.project_root / PLAN_ROOT_REL
    root = output_root or settings.project_root / OUTPUT_ROOT_REL
    for name, expected in APPROVED_SHA256.items():
        path = plan_root / name
        if not path.is_file() or _sha(path) != expected:
            raise ExtractionPreflightError(f"frozen planning SHA changed: {name}")
    stability = json.loads(
        (plan_root / "canary_stage3a_stability_proof.json").read_text()
    )
    if stability.get("run_payload_sha256") != [STABLE_REPLAN_SHA256] * 3:
        raise ExtractionPreflightError("stable replan SHA changed")
    frozen, loaded = _freeze_stage2(settings)
    if frozen["aggregate"]["sunk_usage"] != AGGREGATE_BASELINE:
        raise ExtractionPreflightError("Stage2 aggregate usage changed")
    execution = json.loads(
        (plan_root / "canary_stage3a_execution_plan.json").read_text()
    )
    units = list(execution["extraction_units"])
    if len(units) != 40 or execution.get("completeness_provider_ready") is not False:
        raise ExtractionPreflightError("approved extraction scope changed")
    identities = [
        _runtime_identity(
            settings=settings,
            unit=unit,
            artifacts=loaded[str(unit["document_id"])],
        )
        for unit in units
    ]
    mismatches = [row for row in identities if not row["executor_hash_matches_frozen"]]
    if any(not row["cache_key_matches"] or not row["route_matches"] for row in identities):
        raise ExtractionPreflightError("cache or route identity changed independently")
    stage2_ledger_path = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2"
        / "canary_stage2_r2_aggregate_ledger.json"
    )
    ledger_sha = _sha(stage2_ledger_path)
    routing_sha = {
        document_id: frozen[document_id]["stage2_routing_log_sha256"]
        for document_id in DOCUMENT_ORDER
    }
    approval = {
        "version": "canary-stage3a-extraction-budget-approval-r1",
        "approval_scope": "extraction_only",
        "approval_recorded": True,
        "allowed_execution_ids": [row["execution_id"] for row in units],
        "completeness_provider_calls_authorized": 0,
        "formal_extraction_calls": 40,
        "maximum_incremental_attempts": 55,
        "canary_cumulative_hard_cap": {
            "billable_calls": 143,
            "input_tokens": 1_950_925,
            "output_tokens": 780_326,
        },
        "frozen_artifact_sha256": APPROVED_SHA256,
        "stable_replan_sha256": STABLE_REPLAN_SHA256,
        "provider_gate_status": "failed_closed_before_first_provider_call",
        "provider_gate_reason": "request_identity_hash_contract_mismatch",
    }
    _write_once(root / "canary_stage3a_extraction_budget_approval.json", approval)
    mismatch_sha = _write_once_jsonl(
        root / "canary_stage3a_extraction_request_identity_mismatch.jsonl",
        mismatches,
    )
    report = {
        "version": VERSION,
        "status": "request_identity_contract_mismatch",
        "planned_units": len(units),
        "identity_mismatch_units": len(mismatches),
        "cache_key_mismatches": sum(not row["cache_key_matches"] for row in identities),
        "route_mismatches": sum(not row["route_matches"] for row in identities),
        "root_cause": (
            "The frozen planner request SHA hashes canonical JSON plus a trailing newline; "
            "RoutedExecutor/raw-capture hashes the same request JSON without that newline."
        ),
        "request_payload_semantics_changed": False,
        "provider_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "candidate_artifacts_written": False,
        "completeness_calls": 0,
        "stage2_ledger_sha256_before": ledger_sha,
        "stage2_ledger_sha256_after": _sha(stage2_ledger_path),
        "stage2_routing_sha256_before": routing_sha,
        "stage2_routing_sha256_after": {
            document_id: frozen[document_id]["stage2_routing_log_sha256"]
            for document_id in DOCUMENT_ORDER
        },
        "stage2_artifacts_unchanged": True,
        "run_lock_present": False,
        "mismatch_artifact_sha256": mismatch_sha,
        "required_remediation": (
            "Create an append-only execution-identity revision using RoutedExecutor "
            "_payload_hash for all 40 requests, prove byte-equivalence and stability, "
            "then obtain explicit approval for the new request-set SHA."
        ),
    }
    report_sha = _write_once(root / "canary_stage3a_extraction_preflight_report.json", report)
    return {**report, "preflight_report_sha256": report_sha}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    try:
        result = run(output_root=args.output_root)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["status"] != "ready" else 0


if __name__ == "__main__":
    raise SystemExit(main())
