"""Execute the frozen six-request Production Expansion R2 Stage 2 wave."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import NonBillableProviderPreflightError, ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    canonical_request_payload_hash,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.production_expansion_r2_planner import (
    BASELINE,
    ROUTING_PROFILES,
)
from backend.services.literature.production_jobs import _ProductionProfileRouter
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)

REQUEST_SET_SHA = "337475b993cca02371e06606f42ae8c641d70f5b83c8937f9f4611c806ca1cd3"
EXECUTION_UNIT_SET_SHA = (
    "7092777d335264249133ce8a195eb882873fe47ca20a305bdb9bd2a0529a98aa"
)
FROZEN_FILE_SHA = {
    "production_expansion_r2_input_snapshot.json": (
        "48ea833b9eba026e205c7bb4a0d5a5cc692041802dc74ea1355873c60a83e6d8"
    ),
    "production_expansion_r2_request_set_manifest.json": (
        "c7def8452dfeaa8f2b23b96449c189ca89c3b4add0f7e37873e25f40b34de1bf"
    ),
    "production_expansion_r2_execution_units.jsonl": (
        "92f8e8a086ea7a033f9e06cca800ae0bb031e8d7558721422d403384256390ed"
    ),
    "production_expansion_r2_budget_proposal.json": (
        "7ea955c31901db533cabdfb59832f78bdfcd339debd5edd3bf2d3fefcafe71d1"
    ),
    "production_expansion_r2_stability_proof.json": (
        "d93f15bef71eb0105e4272c2b8b3a003f69e5bf98fc7f733cee51f2296e3f985"
    ),
}


class UnapprovedProviderRequest(NonBillableProviderPreflightError):
    """A downstream request was materialized but is outside this frozen wave."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class _ApprovedRequestGuard:
    def __init__(
        self,
        provider: RawCapturingRoutedProvider,
        *,
        request_sha: str,
        cache_key: str,
        structured_repair_reserve: int,
    ) -> None:
        self._provider = provider
        self.request_sha = request_sha
        self.cache_key = cache_key
        self.structured_repair_reserve = structured_repair_reserve
        self.formal_attempted = False
        self.repair_attempts = 0
        self.blocked_downstream: dict[str, Any] | None = None
        self._bound: dict[str, Any] = {}
        self.last_call_metrics: ProviderCallMetrics | None = None

    def bind_execution(self, **kwargs: Any) -> None:
        self._bound = kwargs
        self._provider.bind_execution(**kwargs)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        request_sha = canonical_request_payload_hash(payload)
        context = self._bound.get("context")
        task_type = context.task_type if context is not None else None
        bound_cache_key = self._bound.get("cache_key")
        if not self.formal_attempted:
            if request_sha != self.request_sha or bound_cache_key != self.cache_key:
                raise UnapprovedProviderRequest("first provider request is not frozen R2 unit")
            self.formal_attempted = True
        elif task_type == TaskType.JSON_REPAIR:
            if self.repair_attempts >= self.structured_repair_reserve:
                raise UnapprovedProviderRequest("structured repair reserve exhausted")
            self.repair_attempts += 1
        else:
            self.blocked_downstream = {
                "request_sha256": request_sha,
                "cache_key": bound_cache_key,
                "task": task_type.value if task_type is not None else None,
            }
            raise UnapprovedProviderRequest("downstream request awaits a new frozen wave")
        try:
            content = self._provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
        finally:
            self.last_call_metrics = self._provider.last_call_metrics
        return content


def _load_units(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _raw_count(root: Path) -> int:
    return sum(1 for path in root.rglob("*.json") if path.is_file())


def run() -> dict[str, Any]:
    settings = Settings()
    plan_root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
    )
    execution_root = plan_root / "execution-wave1"
    if execution_root.exists():
        raise RuntimeError("R2 execution-wave1 is write-once and already exists")
    for name, expected in FROZEN_FILE_SHA.items():
        actual = _sha(plan_root / name)
        if actual != expected:
            raise RuntimeError(f"Frozen R2 artifact mismatch: {name}: {actual}")
    manifest = json.loads(
        (plan_root / "production_expansion_r2_request_set_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    if manifest.get("request_set_sha256") != REQUEST_SET_SHA:
        raise RuntimeError("R2 request-set SHA mismatch")
    if manifest.get("execution_unit_set_sha256") != EXECUTION_UNIT_SET_SHA:
        raise RuntimeError("R2 execution-unit-set SHA mismatch")
    batch = json.loads(
        (
            settings.literature_job_root
            / "batches/BATCH-C494C8D45CDD4DF2A8C6/batch.json"
        ).read_text(encoding="utf-8")
    )
    if batch.get("aggregate_usage") != BASELINE:
        raise RuntimeError("R2 baseline ledger mismatch")
    if list(settings.project_root.rglob("run.lock")):
        raise RuntimeError("Active run.lock blocks R2 execution")

    budget = json.loads(
        (plan_root / "production_expansion_r2_budget_proposal.json").read_text(
            encoding="utf-8"
        )
    )
    approval = {
        "version": "production-expansion-r2-execution-approval-v1",
        "request_set_sha256": REQUEST_SET_SHA,
        "execution_unit_set_sha256": EXECUTION_UNIT_SET_SHA,
        "budget_proposal_sha256": FROZEN_FILE_SHA[
            "production_expansion_r2_budget_proposal.json"
        ],
        "approved_cumulative_hard_limit": budget["proposed_cumulative_hard_limit"],
        "approved_scope": "six frozen Stage2 requests only",
        "provider": "deepseek",
        "mock_fallback_ocr": [0, 0, 0],
    }
    _atomic(execution_root / "production_expansion_r2_execution_approval.json", approval)

    units = _load_units(plan_root / "production_expansion_r2_execution_units.jsonl")
    results: list[dict[str, Any]] = []
    aggregate_additional = {
        "billable_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    for unit in units:
        document_id = str(unit["document_id"])
        job_id = str(unit["job_id"])
        job_root = settings.literature_job_root / job_id
        raw_root = job_root / "raw_provider_responses_r2_wave1"
        raw_before = _raw_count(raw_root)
        document_budget = budget["per_document"][document_id]
        routed = settings.model_copy(
            update={
                "aquapu_allow_real_api": True,
                "llm_provider": "deepseek",
                "deepseek_routing_cache_dir": job_root / "cache",
                "deepseek_routing_usage_path": execution_root
                / f"{document_id}_routing_usage.csv",
                "deepseek_allow_model_fallback": False,
            }
        )
        client = DeepSeekClient(routed, MockLLMClient())
        raw = RawCapturingRoutedProvider(
            client,
            capture_root=raw_root,
            forbidden_secrets=(str(routed.deepseek_api_key or ""),),
        )
        guard = _ApprovedRequestGuard(
            raw,
            request_sha=str(unit["canonical_request_sha256"]),
            cache_key=str(unit["cache_key"]),
            structured_repair_reserve=int(
                document_budget["structured_repair_reserve"]
            ),
        )
        snapshots: list[dict[str, int]] = []
        budgeted = BudgetedRoutedProvider(
            guard,
            RealAPIBudget(
                max_billable_calls=int(document_budget["max_attempts"]),
                max_input_tokens=int(document_budget["additional_input_limit"]),
                max_output_tokens=int(document_budget["additional_output_limit"]),
            ),
            max_semantic_calls=(
                1 + int(document_budget["structured_repair_reserve"])
            ),
            max_transport_retry_attempts=int(
                document_budget["transport_retry_reserve"]
            ),
            preserve_max_output_tokens=True,
            on_snapshot=snapshots.append,
        )
        executor = RoutedExecutor(
            provider=budgeted,
            policy=load_routing_policy(routed),
            settings=routed,
            router=_ProductionProfileRouter(routed, ROUTING_PROFILES[document_id]),
        )
        result = Stage2PipelineService(routed, executor=executor).run(
            manifest_path=job_root / "source_manifest.csv",
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=True,
            allow_real_api=True,
            budget=budgeted.budget,
        )
        validation = validate_stage2_artifact_set(result.output_dir)
        snapshot = budgeted.snapshot()
        for key in aggregate_additional:
            aggregate_additional[key] += int(snapshot[key])
        cumulative = {
            key: int(BASELINE[key]) + int(aggregate_additional[key])
            for key in aggregate_additional
        }
        approved_hard = budget["proposed_cumulative_hard_limit"]
        if any(cumulative[key] > int(approved_hard[key]) for key in cumulative):
            raise RuntimeError("R2 aggregate hard limit exceeded")
        cache_path = job_root / "cache" / f"{unit['cache_key']}.json"
        formal_terminal = (
            "provider_completed"
            if cache_path.is_file()
            else "explicit_unresolved_output"
        )
        inactive_path: str | None = None
        if not validation.get("valid") and result.output_dir.exists():
            destination = (
                job_root
                / "inactive_stage_artifacts"
                / "stage2-r2-wave1-partial"
            )
            if destination.exists():
                raise RuntimeError(f"Inactive R2 destination already exists: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(result.output_dir, destination)
            inactive_path = destination.as_posix()
        results.append(
            {
                "execution_id": unit["execution_id"],
                "document_id": document_id,
                "request_sha256": unit["canonical_request_sha256"],
                "cache_key": unit["cache_key"],
                "formal_status": formal_terminal,
                "stage2_status": result.report.status,
                "stage2_validator": validation,
                "downstream_materialized_request": guard.blocked_downstream,
                "usage": snapshot,
                "raw_captures_added": _raw_count(raw_root) - raw_before,
                "structured_repair_attempts": guard.repair_attempts,
                "inactive_partial_artifact_dir": inactive_path,
                "errors": result.report.errors,
            }
        )
        _atomic(
            execution_root / f"{document_id}_execution_result.json",
            results[-1],
        )

    cumulative = {
        key: int(BASELINE[key]) + int(aggregate_additional[key])
        for key in aggregate_additional
    }
    report = {
        "version": "production-expansion-r2-execution-wave1-report-v1",
        "status": (
            "completed"
            if all(item["formal_status"] == "provider_completed" for item in results)
            else "completed_with_issues"
        ),
        "request_set_sha256": REQUEST_SET_SHA,
        "execution_unit_set_sha256": EXECUTION_UNIT_SET_SHA,
        "formal_units": len(results),
        "terminal_units": len(results),
        "aggregate_additional_usage": aggregate_additional,
        "cumulative_conservative_usage": cumulative,
        "approved_cumulative_hard_limit": budget["proposed_cumulative_hard_limit"],
        "results": results,
        "provider": "deepseek",
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "reasoning_content_used_as_answer": False,
        "run_lock_present": bool(list(settings.project_root.rglob("run.lock"))),
        "completed_at": datetime.now(UTC).isoformat(),
        "next_gate": "zero_call_materialize_next_stage2_wave",
    }
    report_path = execution_root / "production_expansion_r2_execution_report.json"
    _atomic(report_path, report)
    return {
        "report_path": report_path.as_posix(),
        "report_sha256": _sha(report_path),
        "status": report["status"],
        "aggregate_additional_usage": aggregate_additional,
        "cumulative_conservative_usage": cumulative,
        "unit_statuses": {
            item["document_id"]: item["formal_status"] for item in results
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
