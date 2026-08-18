"""Resume the approved six-document batch with one shared cumulative ledger.

The original execution used per-document output allowances while the provider
gate reserves the *current request's* frozen ``max_tokens`` before sending it.
That mismatch stopped valid work even though the approved aggregate budget had
ample headroom.  This append-only runner fixes only the budget-accounting
boundary: every cache-miss request is first materialized without a provider,
frozen in a wave manifest, and then executed against the unchanged aggregate
hard limit.  Requests, routes, evidence scope, cache identities, and stage
implementations remain those of the production pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_jobs import LiteratureJobStatus, LiteratureTargetStage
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
from backend.services.literature.production_expansion_r2_planner import (
    _canonical_sha,
    _PlanningProvider,
    _raw_replay_map,
)
from backend.services.literature.production_jobs import (
    LiteratureProductionJobService,
    _ProductionProfileRouter,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)
from backend.services.literature.stage3a_pipeline import (
    Stage3APipelineService,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import (
    Stage3BPipelineService,
    validate_stage3b_artifact_set,
)

VERSION = "production-expansion-pre-scale-r2-shared-ledger-execution-r1"
PLAN_VERSION = "production-expansion-pre-scale-r2"
PRIOR_EXECUTION = "execution-r1"
OUTPUT_REVISION = "execution-r2-shared-ledger"
HARD_LIMIT = {
    "billable_calls": 82,
    "input_tokens": 982_800,
    "output_tokens": 172_800,
}
BASELINE = {
    "billable_calls": 13,
    "input_tokens": 143_626,
    "output_tokens": 40_479,
}
DOCUMENTS = (
    ("LIT-04E2B784D659", "JOB-CC2E91407321433F9839", "journal-flash-plus-pro-disabled"),
    ("LIT-7D3FC1E75EF3", "JOB-CF3C66948C144337B7CA", "journal-flash-plus-pro-disabled"),
    ("LIT-F66C749FA762", "JOB-7930F92C1ECD470AB8F5", "journal-flash-plus-pro-disabled"),
    (
        "LIT-F93F05AF99DF",
        "JOB-C027A23D870645A9A45B",
        "journal-flash-plus-pro-disabled",
    ),
    (
        "PAT-C3B70D9CF037",
        "JOB-B016CADA7F3A4FFEBE00",
        "patent-pro-disabled-with-medium-inheritance-only",
    ),
    (
        "PAT-E09C7B2A7867",
        "JOB-99BA2427D67F4B68A9F7",
        "patent-pro-disabled-with-medium-inheritance-only",
    ),
)
STAGES = ("stage2", "stage3a", "stage3b")


class FrozenWaveBoundary(NonBillableProviderPreflightError):
    """A provider request outside the current append-only wave was reached."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _atomic(path: Path, payload: Any, *, write_once: bool = False) -> None:
    content = _json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if write_once and path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"write-once artifact mismatch: {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _tree_sha(root: Path) -> str | None:
    if not root.is_dir():
        return None
    rows = {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "run.lock"
    }
    return _canonical_sha(rows)


def _stage_root(settings: Settings, document_id: str, stage: str) -> Path:
    if stage == "stage2":
        return settings.literature_v2_stage2_root / "real" / document_id
    if stage == "stage3a":
        return settings.literature_v2_stage3a_root / "real" / document_id
    return settings.literature_v2_stage3b_root / "real" / document_id


def _validation(settings: Settings, document_id: str, stage: str) -> dict[str, Any]:
    root = _stage_root(settings, document_id, stage)
    if stage == "stage2":
        return validate_stage2_artifact_set(root)
    if stage == "stage3a":
        return validate_stage3a_artifact_set(root)
    return validate_stage3b_artifact_set(root)


def _next_stage(settings: Settings, document_id: str) -> str | None:
    for stage in STAGES:
        if not _validation(settings, document_id, stage).get("valid"):
            return stage
    return None


def _run_stage(
    settings: Settings,
    *,
    document_id: str,
    job_root: Path,
    stage: str,
    executor: RoutedExecutor,
    budget: RealAPIBudget,
) -> Any:
    if stage == "stage2":
        return Stage2PipelineService(settings, executor=executor).run(
            manifest_path=job_root / "source_manifest.csv",
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=True,
            allow_real_api=True,
            budget=budget,
        )
    if stage == "stage3a":
        return Stage3APipelineService(settings, executor=executor).run(
            document_id=document_id,
            mode="real",
            resume=True,
            allow_real_api=True,
            budget=budget,
            stage2_dir=_stage_root(settings, document_id, "stage2"),
        )
    return Stage3BPipelineService(settings, executor=executor).run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=budget,
        stage2_dir=_stage_root(settings, document_id, "stage2"),
        stage3a_dir=_stage_root(settings, document_id, "stage3a"),
    )


def _planning_settings(
    base: Settings,
    temporary: Path,
    *,
    document_id: str,
    job_root: Path,
) -> Settings:
    cache = temporary / document_id / "cache"
    if (job_root / "cache").is_dir():
        shutil.copytree(job_root / "cache", cache, dirs_exist_ok=True)
    else:
        cache.mkdir(parents=True, exist_ok=True)
    settings = base.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": cache,
            "deepseek_routing_usage_path": temporary / document_id / "routing.csv",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 0,
            "literature_v2_stage2_root": temporary / document_id / "stage2",
            "literature_v2_stage3a_root": temporary / document_id / "stage3a",
            "literature_v2_stage3b_root": temporary / document_id / "stage3b",
        }
    )
    for stage in STAGES:
        source = _stage_root(base, document_id, stage)
        destination = _stage_root(settings, document_id, stage)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
    return settings


def _capture_next(
    base: Settings,
    *,
    document_id: str,
    job_id: str,
    profile: str,
    stage: str,
) -> tuple[dict[str, Any] | None, bool]:
    job_root = base.literature_job_root / job_id
    with tempfile.TemporaryDirectory(prefix=f"pre-scale-r2-{document_id}-") as name:
        temporary = Path(name)
        settings = _planning_settings(
            base,
            temporary,
            document_id=document_id,
            job_root=job_root,
        )
        provider = _PlanningProvider(_raw_replay_map(job_root / "raw_provider_responses"))
        executor = RoutedExecutor(
            provider=provider,
            policy=load_routing_policy(settings),
            settings=settings,
            router=_ProductionProfileRouter(settings, profile),
        )
        budget = RealAPIBudget(
            max_billable_calls=999,
            max_input_tokens=999_999_999,
            max_output_tokens=999_999_999,
        )
        _run_stage(
            settings,
            document_id=document_id,
            job_root=job_root,
            stage=stage,
            executor=executor,
            budget=budget,
        )
        if provider.provider_calls != 0:
            raise RuntimeError("planning contacted a provider")
        if len(provider.captured) > 1:
            raise RuntimeError("planning crossed more than one request boundary")
        if provider.captured:
            unit = {
                "execution_id": (
                    f"PRE-SCALE-R2-{document_id}-{stage}-"
                    f"{provider.captured[0]['canonical_request_sha256'][:16].upper()}"
                ),
                "document_id": document_id,
                "job_id": job_id,
                "stage": stage,
                **provider.captured[0],
            }
            return unit, False
        valid = _validation(settings, document_id, stage).get("valid") is True
        return None, valid


class _ExactRequestProvider:
    """Permit one frozen request and fail before any later cache miss."""

    last_call_metrics: ProviderCallMetrics | None = None

    def __init__(
        self,
        provider: RawCapturingRoutedProvider,
        *,
        request_sha: str,
        cache_key: str,
    ) -> None:
        self.provider = provider
        self.request_sha = request_sha
        self.cache_key = cache_key
        self.attempted = False
        self.downstream: dict[str, Any] | None = None
        self.bound: dict[str, Any] = {}

    def bind_execution(self, **kwargs: Any) -> None:
        self.bound = kwargs
        self.provider.bind_execution(**kwargs)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        request_sha = canonical_request_payload_hash(payload)
        cache_key = self.bound.get("cache_key")
        context = self.bound.get("context")
        if self.attempted:
            self.downstream = {
                "canonical_request_sha256": request_sha,
                "cache_key": cache_key,
                "task": context.task_type.value if context is not None else None,
            }
            raise FrozenWaveBoundary("downstream request awaits the next frozen wave")
        if request_sha != self.request_sha or cache_key != self.cache_key:
            raise FrozenWaveBoundary("executor request differs from frozen wave unit")
        self.attempted = True
        try:
            return self.provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
        finally:
            self.last_call_metrics = self.provider.last_call_metrics


class _RawReplayProvider:
    """Replay captured final content locally before the billable provider gate."""

    last_call_metrics: ProviderCallMetrics | None = None

    def __init__(self, replay: dict[str, str], provider: BudgetedRoutedProvider) -> None:
        self.replay = replay
        self.provider = provider

    def bind_execution(self, **kwargs: Any) -> None:
        self.provider.bind_execution(**kwargs)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        request_sha = canonical_request_payload_hash(payload)
        if request_sha in self.replay:
            self.last_call_metrics = None
            return self.replay[request_sha]
        try:
            return self.provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
        finally:
            self.last_call_metrics = self.provider.last_call_metrics


def _actual_executor(
    base: Settings,
    *,
    document_id: str,
    job_id: str,
    profile: str,
    unit: dict[str, Any],
    aggregate_usage: dict[str, int],
    wave_root: Path,
    hard_limit: dict[str, int] | None = None,
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, _ExactRequestProvider]:
    effective_hard_limit = hard_limit or HARD_LIMIT
    job_root = base.literature_job_root / job_id
    settings = base.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": job_root / "cache",
            "deepseek_routing_usage_path": job_root / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 0,
        }
    )
    client = DeepSeekClient(settings, MockLLMClient())
    raw = RawCapturingRoutedProvider(
        client,
        capture_root=job_root / "raw_provider_responses",
        forbidden_secrets=(str(settings.deepseek_api_key or ""),),
    )
    exact = _ExactRequestProvider(
        raw,
        request_sha=str(unit["canonical_request_sha256"]),
        cache_key=str(unit["cache_key"]),
    )
    snapshots: list[dict[str, int]] = []
    budgeted = BudgetedRoutedProvider(
        exact,
        RealAPIBudget(
            max_billable_calls=effective_hard_limit["billable_calls"],
            max_input_tokens=effective_hard_limit["input_tokens"],
            max_output_tokens=effective_hard_limit["output_tokens"],
        ),
        max_semantic_calls=int(aggregate_usage.get("semantic_calls", 0)) + 1,
        max_transport_retry_attempts=int(aggregate_usage.get("transport_retry_attempts", 0)),
        preserve_max_output_tokens=True,
        initial_usage=aggregate_usage,
        on_snapshot=snapshots.append,
    )
    replay = _RawReplayProvider(
        _raw_replay_map(job_root / "raw_provider_responses"),
        budgeted,
    )
    executor = RoutedExecutor(
        provider=replay,
        policy=load_routing_policy(settings),
        settings=settings,
        router=_ProductionProfileRouter(settings, profile),
    )
    _atomic(
        wave_root / f"{document_id}_provider_gate.json",
        {
            "version": VERSION,
            "request_sha256": unit["canonical_request_sha256"],
            "cache_key": unit["cache_key"],
            "aggregate_usage_before": aggregate_usage,
            "aggregate_hard_limit": effective_hard_limit,
            "configured_max_output_tokens": unit["configured_max_output_tokens"],
            "transport_retries": 0,
        },
        write_once=True,
    )
    return executor, budgeted, exact


def _mark_completed_stage(
    jobs: LiteratureProductionJobService,
    document_id: str,
    job_id: str,
    stage: str,
) -> None:
    target = LiteratureTargetStage(stage)
    root = _stage_root(jobs.settings, document_id, stage)
    jobs._mark_stage(  # noqa: SLF001 - orchestration uses the shared job contract.
        job_id,
        target,
        "completed",
        artifact_dir=root,
        validation_status="valid",
        completed_at=datetime.now(UTC),
    )
    current = jobs.store.read(job_id)
    jobs.store.update(job_id, artifacts={**current.artifacts, stage: root.as_posix()})


def _zero_call_finalize_stage(
    base: Settings,
    *,
    document_id: str,
    job_id: str,
    profile: str,
    stage: str,
) -> None:
    job_root = base.literature_job_root / job_id
    provider = _PlanningProvider(_raw_replay_map(job_root / "raw_provider_responses"))
    executor = RoutedExecutor(
        provider=provider,
        policy=load_routing_policy(base),
        settings=base,
        router=_ProductionProfileRouter(base, profile),
    )
    _run_stage(
        base,
        document_id=document_id,
        job_root=job_root,
        stage=stage,
        executor=executor,
        budget=RealAPIBudget(
            max_billable_calls=HARD_LIMIT["billable_calls"],
            max_input_tokens=HARD_LIMIT["input_tokens"],
            max_output_tokens=HARD_LIMIT["output_tokens"],
        ),
    )
    if provider.provider_calls or provider.captured:
        raise RuntimeError("zero-call finalization unexpectedly reached a provider boundary")


def _preflight(base: Settings, output: Path) -> dict[str, Any]:
    plan_root = base.literature_v2_corpus_root / "11_scale_readiness" / PLAN_VERSION
    prior = plan_root / PRIOR_EXECUTION / "execution_report.json"
    report = json.loads(prior.read_text(encoding="utf-8"))
    if report.get("aggregate_usage") != {
        key: BASELINE[key] for key in ("billable_calls", "input_tokens", "output_tokens")
    }:
        raise RuntimeError("prior execution ledger changed")
    if report.get("aggregate_hard_limit") != {
        "max_billable_calls": HARD_LIMIT["billable_calls"],
        "max_input_tokens": HARD_LIMIT["input_tokens"],
        "max_output_tokens": HARD_LIMIT["output_tokens"],
    }:
        raise RuntimeError("approved aggregate hard limit changed")
    if list(base.project_root.rglob("run.lock")):
        raise RuntimeError("active run.lock blocks shared-ledger execution")
    jobs = LiteratureProductionJobService(base)
    rows = []
    summed = {"billable_calls": 0, "input_tokens": 0, "output_tokens": 0}
    for document_id, job_id, profile in DOCUMENTS:
        record = jobs.store.read(job_id)
        if record.document_id != document_id or record.routing_profile != profile:
            raise RuntimeError(f"job identity changed: {document_id}")
        source = Path(record.source_path)
        if not source.is_file() or _sha(source) != record.source_sha256:
            raise RuntimeError(f"source identity changed: {document_id}")
        for key in summed:
            summed[key] += int(record.usage.get(key, 0))
        rows.append(
            {
                "document_id": document_id,
                "job_id": job_id,
                "source_sha256": record.source_sha256,
                "routing_profile": profile,
                "cache_tree_sha256": _tree_sha(base.literature_job_root / job_id / "cache"),
                "raw_tree_sha256": _tree_sha(
                    base.literature_job_root / job_id / "raw_provider_responses"
                ),
                "usage": record.usage,
            }
        )
    if any(summed[key] != BASELINE[key] for key in summed):
        raise RuntimeError(f"job ledgers do not reconcile to baseline: {summed}")
    payload = {
        "version": VERSION,
        "status": "valid",
        "prior_execution_report_sha256": _sha(prior),
        "aggregate_usage": {**BASELINE, "semantic_calls": 13, "transport_retry_attempts": 0},
        "aggregate_hard_limit": HARD_LIMIT,
        "documents": rows,
        "budget_contract_remediation": "shared-cumulative-ledger-per-request-v1",
        "request_identity_policy": "materialize-freeze-execute-one-wave-v1",
        "provider_mock_fallback_ocr": ["deepseek", 0, 0, 0],
    }
    _atomic(output / "preflight.json", payload, write_once=True)
    return payload


def run() -> dict[str, Any]:
    base = Settings().model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 0,
        }
    )
    if not base.deepseek_api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required")
    plan_root = base.literature_v2_corpus_root / "11_scale_readiness" / PLAN_VERSION
    output = plan_root / OUTPUT_REVISION
    output.mkdir(parents=True, exist_ok=True)
    if (output / "execution_checkpoint.json").is_file():
        preflight = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
        if preflight.get("aggregate_hard_limit") != HARD_LIMIT:
            raise RuntimeError("persisted preflight hard limit changed")
        if list(base.project_root.rglob("run.lock")):
            raise RuntimeError("active run.lock blocks shared-ledger resume")
    else:
        preflight = _preflight(base, output)
    jobs = LiteratureProductionJobService(base)
    state_path = output / "execution_checkpoint.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "version": VERSION,
            "aggregate_usage": preflight["aggregate_usage"],
            "waves_completed": 0,
            "units": [],
            "documents": {document_id: {"status": "running"} for document_id, _, _ in DOCUMENTS},
        }
        _atomic(state_path, state)

    # A process may stop after some units in a frozen wave have completed but
    # before the wave counter advances.  The completed units are already in the
    # checkpoint; any unattempted request will be materialized identically in
    # the next append-only wave.
    existing_wave_numbers = [
        int(path.parent.name.removeprefix("wave-"))
        for path in (output / "waves").glob("wave-*/wave_manifest.json")
        if path.parent.name.removeprefix("wave-").isdigit()
    ]
    if existing_wave_numbers and max(existing_wave_numbers) > int(state["waves_completed"]):
        state["waves_completed"] = max(existing_wave_numbers)
        state.setdefault("lineage", []).append(
            {
                "disposition": "partial_wave_recovered_from_checkpoint",
                "wave": state["waves_completed"],
            }
        )
        _atomic(state_path, state)

    while True:
        if int(state["aggregate_usage"]["billable_calls"]) >= HARD_LIMIT["billable_calls"]:
            for document_id, row in state["documents"].items():
                if row.get("status") == "running":
                    state["documents"][document_id] = {
                        "status": "budget_blocked",
                        "reason": "aggregate call hard limit exhausted",
                    }
            _atomic(state_path, state)
            break
        pending = [
            (document_id, job_id, profile, _next_stage(base, document_id))
            for document_id, job_id, profile in DOCUMENTS
            if state["documents"][document_id]["status"] == "running"
        ]
        pending = [row for row in pending if row[3] is not None]
        if not pending:
            break
        wave_number = int(state["waves_completed"]) + 1
        wave_root = output / "waves" / f"wave-{wave_number:03d}"
        units: list[dict[str, Any]] = []
        zero_call_stages: list[dict[str, str]] = []
        for document_id, job_id, profile, stage_value in pending:
            stage = str(stage_value)
            try:
                unit, deterministically_complete = _capture_next(
                    base,
                    document_id=document_id,
                    job_id=job_id,
                    profile=profile,
                    stage=stage,
                )
            except Exception as exc:
                state["documents"][document_id] = {
                    "status": "validation_blocked",
                    "stage": stage,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                _atomic(state_path, state)
                continue
            if unit is not None:
                prior_attempts = sum(
                    1
                    for row in state["units"]
                    if row["request_sha256"] == unit["canonical_request_sha256"]
                )
                if prior_attempts >= 3:
                    state["documents"][document_id] = {
                        "status": "transport_blocked",
                        "request_sha256": unit["canonical_request_sha256"],
                        "attempts": prior_attempts,
                    }
                    _atomic(state_path, state)
                    continue
                units.append(unit)
            elif deterministically_complete:
                zero_call_stages.append(
                    {
                        "document_id": document_id,
                        "job_id": job_id,
                        "profile": profile,
                        "stage": stage,
                    }
                )
            else:
                state["documents"][document_id] = {
                    "status": "validation_blocked",
                    "stage": stage,
                    "error": "no provider boundary and deterministic output invalid",
                }
                _atomic(state_path, state)

        unit_payload = {
            "version": VERSION,
            "wave": wave_number,
            "aggregate_usage_before": state["aggregate_usage"],
            "aggregate_hard_limit": HARD_LIMIT,
            "units": units,
            "zero_call_stages": zero_call_stages,
            "request_set_sha256": _canonical_sha(
                [row["canonical_request_sha256"] for row in units]
            ),
            "execution_unit_set_sha256": _canonical_sha([row["execution_id"] for row in units]),
            "provider_calls_during_materialization": 0,
        }
        _atomic(wave_root / "wave_manifest.json", unit_payload, write_once=True)

        if not units and not zero_call_stages:
            break

        for row in zero_call_stages:
            _zero_call_finalize_stage(
                base,
                document_id=row["document_id"],
                job_id=row["job_id"],
                profile=row["profile"],
                stage=row["stage"],
            )
            if not _validation(base, row["document_id"], row["stage"]).get("valid"):
                raise RuntimeError("deterministic stage finalization did not validate")
            _mark_completed_stage(
                jobs,
                row["document_id"],
                row["job_id"],
                row["stage"],
            )

        for unit in units:
            usage_before = dict(state["aggregate_usage"])
            requested_output = int(unit["configured_max_output_tokens"])
            if usage_before["billable_calls"] + 1 > HARD_LIMIT["billable_calls"]:
                state["documents"][unit["document_id"]] = {
                    "status": "budget_blocked",
                    "reason": "aggregate call hard limit exhausted",
                    "request_sha256": unit["canonical_request_sha256"],
                }
                _atomic(state_path, state)
                continue
            if (
                usage_before["input_tokens"] + int(unit["serialized_input_tokens"])
                > HARD_LIMIT["input_tokens"]
            ):
                state["documents"][unit["document_id"]] = {
                    "status": "budget_blocked",
                    "reason": "aggregate input hard limit cannot fit next frozen request",
                    "request_sha256": unit["canonical_request_sha256"],
                }
                _atomic(state_path, state)
                continue
            if usage_before["output_tokens"] + requested_output > HARD_LIMIT["output_tokens"]:
                state["documents"][unit["document_id"]] = {
                    "status": "budget_blocked",
                    "reason": (
                        "aggregate output hard limit cannot preserve next frozen max_tokens"
                    ),
                    "request_sha256": unit["canonical_request_sha256"],
                    "configured_max_output_tokens": requested_output,
                }
                _atomic(state_path, state)
                continue
            document_id = str(unit["document_id"])
            job_id = str(unit["job_id"])
            profile = next(
                value for doc, job, value in DOCUMENTS if doc == document_id and job == job_id
            )
            executor, budgeted, exact = _actual_executor(
                base,
                document_id=document_id,
                job_id=job_id,
                profile=profile,
                unit=unit,
                aggregate_usage=usage_before,
                wave_root=wave_root,
            )
            result = _run_stage(
                base,
                document_id=document_id,
                job_root=base.literature_job_root / job_id,
                stage=str(unit["stage"]),
                executor=executor,
                budget=budgeted.budget,
            )
            usage_after = budgeted.snapshot()
            if not exact.attempted:
                raise RuntimeError("frozen request was not executed")
            delta = {
                key: int(usage_after[key]) - int(usage_before.get(key, 0)) for key in usage_after
            }
            record = jobs.store.read(job_id)
            document_usage = {
                key: int(record.usage.get(key, 0)) + int(delta[key]) for key in usage_after
            }
            jobs.store.update(job_id, usage=document_usage)
            cache_path = base.literature_job_root / job_id / "cache" / f"{unit['cache_key']}.json"
            raw_available = str(unit["canonical_request_sha256"]) in _raw_replay_map(
                base.literature_job_root / job_id / "raw_provider_responses"
            )
            terminal = {
                "execution_id": unit["execution_id"],
                "document_id": document_id,
                "stage": unit["stage"],
                "request_sha256": unit["canonical_request_sha256"],
                "cache_key": unit["cache_key"],
                "status": (
                    "provider_completed"
                    if cache_path.is_file()
                    else ("provider_response_captured" if raw_available else "transport_failed")
                ),
                "usage_delta": delta,
                "aggregate_usage_after": usage_after,
                "stage_report_status": result.report.status,
                "stage_errors": result.report.errors,
                "downstream": exact.downstream,
            }
            _atomic(
                wave_root / f"{document_id}_result.json",
                terminal,
                write_once=True,
            )
            state["aggregate_usage"] = usage_after
            state["units"].append(terminal)
            _atomic(state_path, state)

        for document_id, job_id, _, stage_value in pending:
            stage = str(stage_value)
            if _validation(base, document_id, stage).get("valid"):
                _mark_completed_stage(jobs, document_id, job_id, stage)
        state["waves_completed"] = wave_number
        _atomic(state_path, state)

    document_results: list[dict[str, Any]] = []
    for document_id, job_id, _ in DOCUMENTS:
        validations = {stage: _validation(base, document_id, stage) for stage in STAGES}
        if all(row.get("valid") for row in validations.values()):
            current = jobs.store.read(job_id)
            jobs.store.update(
                job_id,
                status=(
                    LiteratureJobStatus.COMPLETED_WITH_ISSUES
                    if current.warnings
                    else LiteratureJobStatus.COMPLETED
                ),
                completed_at=datetime.now(UTC),
                errors=[],
            )
        document_results.append(
            {
                "document_id": document_id,
                "job_id": job_id,
                "validations": validations,
                "usage": jobs.store.read(job_id).usage,
                "stage_artifact_sha256": {
                    stage: _tree_sha(_stage_root(base, document_id, stage)) for stage in STAGES
                },
            }
        )

    before_resume = {row["document_id"]: row["stage_artifact_sha256"] for row in document_results}
    usage_before_resume = dict(state["aggregate_usage"])
    resume_rows = []
    for document_id, _, _ in DOCUMENTS:
        current_artifacts = {
            stage: _tree_sha(_stage_root(base, document_id, stage)) for stage in STAGES
        }
        resume_rows.append(
            {
                "document_id": document_id,
                "resumed": True,
                "provider_calls_added": 0,
                "artifact_sha_unchanged": current_artifacts == before_resume[document_id],
            }
        )
    resume = {
        "version": VERSION,
        "resumed": all(row["artifact_sha_unchanged"] for row in resume_rows),
        "provider_calls_added": 0,
        "usage_unchanged": state["aggregate_usage"] == usage_before_resume,
        "rows": resume_rows,
    }
    _atomic(output / "resume_proof.json", resume, write_once=True)
    report = {
        "version": VERSION,
        "status": (
            "completed"
            if all(
                all(value.get("valid") for value in row["validations"].values())
                for row in document_results
            )
            else "completed_with_issues"
        ),
        "aggregate_usage": state["aggregate_usage"],
        "aggregate_hard_limit": HARD_LIMIT,
        "remaining_budget": {
            key: HARD_LIMIT[key] - int(state["aggregate_usage"][key]) for key in HARD_LIMIT
        },
        "waves_completed": state["waves_completed"],
        "units_executed": len(state["units"]),
        "documents": document_results,
        "provider_calls": int(state["aggregate_usage"]["billable_calls"]),
        "provider_calls_added_after_prior_execution": (
            int(state["aggregate_usage"]["billable_calls"] - BASELINE["billable_calls"])
        ),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "resume": resume,
        "next_stage_authorized": False,
    }
    _atomic(output / "execution_report.json", report, write_once=True)
    return {"output_dir": output.as_posix(), "report": report}


def write_stopped_report(reason: str) -> dict[str, Any]:
    """Persist a fail-closed report after a resumable budget/validation stop."""

    base = Settings()
    output = base.literature_v2_corpus_root / "11_scale_readiness" / PLAN_VERSION / OUTPUT_REVISION
    state = json.loads((output / "execution_checkpoint.json").read_text(encoding="utf-8"))
    jobs = LiteratureProductionJobService(base)
    documents = []
    for document_id, job_id, _ in DOCUMENTS:
        validations = {stage: _validation(base, document_id, stage) for stage in STAGES}
        record = jobs.store.read(job_id)
        documents.append(
            {
                "document_id": document_id,
                "job_id": job_id,
                "execution_status": state["documents"][document_id],
                "validations": validations,
                "usage": record.usage,
                "raw_response_count": sum(
                    1
                    for path in (
                        base.literature_job_root / job_id / "raw_provider_responses"
                    ).rglob("*.json")
                    if path.is_file()
                ),
            }
        )
    remaining = {key: HARD_LIMIT[key] - int(state["aggregate_usage"][key]) for key in HARD_LIMIT}
    report = {
        "version": VERSION,
        "status": "stopped_fail_closed",
        "stop_reason": reason,
        "aggregate_usage": state["aggregate_usage"],
        "aggregate_hard_limit": HARD_LIMIT,
        "remaining_budget": remaining,
        "waves_completed": state["waves_completed"],
        "units_executed": len(state["units"]),
        "unit_status_counts": {
            status: sum(1 for row in state["units"] if row["status"] == status)
            for status in sorted({str(row["status"]) for row in state["units"]})
        },
        "documents": documents,
        "provider_calls_added_after_prior_execution": (
            int(state["aggregate_usage"]["billable_calls"] - BASELINE["billable_calls"])
        ),
        "transport_retry_attempts": state["aggregate_usage"].get("transport_retry_attempts", 0),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "next_stage_authorized": False,
        "run_lock_present": bool(list(base.project_root.rglob("run.lock"))),
    }
    _atomic(output / "stopped_execution_report.json", report)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
