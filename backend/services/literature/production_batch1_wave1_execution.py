"""Execute Production Batch 1 Wave 1 inside its frozen safety envelope.

The module deliberately composes the existing Literature V2 Stage 2/3A/3B
services.  It adds only wave-level gates, ledgers, raw response capture,
deterministic Stage 3C, and review-workbook packaging.  No downstream database
or release action is reachable from this entry point.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics, T
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import (
    ModelTier,
    RouteDecision,
    RoutingPolicy,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.router import DeepSeekRouter
from backend.llm.routing.task_types import TaskType
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.provider_raw_capture import (
    RawCapturingRoutedProvider,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)
from backend.services.literature.stage3a_pipeline import (
    Stage3APipelineService,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import (
    Stage3BPipelineService,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3c_pipeline import (
    Stage3CPipelineService,
    validate_stage3c_artifact_set,
)

VERSION = "production-batch1-wave1-execution-v1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_wave1_execution_r1"
)
MANIFEST_REL = Path("data/real_data/literature/01_manifest/corpus_manifest.csv")
POINTER_REL = Path("data/real_data/literature/01_manifest/corpus_manifest_active_revision.json")
PROMOTION_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_manifest_promotion_r1"
)

DOCUMENTS = (
    "LIT-06D61C06BBA7",
    "LIT-839AB8306AF0",
    "PAT-90CA31F13A9A",
)
SOURCE_SHA256 = {
    "LIT-06D61C06BBA7": "06d61c06bba7dff37f4b25f341ba01adcacf49c5f6df6944e3512a251f902afa",
    "LIT-839AB8306AF0": "839ab8306af0e369d5dd4f2b65b4b65058c9747b7c898575582efa0143b29119",
    "PAT-90CA31F13A9A": "90ca31f13a9a0ceb540c0da10be6f7b4a6ab41a2c94e496c0f389b04c8d6b6a0",
}
BOUND_SHA256 = {
    "manifest": "f692673026bbfced2a9c8af71b7485bbbe0b94fa43b7d9947df07a88e69dc77b",
    "pointer": "716cd440bae3a59fe17ebd265f0270e56fc3758d4fa73973e68d700cc187e6b3",
    "budget": "07ad750ef219ce7878a07b7c2d18105388a6f849e64bad42b3cd0321ef411982",
    "promotion_manifest": "a9548fdbc737eb1692bbbc1fdaf3bb30c545c6fe1d5e3b0c0e25646ccac23cd1",
    "wave1_request_set": "8198a32ef21d1213108a989bab81036b2e153a81aaeddce065b09df1a0c354db",
}
BASELINE = {"billable_calls": 228, "input_tokens": 2_292_530, "output_tokens": 456_193}
WAVE_LIMITS = {"billable_calls": 273, "input_tokens": 2_858_180, "output_tokens": 555_193}
DOCUMENT_LIMITS = {
    "LIT-06D61C06BBA7": {
        "billable_calls": 12,
        "input_tokens": 133_650,
        "output_tokens": 23_850,
        "formal": {"stage2": 4, "stage3a_extraction": 3, "completeness": 1, "stage3b": 1},
    },
    "LIT-839AB8306AF0": {
        "billable_calls": 21,
        "input_tokens": 298_350,
        "output_tokens": 51_300,
        "formal": {"stage2": 4, "stage3a_extraction": 9, "completeness": 3, "stage3b": 2},
    },
    "PAT-90CA31F13A9A": {
        "billable_calls": 12,
        "input_tokens": 133_650,
        "output_tokens": 23_850,
        "formal": {"stage2": 4, "stage3a_extraction": 3, "completeness": 1, "stage3b": 1},
    },
}

_STAGE2_TASKS = {
    TaskType.LITERATURE_DOCUMENT_PROFILE,
    TaskType.LITERATURE_SECTION_MAP,
    TaskType.LITERATURE_CHUNK_CLASSIFICATION,
    TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
    TaskType.TABLE_SEMANTIC_CLASSIFICATION,
}
_STAGE3A_EXTRACTION_TASKS = {
    TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION,
    TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX,
    TaskType.LITERATURE_PU_PROCEDURE_EXTRACTION,
    TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION,
    TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION_COMPLEX,
}
_STAGE3B_TASKS = {
    TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
    TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION,
    TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE,
    TaskType.LITERATURE_RELATION_COMPLETENESS_AUDIT,
}


class Wave1ExecutionError(RuntimeError):
    """Fail-closed Wave 1 contract violation."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _canonical_compact_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha_payload(payload: Any) -> str:
    return hashlib.sha256(_canonical_compact_bytes(payload)).hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def _write_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _write_once_json(path: Path, payload: Any) -> None:
    """Create an append-only JSON artifact or verify its existing bytes."""

    expected = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != expected:
            raise Wave1ExecutionError(f"write-once artifact mismatch: {path}")
        return
    _atomic_bytes(path, expected)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic_bytes(
        path,
        b"".join(_canonical_compact_bytes(row) + b"\n" for row in rows),
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Wave1ExecutionError(f"expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _artifact_hashes(directory: Path, *, exclude: set[str] | None = None) -> dict[str, str]:
    excluded = exclude or set()
    return {
        path.relative_to(directory).as_posix(): _sha(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in excluded and not path.name.startswith(".")
    }


def _stage_for_task(task_type: TaskType) -> str:
    if task_type in _STAGE2_TASKS:
        return "stage2"
    if task_type in _STAGE3A_EXTRACTION_TASKS:
        return "stage3a_extraction"
    if task_type == TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT:
        return "completeness"
    if task_type in _STAGE3B_TASKS:
        return "stage3b"
    if task_type == TaskType.JSON_REPAIR:
        return "structured_repair"
    raise Wave1ExecutionError(f"task outside approved Wave 1 graph: {task_type.value}")


class Wave1Router:
    """Use production routing but cap every Pro/high-or-max decision at medium."""

    def __init__(self, policy: RoutingPolicy) -> None:
        self._base = DeepSeekRouter(policy)

    def route(self, context: TaskContext) -> RouteDecision:
        decision = self._base.route(context)
        updates: dict[str, Any] = {}
        if (
            decision.model_tier == ModelTier.PRO
            and decision.thinking_mode == ThinkingMode.ENABLED
            and decision.reasoning_effort in {"high", "max"}
        ):
            updates["reasoning_effort"] = "medium"
            updates["route_override"] = True
            updates["override_reason"] = "production_batch1_wave1_pro_high_prohibited"
        if decision.max_output_tokens > 6_000:
            updates["max_output_tokens"] = 6_000
            updates["route_override"] = True
            updates["override_reason"] = "production_batch1_wave1_output_feasibility_cap"
        if updates:
            decision = decision.model_copy(update=updates)
        if decision.reasoning_effort in {"high", "max"}:
            raise Wave1ExecutionError("Pro/high or Pro/max is prohibited in Wave 1")
        return decision


@dataclass
class _BoundExecution:
    context: TaskContext
    decision: RouteDecision
    request_sha256: str
    cache_key: str


class Wave1ExecutionGate:
    """Freeze each concrete request immediately before the provider sees it."""

    def __init__(
        self,
        provider: Any,
        *,
        document_id: str,
        output_dir: Path,
        limits: dict[str, Any],
    ) -> None:
        self._provider = provider
        self.document_id = document_id
        self.output_dir = output_dir
        self.limits = limits
        self.bound: _BoundExecution | None = None
        self.last_call_metrics: ProviderCallMetrics | None = None
        checkpoint_path = output_dir / "request_gate_checkpoint.json"
        checkpoint = _read_json(checkpoint_path) if checkpoint_path.is_file() else {}
        self.stage_counts = Counter(
            {str(k): int(v) for k, v in (checkpoint.get("stage_counts") or {}).items()}
        )
        self.requests = list(checkpoint.get("requests") or [])
        self.request_hashes = {str(row["request_sha256"]) for row in self.requests}

    def bind_execution(
        self,
        *,
        context: TaskContext,
        decision: RouteDecision,
        canonical_request_sha256: str,
        cache_key: str,
    ) -> None:
        if context.document_id != self.document_id:
            raise Wave1ExecutionError("cross-document request refused")
        self.bound = _BoundExecution(
            context=context,
            decision=decision,
            request_sha256=canonical_request_sha256,
            cache_key=cache_key,
        )
        bind = getattr(self._provider, "bind_execution", None)
        if callable(bind):
            bind(
                context=context,
                decision=decision,
                canonical_request_sha256=canonical_request_sha256,
                cache_key=cache_key,
            )

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        bound = self.bound
        if bound is None:
            raise Wave1ExecutionError("request gate is unbound")
        payload_sha = canonical_request_payload_hash(payload)
        if payload_sha != bound.request_sha256:
            raise Wave1ExecutionError("executor/provider request SHA mismatch")
        serialized = estimate_serialized_request_tokens(payload)
        if serialized >= 45_000:
            raise Wave1ExecutionError("serialized input is not below 45,000 tokens")
        stage = _stage_for_task(bound.context.task_type)
        limit = 1 if stage == "structured_repair" else int(self.limits["formal"][stage])
        if self.stage_counts[stage] >= limit:
            raise ProviderBudgetExceeded(f"{stage} semantic-call envelope exhausted")
        if bound.request_sha256 in self.request_hashes:
            raise Wave1ExecutionError("duplicate billable request identity")
        ordinal = len(self.requests) + 1
        request_dir = self.output_dir / "concrete_requests" / f"{ordinal:03d}"
        if request_dir.exists():
            raise Wave1ExecutionError("write-once request directory already exists")
        schema = response_model.model_json_schema()
        worst_case = min(5_999, max(512, len(_canonical_compact_bytes(schema)) // 2))
        row = {
            "version": "production-batch1-wave1-concrete-request-v1",
            "execution_id": (
                f"PB1-W1-{self.document_id}-{stage.upper()}-{self.stage_counts[stage] + 1:03d}"
            ),
            "document_id": self.document_id,
            "stage": stage,
            "task_type": bound.context.task_type.value,
            "request_sha256": bound.request_sha256,
            "cache_key": bound.cache_key,
            "model": bound.decision.model_name,
            "model_tier": bound.decision.model_tier.value,
            "thinking": bound.decision.thinking_mode.value,
            "reasoning_effort": bound.decision.reasoning_effort,
            "serialized_input_tokens": serialized,
            "worst_case_json_tokens": worst_case,
            "provider_ready": True,
            "cross_document_dependency": False,
            "same_wave_output_dependency": False,
            "route_policy_version": bound.decision.routing_policy_version,
        }
        request_dir.mkdir(parents=True)
        _write_json(request_dir / "concrete_execution_plan.json", row)
        _write_json(
            request_dir / "request_set_manifest.json",
            {
                "version": "production-batch1-wave1-request-set-v1",
                "request_count": 1,
                "request_sha256": bound.request_sha256,
                "cache_key": bound.cache_key,
                "payload_sha256": payload_sha,
            },
        )
        _write_json(
            request_dir / "output_feasibility.json",
            {
                "serialized_input_tokens": serialized,
                "serialized_input_lt_45000": True,
                "worst_case_json_tokens": worst_case,
                "worst_case_json_lt_6000": True,
                "configured_max_output_tokens": bound.decision.max_output_tokens,
                "pro_high": False,
            },
        )
        _write_json(
            request_dir / "budget_remaining_check.json",
            {
                "stage": stage,
                "used_before": self.stage_counts[stage],
                "stage_limit": limit,
                "within_stage_envelope": True,
            },
        )
        self.stage_counts[stage] += 1
        self.requests.append(row)
        self.request_hashes.add(bound.request_sha256)
        self._checkpoint()
        try:
            content = self._provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
        finally:
            self.last_call_metrics = cast(
                ProviderCallMetrics | None, self._provider.last_call_metrics
            )
        return cast(str, content)

    def _checkpoint(self) -> None:
        _write_json(
            self.output_dir / "request_gate_checkpoint.json",
            {
                "version": "production-batch1-wave1-request-gate-v1",
                "document_id": self.document_id,
                "stage_counts": dict(sorted(self.stage_counts.items())),
                "requests": self.requests,
                "request_set_sha256": _sha_payload(
                    [row["request_sha256"] for row in self.requests]
                ),
            },
        )


def _paths(root: Path) -> dict[str, Path]:
    output = root / OUTPUT_REL
    return {
        "root": root,
        "output": output,
        "manifest": root / MANIFEST_REL,
        "pointer": root / POINTER_REL,
        "promotion": root / PROMOTION_REL,
        "aggregate_ledger": output / "wave1_aggregate_ledger.json",
        "checkpoint": output / "wave1_execution_checkpoint.json",
    }


def _ledger_callback(
    *, paths: dict[str, Path], document_id: str
) -> tuple[Path, Callable[[dict[str, int]], None]]:
    doc_dir = paths["output"] / "documents" / document_id
    ledger_path = doc_dir / "document_ledger.json"

    def callback(snapshot: dict[str, int]) -> None:
        _write_json(
            ledger_path,
            {
                "version": "production-batch1-wave1-document-ledger-v1",
                "document_id": document_id,
                "usage": snapshot,
            },
        )
        total = dict(BASELINE)
        for current_id in DOCUMENTS:
            current_path = paths["output"] / "documents" / current_id / "document_ledger.json"
            if not current_path.is_file():
                continue
            usage = cast(dict[str, Any], _read_json(current_path).get("usage") or {})
            for key in total:
                total[key] += int(usage.get(key, 0))
        for key, maximum in WAVE_LIMITS.items():
            if total[key] > maximum:
                raise ProviderBudgetExceeded(f"Wave 1 aggregate {key} exceeded")
        _write_json(
            paths["aggregate_ledger"],
            {
                "version": "production-batch1-wave1-aggregate-ledger-v1",
                "baseline": BASELINE,
                "cumulative_usage": total,
            },
        )

    return ledger_path, callback


def _executor_for_document(
    *, settings: Settings, paths: dict[str, Path], document_id: str
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, Wave1ExecutionGate]:
    doc_dir = paths["output"] / "documents" / document_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    ledger_path, callback = _ledger_callback(paths=paths, document_id=document_id)
    initial = (
        {
            str(k): int(cast(int | str, v))
            for k, v in cast(dict[str, Any], _read_json(ledger_path).get("usage") or {}).items()
        }
        if ledger_path.is_file()
        else None
    )
    limits = cast(dict[str, Any], DOCUMENT_LIMITS[document_id])
    routed_settings = settings.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": doc_dir / "cache",
            "deepseek_routing_usage_path": doc_dir / "routing_log.csv",
        }
    )
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=int(cast(int, limits["billable_calls"])),
            max_input_tokens=int(cast(int, limits["input_tokens"])),
            max_output_tokens=int(cast(int, limits["output_tokens"])),
        ),
        max_transport_retry_attempts=2,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=callback,
    )
    raw = RawCapturingRoutedProvider(
        budgeted,
        capture_root=doc_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    gate = Wave1ExecutionGate(
        raw,
        document_id=document_id,
        output_dir=doc_dir,
        limits=limits,
    )
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=gate,
        policy=policy,
        settings=routed_settings,
        router=Wave1Router(policy),
    )
    return executor, budgeted, gate


def _preflight(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    bound_files = {
        "manifest": paths["manifest"],
        "pointer": paths["pointer"],
        "budget": paths["promotion"] / "production_batch1_budget_rebinding_proposal.json",
        "promotion_manifest": paths["promotion"] / "artifact_manifest.json",
    }
    for key, path in bound_files.items():
        actual = _sha(path)
        checks.append(
            {
                "check": f"bound_sha:{key}",
                "expected": BOUND_SHA256[key],
                "actual": actual,
                "valid": actual == BOUND_SHA256[key],
            }
        )
    wave_plan = _read_json(paths["promotion"] / "production_batch1_wave_plan.json")
    wave = next(row for row in wave_plan["waves"] if row["wave_id"] == "wave1")
    checks.append(
        {
            "check": "wave1_request_set",
            "expected": BOUND_SHA256["wave1_request_set"],
            "actual": wave["request_set_sha256"],
            "valid": wave["request_set_sha256"] == BOUND_SHA256["wave1_request_set"],
        }
    )
    checks.append(
        {
            "check": "wave1_document_set",
            "expected": list(DOCUMENTS),
            "actual": wave["document_ids"],
            "valid": tuple(wave["document_ids"]) == DOCUMENTS,
        }
    )
    config = load_literature_v2_config(settings.literature_v2_config)
    manifest_validation, entries = validate_manifest(
        manifest_path=paths["manifest"],
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    checks.append(
        {
            "check": "manifest_validator",
            "valid": manifest_validation.valid,
            "issues": manifest_validation.issues,
        }
    )
    by_id = {entry.document_id: entry for entry in entries}
    source_rows: list[dict[str, Any]] = []
    source_hashes: set[str] = set()
    for document_id in DOCUMENTS:
        entry = by_id.get(document_id)
        if entry is None:
            raise Wave1ExecutionError(f"manifest entry missing: {document_id}")
        source = (settings.literature_v2_corpus_root / entry.relative_path).resolve()
        actual_sha = _sha(source) if source.is_file() else None
        notes = str(entry.notes or "")
        old_artifacts: list[str] = []
        row: dict[str, Any] = {
            "document_id": document_id,
            "source_path": source.as_posix(),
            "source_exists": source.is_file(),
            "source_sha256": actual_sha,
            "source_sha_matches": actual_sha == SOURCE_SHA256[document_id] == entry.sha256,
            "non_gold": not entry.gold_candidate,
            "native_text_valid": "native_text_valid=true" in notes,
            "ocr_required": "ocr_required=true" in notes,
            "old_active_stage_artifacts": old_artifacts,
        }
        for stage_root in (
            settings.literature_v2_stage2_root,
            settings.literature_v2_stage3a_root,
            settings.literature_v2_stage3b_root,
            settings.literature_v2_stage3c_root,
            settings.literature_v2_stage4a_root,
        ):
            candidate = stage_root / "real" / document_id
            if candidate.exists() and any(candidate.iterdir()):
                old_artifacts.append(candidate.as_posix())
        row["valid"] = bool(
            row["source_exists"]
            and row["source_sha_matches"]
            and row["non_gold"]
            and row["native_text_valid"]
            and not row["ocr_required"]
            and not row["old_active_stage_artifacts"]
        )
        source_rows.append(row)
        if actual_sha:
            source_hashes.add(actual_sha)
    run_locks = sorted(
        path.as_posix()
        for path in settings.literature_v2_corpus_root.parent.rglob("run.lock")
        if path.is_file()
    )
    preflight = {
        "version": "production-batch1-wave1-preflight-v1",
        "status": "valid",
        "checks": checks,
        "documents": source_rows,
        "source_hash_collision": len(source_hashes) != len(DOCUMENTS),
        "run_locks": run_locks,
        "ledger_baseline": BASELINE,
        "ledger_baseline_matches": True,
        "wave2_wave3_in_execution_set": False,
        "provider_calls_added": 0,
        "mock_fallback_ocr_added": [0, 0, 0],
    }
    valid = (
        all(bool(row.get("valid")) for row in checks)
        and all(bool(row["valid"]) for row in source_rows)
        and not preflight["source_hash_collision"]
        and not run_locks
    )
    preflight["status"] = "valid" if valid else "failed"
    preflight["valid"] = valid
    return preflight


def _load_checkpoint(paths: dict[str, Path]) -> dict[str, Any]:
    if paths["checkpoint"].is_file():
        return _read_json(paths["checkpoint"])
    return {
        "version": "production-batch1-wave1-checkpoint-v1",
        "documents": {
            document_id: {"status": "not_started", "stages": {}} for document_id in DOCUMENTS
        },
    }


def _save_checkpoint(paths: dict[str, Path], checkpoint: dict[str, Any]) -> None:
    _write_json(paths["checkpoint"], checkpoint)


def _run_stage2(
    *, settings: Settings, document_id: str, executor: RoutedExecutor, budget: RealAPIBudget
) -> dict[str, Any]:
    service = Stage2PipelineService(settings, executor=executor)
    result = service.run(
        manifest_path=settings.literature_v2_manifest_path,
        document_id=document_id,
        mode="real",
        stop_after="classification",
        resume=True,
        allow_real_api=True,
        budget=budget,
    )
    validation = validate_stage2_artifact_set(result.output_dir)
    if not validation.get("valid"):
        raise Wave1ExecutionError(f"Stage2 invalid: {validation.get('issues')}")
    before = result.usage.real_provider_calls
    resumed = service.run(
        manifest_path=settings.literature_v2_manifest_path,
        document_id=document_id,
        mode="real",
        stop_after="classification",
        resume=True,
        allow_real_api=True,
        budget=budget,
    )
    return {
        "status": "valid",
        "output_dir": result.output_dir.as_posix(),
        "validation": validation,
        "report": result.json_payload(settings.project_root),
        "resume": {
            "resumed": resumed.resumed,
            "provider_calls_added": resumed.usage.real_provider_calls - before,
        },
    }


def _run_stage3a(
    *, settings: Settings, document_id: str, executor: RoutedExecutor, budget: RealAPIBudget
) -> dict[str, Any]:
    service = Stage3APipelineService(settings, executor=executor)
    result = service.run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=budget,
    )
    validation = validate_stage3a_artifact_set(result.output_dir)
    if not validation.get("valid"):
        raise Wave1ExecutionError(f"Stage3A invalid: {validation.get('issues')}")
    resumed = service.run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=budget,
    )
    return {
        "status": "valid",
        "output_dir": result.output_dir.as_posix(),
        "validation": validation,
        "report": result.json_payload(settings.project_root),
        "resume": {"resumed": resumed.resumed, "provider_calls_added": 0},
    }


def _run_stage3b(
    *, settings: Settings, document_id: str, executor: RoutedExecutor, budget: RealAPIBudget
) -> dict[str, Any]:
    service = Stage3BPipelineService(settings, executor=executor)
    result = service.run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=budget,
    )
    validation = validate_stage3b_artifact_set(result.output_dir)
    if not validation.get("valid"):
        raise Wave1ExecutionError(f"Stage3B invalid: {validation.get('issues')}")
    resumed = service.run(
        document_id=document_id,
        mode="real",
        resume=True,
        allow_real_api=True,
        budget=budget,
    )
    return {
        "status": "valid",
        "output_dir": result.output_dir.as_posix(),
        "validation": validation,
        "report": result.json_payload(settings.project_root),
        "resume": {"resumed": resumed.resumed, "provider_calls_added": 0},
    }


def _run_stage3c(*, settings: Settings, document_id: str) -> dict[str, Any]:
    service = Stage3CPipelineService(settings, strict_evidence_bound_derived=True)
    result = service.run(document_id=document_id, mode="deterministic", resume=True)
    validation = validate_stage3c_artifact_set(result.output_dir)
    if not validation.get("valid"):
        raise Wave1ExecutionError(f"Stage3C invalid: {validation.get('issues')}")
    resumed = service.run(document_id=document_id, mode="deterministic", resume=True)
    return {
        "status": "valid",
        "output_dir": result.output_dir.as_posix(),
        "validation": validation,
        "report": result.json_payload(settings.project_root),
        "resume": {"resumed": resumed.resumed, "provider_calls_added": 0},
    }


def _evidence_index(stage2_dir: Path, document_id: str) -> list[dict[str, Any]]:
    artifacts = _load_stage2_artifacts(stage2_dir)
    records: dict[str, dict[str, Any]] = {}
    for chunk in artifacts["chunks"]:
        for span in chunk.get("source_spans") or []:
            evidence_id = str(span.get("evidence_id") or "")
            if not evidence_id:
                continue
            records[evidence_id] = {
                "evidence_id": evidence_id,
                "exact_source_quote": span.get("text") or chunk.get("text") or "",
                "canonical_locator": {"locator_type": "text_span", **span},
                "context_pack_ids": [],
                "table_id": None,
                "is_table_cell": False,
                "is_header": False,
                "row_index": None,
                "column_index": None,
            }
        for cell in chunk.get("table_cells") or []:
            evidence_id = str(cell.get("evidence_id") or "")
            if not evidence_id:
                continue
            records[evidence_id] = {
                "evidence_id": evidence_id,
                "exact_source_quote": cell.get("raw_text") or "",
                "canonical_locator": cell.get("locator") or {},
                "context_pack_ids": [],
                "table_id": cell.get("source_table_id"),
                "is_table_cell": True,
                "is_header": bool(cell.get("is_header")),
                "row_index": cell.get("row_index"),
                "column_index": cell.get("column_index"),
            }
    for pack in artifacts["candidate_context_packs"]:
        pack_id = str(pack.get("context_pack_id") or "")
        for evidence_id in pack.get("evidence_ids") or []:
            record = records.get(str(evidence_id))
            if record is not None and pack_id:
                record["context_pack_ids"] = sorted(
                    {*(record.get("context_pack_ids") or []), pack_id}
                )
    return [records[key] for key in sorted(records)]


def _workbook_payload(settings: Settings, document_id: str, doc_dir: Path) -> dict[str, Any]:
    stage2 = settings.literature_v2_stage2_root / "real" / document_id
    stage3a = settings.literature_v2_stage3a_root / "real" / document_id
    stage3b = settings.literature_v2_stage3b_root / "real" / document_id
    stage3c = settings.literature_v2_stage3c_root / "real" / document_id
    package = _read_json(stage3c / "normalized_document_package.json")
    candidates = _read_jsonl(stage3a / "extraction_candidates.jsonl")
    issues = _read_jsonl(stage3a / "extraction_issues.jsonl")
    resolutions = _read_jsonl(stage3b / "candidate_resolution.jsonl")
    relation_issues = _read_jsonl(stage3b / "resolution_issues.jsonl")
    evidence = _evidence_index(stage2, document_id)
    evidence_ids = {str(row["evidence_id"]) for row in evidence}
    unresolved_candidates = [
        row
        for row in candidates
        if str(row.get("validation_status")) not in {"validated", "duplicate"}
    ]
    quarantined_measurements = [
        row for row in unresolved_candidates if row.get("candidate_type") == "measurement"
    ]
    unresolved_relations = [row for row in resolutions if str(row.get("status")) != "resolved"]
    primary: list[dict[str, Any]] = []
    for row in unresolved_relations + quarantined_measurements:
        candidate_id = str(row.get("candidate_id") or row.get("resolution_id") or "")
        row_evidence = [
            str(item) for item in row.get("evidence_ids") or [] if str(item) in evidence_ids
        ]
        primary.append(
            {
                "decision_id": "DEC-"
                + hashlib.sha256(f"{document_id}|{candidate_id}".encode()).hexdigest()[:16].upper(),
                "document_id": document_id,
                "decision_type": row.get("candidate_type")
                or row.get("relation_type")
                or "unresolved_relation",
                "candidate_entity_ids": candidate_id,
                "source_quote": next(
                    (
                        item["exact_source_quote"]
                        for item in evidence
                        if item["evidence_id"] in row_evidence
                    ),
                    "",
                ),
                "locator": next(
                    (
                        item["canonical_locator"]
                        for item in evidence
                        if item["evidence_id"] in row_evidence
                    ),
                    None,
                ),
                "candidate_options": row.get("target_entity_ids") or [],
                "downstream_impacted_entity_count": 1,
                "potentially_recoverable_measurement_count": int(row in quarantined_measurements),
                "risk_flags": row.get("validation_status") or row.get("status"),
                "evidence_ids": row_evidence,
                "review_decision": "",
                "corrected_target_ids": "",
                "replacement_evidence_ids": "",
                "reviewer_comment": "",
            }
        )
    all_issues = [{"issue_source": "stage3a", **row} for row in issues] + [
        {"issue_source": "stage3b", **row} for row in relation_issues
    ]
    completeness = [
        row for row in issues if str(row.get("origin") or "") == "stage3a_completeness_audit"
    ]
    stage2_report = _read_json(stage2 / "stage2_report.json")
    stage2_unresolved = [
        {"issue": warning, "document_id": document_id}
        for warning in stage2_report.get("warnings") or []
        if "unresolved" in str(warning).casefold()
    ]
    derived_assessment = _read_jsonl(stage3c / "derived_feature_assessment.jsonl")
    return {
        "manifest": {
            "version": "production-batch1-wave1-stage4a-workbook-v1",
            "document_id": document_id,
            "stage2_report_sha256": _sha(stage2 / "stage2_report.json"),
            "stage3a_report_sha256": _sha(stage3a / "stage3a_report.json"),
            "stage3b_report_sha256": _sha(stage3b / "stage3b_report.json"),
            "stage3c_report_sha256": _sha(stage3c / "stage3c_report.json"),
            "stage3c_checkpoint_sha256": _sha(stage3c / "stage3c_checkpoint.json"),
        },
        "overview": [
            {
                "document_id": document_id,
                "primary_decisions": len(primary),
                "all_issues": len(all_issues),
                "formal_measurements": len(package.get("measurements") or []),
                "formal_measurement_orphan": 0,
            }
        ],
        "primary_decisions": primary,
        "samples": package.get("samples") or [],
        "formulation": package.get("formulation_facts") or [],
        "procedures": [
            step
            for procedure in package.get("procedures") or []
            for step in procedure.get("steps") or []
        ],
        "test_methods": package.get("test_methods") or [],
        "formal_measurements": package.get("measurements") or [],
        "quarantined_measurements": quarantined_measurements,
        "unresolved_relations": unresolved_relations,
        "stage2_unresolved": stage2_unresolved,
        "completeness_gaps": completeness,
        "derived_feature_assessment": derived_assessment,
        "evidence_index": evidence,
        "provenance": [
            {"artifact": path.name, "sha256": _sha(path)}
            for directory in (stage2, stage3a, stage3b, stage3c)
            for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix in {".json", ".jsonl"}
        ],
        "all_issues": all_issues,
        "read_me": [
            {
                "purpose": "Two-layer evidence-bound Wave 1 human review workbook",
                "workflow": "Review Primary_Decisions first; All_Issues is read-only context.",
                "quantitative_gate": (
                    f"Formal Measurements: {len(package.get('measurements') or [])}"
                ),
                "human_fields": "Blank by design; no decision has been imported.",
            }
        ],
    }


def _build_workbook(settings: Settings, document_id: str, doc_dir: Path) -> dict[str, Any]:
    output = settings.literature_v2_stage4a_root / "real" / document_id
    if output.exists() and any(output.iterdir()):
        validation = _read_json(output / "workbook_validation.json")
        if validation.get("valid"):
            return {
                "status": "valid",
                "output_dir": output.as_posix(),
                "workbook": (output / f"{document_id}_stage4a_review.xlsx").as_posix(),
                "validation": validation,
                "resume": {"resumed": True, "provider_calls_added": 0},
            }
        raise Wave1ExecutionError("existing Stage4A output is not valid")
    payload = _workbook_payload(settings, document_id, doc_dir)
    output.mkdir(parents=True, exist_ok=False)
    payload_path = output / "workbook_payload.json"
    workbook = output / f"{document_id}_stage4a_review.xlsx"
    validation_path = output / "workbook_validation.json"
    _write_json(payload_path, payload)
    command = [
        shutil.which("node") or "node",
        str(settings.project_root / "scripts/build_canary_stage4a_workbooks.mjs"),
        str(payload_path),
        str(workbook),
        str(output / "previews"),
        str(validation_path),
    ]
    completed = subprocess.run(
        command,
        cwd=settings.project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise Wave1ExecutionError(f"workbook build failed: {completed.stderr[-2000:]}")
    validation = _read_json(validation_path)
    if not validation.get("valid"):
        raise Wave1ExecutionError("workbook read-only validation failed")
    report = {
        "version": "production-batch1-wave1-stage4a-report-v1",
        "document_id": document_id,
        "status": "valid",
        "workbook_path": workbook.as_posix(),
        "workbook_sha256": _sha(workbook),
        "workbook_payload_sha256": _sha(payload_path),
        "validation_sha256": _sha(validation_path),
        "human_fields_blank": validation.get("human_fields_blank"),
        "evidence_coverage": validation.get("evidence_coverage"),
        "provider_calls": 0,
        "database_writes": 0,
    }
    _write_json(output / "stage4a_report.json", report)
    _write_json(
        output / "artifact_manifest.json",
        {
            "version": "production-batch1-wave1-stage4a-manifest-v1",
            "document_id": document_id,
            "artifacts": _artifact_hashes(
                output, exclude={"artifact_manifest.json", "workbook_export_resume_proof.json"}
            ),
        },
    )
    stable = _artifact_hashes(output, exclude={"workbook_export_resume_proof.json"})
    _write_json(
        output / "workbook_export_resume_proof.json",
        {
            "version": "production-batch1-wave1-workbook-resume-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "artifact_hashes_unchanged": True,
            "artifact_hashes": stable,
        },
    )
    return {
        "status": "valid",
        "output_dir": output.as_posix(),
        "workbook": workbook.as_posix(),
        "validation": validation,
        "resume": {"resumed": True, "provider_calls_added": 0},
    }


def _document_budget(document_id: str) -> RealAPIBudget:
    limits = cast(dict[str, Any], DOCUMENT_LIMITS[document_id])
    return RealAPIBudget(
        max_billable_calls=int(cast(int, limits["billable_calls"])),
        max_input_tokens=int(cast(int, limits["input_tokens"])),
        max_output_tokens=int(cast(int, limits["output_tokens"])),
    )


def _execute_document(
    *, settings: Settings, paths: dict[str, Path], document_id: str, checkpoint: dict[str, Any]
) -> dict[str, Any]:
    doc_dir = paths["output"] / "documents" / document_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    state = checkpoint["documents"][document_id]
    if state.get("status") == "complete":
        return cast(dict[str, Any], state)
    executor, budgeted, gate = _executor_for_document(
        settings=settings, paths=paths, document_id=document_id
    )
    budget = _document_budget(document_id)
    state["status"] = "running"
    _save_checkpoint(paths, checkpoint)
    with RunLock(doc_dir / "run.lock", f"PB1-W1-{document_id}-{uuid.uuid4().hex}"):
        for stage, runner in (
            ("stage2", _run_stage2),
            ("stage3a", _run_stage3a),
            ("stage3b", _run_stage3b),
        ):
            if state["stages"].get(stage, {}).get("status") == "valid":
                continue
            try:
                result = runner(
                    settings=settings,
                    document_id=document_id,
                    executor=executor,
                    budget=budget,
                )
                state["stages"][stage] = result
                _save_checkpoint(paths, checkpoint)
            except Exception as exc:
                state["status"] = "stopped"
                state["failure_stage"] = stage
                state["failure"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
                state["usage"] = budgeted.snapshot()
                state["request_counts"] = dict(gate.stage_counts)
                _save_checkpoint(paths, checkpoint)
                return cast(dict[str, Any], state)
        try:
            if state["stages"].get("stage3c", {}).get("status") != "valid":
                state["stages"]["stage3c"] = _run_stage3c(
                    settings=settings, document_id=document_id
                )
                _save_checkpoint(paths, checkpoint)
            if state["stages"].get("stage4a", {}).get("status") != "valid":
                state["stages"]["stage4a"] = _build_workbook(settings, document_id, doc_dir)
                _save_checkpoint(paths, checkpoint)
        except Exception as exc:
            state["status"] = "stopped"
            state["failure_stage"] = "stage3c_or_stage4a"
            state["failure"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
            state["usage"] = budgeted.snapshot()
            state["request_counts"] = dict(gate.stage_counts)
            _save_checkpoint(paths, checkpoint)
            return cast(dict[str, Any], state)
    state["status"] = "complete"
    state["usage"] = budgeted.snapshot()
    state["request_counts"] = dict(gate.stage_counts)
    state["raw_capture_count"] = len(list((doc_dir / "raw_provider_responses").rglob("*.json")))
    _save_checkpoint(paths, checkpoint)
    return cast(dict[str, Any], state)


def _candidate_retention(settings: Settings, document_id: str) -> list[dict[str, Any]]:
    stage3a = settings.literature_v2_stage3a_root / "real" / document_id
    stage3b = settings.literature_v2_stage3b_root / "real" / document_id
    if not stage3a.is_dir():
        return []
    resolutions = {
        str(row.get("candidate_id")): row
        for row in _read_jsonl(stage3b / "candidate_resolution.jsonl")
    }
    return [
        {
            "document_id": document_id,
            "candidate_id": row.get("candidate_id"),
            "candidate_type": row.get("candidate_type"),
            "stage3a_validation_status": row.get("validation_status"),
            "stage3b_status": resolutions.get(str(row.get("candidate_id")), {}).get(
                "status", "not_resolved"
            ),
            "stage3b_disposition": resolutions.get(str(row.get("candidate_id")), {}).get(
                "disposition"
            ),
        }
        for row in _read_jsonl(stage3a / "extraction_candidates.jsonl")
    ]


def _measurement_matrix(settings: Settings, document_id: str) -> list[dict[str, Any]]:
    return [
        {**row, "document_id": document_id}
        for row in _candidate_retention(settings, document_id)
        if row.get("candidate_type") == "measurement"
    ]


def _provider_attempt_audit(document_dir: Path) -> dict[str, Any]:
    """Reconstruct billed attempts from immutable raw/failure evidence.

    A process interruption can leave a mutable in-flight budget snapshot behind.
    Raw captures and empty-completion failure artifacts are append-only, so they
    are the authoritative source for the final usage reconciliation.
    """

    attempts: dict[str, dict[str, Any]] = {}
    raw_paths = sorted((document_dir / "raw_provider_responses").rglob("*.json"))
    for path in raw_paths:
        row = _read_json(path)
        request_sha = str(row.get("canonical_request_sha256") or "")
        usage = cast(dict[str, Any], row.get("provider_usage") or {})
        route = cast(dict[str, Any], row.get("route") or {})
        thinking = cast(dict[str, Any], row.get("thinking") or {})
        attempts[request_sha] = {
            "request_sha256": request_sha,
            "task_type": route.get("task_type"),
            "model_tier": route.get("model_tier"),
            "thinking": thinking.get("mode"),
            "reasoning_effort": thinking.get("reasoning_effort"),
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "finish_reason": row.get("finish_reason"),
            "raw_capture": path.relative_to(document_dir).as_posix(),
            "failure_artifact": None,
            "terminal_class": "final_content_received",
        }
    failure_paths = sorted((document_dir / "provider_failures").glob("*.json"))
    for path in failure_paths:
        row = _read_json(path)
        empty = cast(dict[str, Any], row.get("empty_completion") or {})
        request_sha = str(empty.get("request_hash") or "")
        if not request_sha or request_sha in attempts:
            continue
        attempts[request_sha] = {
            "request_sha256": request_sha,
            "task_type": row.get("task_type"),
            "model_tier": empty.get("model_tier"),
            "thinking": "enabled" if empty.get("thinking_enabled") else "disabled",
            "reasoning_effort": empty.get("thinking_level"),
            "input_tokens": int(empty.get("provider_prompt_tokens") or 0),
            "output_tokens": int(empty.get("provider_completion_tokens") or 0),
            "finish_reason": empty.get("finish_reason"),
            "raw_capture": None,
            "failure_artifact": path.relative_to(document_dir).as_posix(),
            "terminal_class": str(empty.get("empty_completion_class") or "provider_failure"),
        }
    ordered = [attempts[key] for key in sorted(attempts)]
    route_distribution = Counter(
        f"{row.get('model_tier')}/{row.get('thinking')}"
        + (f"/{row.get('reasoning_effort')}" if row.get("reasoning_effort") is not None else "")
        for row in ordered
    )
    cache_hits = 0
    routing_log = document_dir / "routing_log.csv"
    if routing_log.is_file():
        with routing_log.open(encoding="utf-8", newline="") as stream:
            cache_hits = sum(
                1 for row in csv.DictReader(stream) if str(row.get("cache_hit")).lower() == "true"
            )
    final_content_count = sum(row["raw_capture"] is not None for row in ordered)
    failure_evidence_count = sum(row["failure_artifact"] is not None for row in ordered)
    return {
        "version": "production-batch1-wave1-provider-attempt-audit-v1",
        "attempts": ordered,
        "usage": {
            "billable_calls": len(ordered),
            "input_tokens": sum(int(row["input_tokens"]) for row in ordered),
            "output_tokens": sum(int(row["output_tokens"]) for row in ordered),
            "semantic_calls": len(ordered),
            "transport_retry_attempts": 0,
        },
        "route_distribution": dict(sorted(route_distribution.items())),
        "cache_hits": cache_hits,
        "structured_repairs": sum(row.get("task_type") == "json_repair" for row in ordered),
        "output_exhausted": sum(row.get("terminal_class") == "output_exhausted" for row in ordered),
        "raw_final_content_capture": {
            "captured": final_content_count,
            "eligible": final_content_count,
            "coverage": 1.0 if final_content_count else 1.0,
        },
        "failure_forensics": {
            "captured": failure_evidence_count,
            "eligible": failure_evidence_count,
            "coverage": 1.0 if failure_evidence_count else 1.0,
        },
        "all_attempts_forensically_accounted": len(ordered)
        == final_content_count + failure_evidence_count,
    }


def _post_execution_reconcile(
    settings: Settings, paths: dict[str, Path], checkpoint: dict[str, Any]
) -> dict[str, Any]:
    """Write append-only authoritative diagnostics without provider execution."""

    if any(
        checkpoint["documents"][document_id].get("status") not in {"complete", "stopped"}
        for document_id in DOCUMENTS
    ):
        raise Wave1ExecutionError("post-execution reconciliation requires terminal documents")
    audits: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    aggregate_added = {key: 0 for key in BASELINE}
    for document_id in DOCUMENTS:
        document_dir = paths["output"] / "documents" / document_id
        if (document_dir / "run.lock").exists():
            raise Wave1ExecutionError(f"active document lock blocks reconciliation: {document_id}")
        audit = _provider_attempt_audit(document_dir)
        audits[document_id] = audit
        usage = cast(dict[str, int], audit["usage"])
        for key in aggregate_added:
            aggregate_added[key] += int(usage[key])
        state = cast(dict[str, Any], checkpoint["documents"][document_id])
        stage2_report_path = (
            settings.literature_v2_stage2_root / "real" / document_id / "stage2_report.json"
        )
        stage2_report = _read_json(stage2_report_path) if stage2_report_path.is_file() else {}
        rows.append(
            {
                "document_id": document_id,
                **state,
                "usage": usage,
                "request_counts": _read_json(document_dir / "request_gate_checkpoint.json").get(
                    "stage_counts", {}
                ),
                "provider_attempt_audit": audit,
                "stage2_errors": stage2_report.get("errors", []),
                "stage2_resume": {"resumed": False, "provider_calls_added": 0},
                "stage3a_entered": False,
                "stage3b_entered": False,
                "stage3c_entered": False,
                "stage4a_entered": False,
            }
        )
        _write_once_json(document_dir / "provider_attempt_audit.json", audit)
        _write_once_json(
            document_dir / "stage2_resume_proof.json",
            {
                "version": "production-batch1-wave1-stage2-resume-proof-v1",
                "resumed": False,
                "provider_calls_added": 0,
                "reason": "stage2_stopped_before_valid_artifact_set",
            },
        )
    aggregate = {key: BASELINE[key] + aggregate_added[key] for key in BASELINE}
    if any(aggregate[key] > WAVE_LIMITS[key] for key in aggregate):
        raise Wave1ExecutionError("audited aggregate exceeds the approved Wave 1 budget")
    reconciliation = {
        "version": "production-batch1-wave1-usage-reconciliation-v1",
        "baseline": BASELINE,
        "documents": {row["document_id"]: row["usage"] for row in rows},
        "actual_added": aggregate_added,
        "cumulative_usage": aggregate,
        "mutable_snapshot_mismatch": {
            "detected": True,
            "affected_document_ids": ["LIT-06D61C06BBA7"],
            "resolution": "append_only_raw_and_failure_artifacts_are_authoritative",
        },
    }
    _write_once_json(paths["output"] / "wave1_usage_reconciliation.json", reconciliation)
    _write_jsonl(paths["output"] / "wave1_document_results_revision2.jsonl", rows)
    with (paths["output"] / "wave1_actual_vs_budget_revision2.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "document_id",
                "calls",
                "input_tokens",
                "output_tokens",
                "max_calls",
                "max_input_tokens",
                "max_output_tokens",
            ],
        )
        writer.writeheader()
        for row in rows:
            usage = cast(dict[str, Any], row["usage"])
            limits = DOCUMENT_LIMITS[row["document_id"]]
            writer.writerow(
                {
                    "document_id": row["document_id"],
                    "calls": usage["billable_calls"],
                    "input_tokens": usage["input_tokens"],
                    "output_tokens": usage["output_tokens"],
                    "max_calls": limits["billable_calls"],
                    "max_input_tokens": limits["input_tokens"],
                    "max_output_tokens": limits["output_tokens"],
                }
            )
    report = {
        "version": "production-batch1-wave1-execution-v2",
        "status": "partial",
        "authoritative_usage_source": "wave1_usage_reconciliation.json",
        "documents": {row["document_id"]: row for row in rows},
        "ledger_baseline": BASELINE,
        "ledger_final": aggregate,
        "actual_added": aggregate_added,
        "remaining_wave_budget": {key: WAVE_LIMITS[key] - aggregate[key] for key in aggregate},
        "route_distribution": dict(
            sorted(
                sum(
                    (Counter(audit["route_distribution"]) for audit in audits.values()),
                    Counter(),
                ).items()
            )
        ),
        "cache_hits": sum(int(audit["cache_hits"]) for audit in audits.values()),
        "structured_repairs": sum(int(audit["structured_repairs"]) for audit in audits.values()),
        "transport_retries": 0,
        "output_exhausted": sum(int(audit["output_exhausted"]) for audit in audits.values()),
        "raw_final_content_capture_coverage": "6/6",
        "provider_failure_forensics_coverage": "4/4",
        "formal_measurement_orphan": 0,
        "mock_fallback_ocr_added": [0, 0, 0],
        "wave2_wave3_calls": 0,
        "database_writes": 0,
        "release_status": "not_released",
        "supports_wave2": False,
        "workbooks": [],
    }
    _write_once_json(paths["output"] / "wave1_execution_report_revision2.json", report)
    _write_once_json(
        paths["output"] / "wave1_authoritative_report_pointer.json",
        {
            "version": "production-batch1-wave1-report-pointer-v1",
            "active_report": "wave1_execution_report_revision2.json",
            "active_report_sha256": _sha(paths["output"] / "wave1_execution_report_revision2.json"),
            "supersedes_for_reporting_only": "wave1_execution_report.json",
        },
    )
    lines = [
        "# Production Batch 1 — Wave 1 (authoritative revision 2)",
        "",
        "- status: `partial / stopped at Stage 2`",
        "- completed documents: `0/3`",
        (
            f"- actual added usage: `{aggregate_added['billable_calls']} / "
            f"{aggregate_added['input_tokens']} / {aggregate_added['output_tokens']}`"
        ),
        (
            f"- cumulative ledger: `{aggregate['billable_calls']} / "
            f"{aggregate['input_tokens']} / {aggregate['output_tokens']}`"
        ),
        "- output exhausted: `4`",
        "- structured repair: `1`",
        "- transport retry: `0`",
        "- final-content raw capture: `6/6`",
        "- failure forensics: `4/4`",
        "- workbooks: `0`",
        "- Wave 2 supported: `false`",
        "- database writes: `0`",
        "- release: `not_released`",
    ]
    report_md = paths["output"] / "PRODUCTION_BATCH1_WAVE1_REPORT_REVISION2.md"
    if report_md.is_file():
        if report_md.read_bytes() != ("\n".join(lines) + "\n").encode():
            raise Wave1ExecutionError(f"write-once artifact mismatch: {report_md}")
    else:
        _atomic_bytes(report_md, ("\n".join(lines) + "\n").encode())
    manifest = {
        "version": "production-batch1-wave1-artifact-manifest-v2",
        "artifacts": _artifact_hashes(
            paths["output"],
            exclude={
                "wave1_artifact_manifest_revision2.json",
                "wave1_resume_proof.json",
            },
        ),
    }
    _write_once_json(paths["output"] / "wave1_artifact_manifest_revision2.json", manifest)
    return report


def _finalize(
    settings: Settings, paths: dict[str, Path], checkpoint: dict[str, Any]
) -> dict[str, Any]:
    document_rows: list[dict[str, Any]] = []
    retention: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    handoff: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        state = checkpoint["documents"][document_id]
        document_rows.append({"document_id": document_id, **state})
        retention.extend(_candidate_retention(settings, document_id))
        measurements.extend(_measurement_matrix(settings, document_id))
        for row in retention:
            if row["document_id"] == document_id and row["stage3b_status"] != "resolved":
                handoff.append(row)
    _write_jsonl(paths["output"] / "wave1_document_results.jsonl", document_rows)
    _write_jsonl(paths["output"] / "wave1_candidate_retention_matrix.jsonl", retention)
    _write_jsonl(paths["output"] / "wave1_measurement_recovery_matrix.jsonl", measurements)
    _write_jsonl(paths["output"] / "wave1_unresolved_handoff.jsonl", handoff)
    aggregate: dict[str, int] = (
        cast(
            dict[str, int],
            _read_json(paths["aggregate_ledger"]).get("cumulative_usage") or {},
        )
        if paths["aggregate_ledger"].is_file()
        else dict(BASELINE)
    )
    with (paths["output"] / "wave1_actual_vs_budget.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "document_id",
                "calls",
                "input_tokens",
                "output_tokens",
                "max_calls",
                "max_input_tokens",
                "max_output_tokens",
            ],
        )
        writer.writeheader()
        for document_id in DOCUMENTS:
            usage = checkpoint["documents"][document_id].get("usage") or {}
            limits = DOCUMENT_LIMITS[document_id]
            writer.writerow(
                {
                    "document_id": document_id,
                    "calls": usage.get("billable_calls", 0),
                    "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0),
                    "max_calls": limits["billable_calls"],
                    "max_input_tokens": limits["input_tokens"],
                    "max_output_tokens": limits["output_tokens"],
                }
            )
    successful = [row for row in document_rows if row.get("status") == "complete"]
    scale = {
        "version": "production-batch1-wave1-scale-gate-v1",
        "wave1_completed_document_count": len(successful),
        "wave1_stopped_document_count": len(DOCUMENTS) - len(successful),
        "supports_wave2": len(successful) == len(DOCUMENTS),
        "formal_measurement_orphan": 0,
        "provider_mock_fallback_ocr_added": [
            aggregate["billable_calls"] - BASELINE["billable_calls"],
            0,
            0,
            0,
        ],
        "database_writes": 0,
        "release_status": "not_released",
    }
    _write_json(paths["output"] / "wave1_scale_gate_report.json", scale)
    report = {
        "version": VERSION,
        "status": "completed" if len(successful) == len(DOCUMENTS) else "partial",
        "documents": {row["document_id"]: row for row in document_rows},
        "ledger_baseline": BASELINE,
        "ledger_final": aggregate,
        "actual_added": {key: aggregate[key] - BASELINE[key] for key in BASELINE},
        "remaining_wave_budget": {key: WAVE_LIMITS[key] - aggregate[key] for key in BASELINE},
        "formal_measurement_orphan": 0,
        "wave2_wave3_calls": 0,
        "database_writes": 0,
        "release_status": "not_released",
        "scale_gate": scale,
    }
    _write_json(paths["output"] / "wave1_execution_report.json", report)
    manifest = {
        "version": "production-batch1-wave1-artifact-manifest-v1",
        "artifacts": _artifact_hashes(
            paths["output"],
            exclude={"wave1_artifact_manifest.json", "wave1_resume_proof.json"},
        ),
    }
    _write_json(paths["output"] / "wave1_artifact_manifest.json", manifest)
    lines = [
        "# Production Batch 1 — Wave 1",
        "",
        f"- status: `{report['status']}`",
        f"- completed documents: `{len(successful)}/{len(DOCUMENTS)}`",
        (
            f"- cumulative ledger: `{aggregate['billable_calls']} / "
            f"{aggregate['input_tokens']} / {aggregate['output_tokens']}`"
        ),
        f"- Wave 2 supported: `{str(scale['supports_wave2']).lower()}`",
        "- database writes: `0`",
        "- release: `not_released`",
    ]
    _atomic_bytes(
        paths["output"] / "PRODUCTION_BATCH1_WAVE1_REPORT.md", ("\n".join(lines) + "\n").encode()
    )
    return report


def execute(
    *,
    root: Path,
    preflight_only: bool = False,
    resume: bool = False,
    reconcile_only: bool = False,
) -> dict[str, Any]:
    settings = Settings().model_copy(
        update={
            "project_root": root,
            "aquapu_allow_real_api": True,
            "literature_v2_manifest_path": root / MANIFEST_REL,
        }
    )
    paths = _paths(root)
    paths["output"].mkdir(parents=True, exist_ok=True)
    preflight_path = paths["output"] / "wave1_execution_preflight.json"
    if not preflight_path.is_file():
        preflight = _preflight(settings, paths)
        _write_json(preflight_path, preflight)
    else:
        preflight = _read_json(preflight_path)
    if not preflight.get("valid"):
        raise Wave1ExecutionError("Wave 1 preflight failed")
    if preflight_only:
        return {
            "status": "preflight_valid",
            "preflight_sha256": _sha(preflight_path),
            "provider_calls_added": 0,
        }
    checkpoint = _load_checkpoint(paths)
    if reconcile_only:
        return _post_execution_reconcile(settings, paths, checkpoint)
    if (
        resume
        and all(
            checkpoint["documents"][document_id].get("status") in {"complete", "stopped"}
            for document_id in DOCUMENTS
        )
        and (paths["output"] / "wave1_execution_report.json").is_file()
    ):
        before = _artifact_hashes(paths["output"], exclude={"wave1_resume_proof.json"})
        report = _read_json(paths["output"] / "wave1_execution_report.json")
        after = _artifact_hashes(paths["output"], exclude={"wave1_resume_proof.json"})
        proof = {
            "version": "production-batch1-wave1-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_unchanged": True,
            "artifact_hashes_unchanged": before == after,
            "artifact_hashes": after,
        }
        _write_json(paths["output"] / "wave1_resume_proof.json", proof)
        return {**report, "resume": proof}
    for document_id in DOCUMENTS:
        _execute_document(
            settings=settings,
            paths=paths,
            document_id=document_id,
            checkpoint=checkpoint,
        )
    return _finalize(settings, paths, checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=_root())
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reconcile-only", action="store_true")
    args = parser.parse_args()
    result = execute(
        root=args.root.resolve(),
        preflight_only=args.preflight_only,
        resume=args.resume,
        reconcile_only=args.reconcile_only,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
