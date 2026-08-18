"""Execute Production Batch 1 Wave 3 Stage 2 inside a frozen envelope."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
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
    RouteDecision,
    RoutingPolicy,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.production_batch1_wave1_execution import Wave1Router
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)

VERSION = "production-batch1-wave3-stage2-execution-r1"
DOCUMENT_ID = "LIT-75B95F7E59B0"
SOURCE_SHA256 = "75b95f7e59b0a2fa480f104b66a888d63f0a69484089dd58c3b1cdd86ce8b342"
BASELINE = {
    "billable_calls": 371,
    "input_tokens": 3_574_075,
    "output_tokens": 730_205,
}
INCREMENTAL_LIMIT = {
    "billable_calls": 26,
    "input_tokens": 373_950,
    "output_tokens": 63_450,
}
HARD_LIMIT = {
    key: BASELINE[key] + INCREMENTAL_LIMIT[key] for key in BASELINE
}
CURRENT_LEDGER_SHA256 = (
    "2d12dc9a50d6cd34f835363ce1ee054dcafdd3b9ff21b746b3541b74114588bd"
)
WAVE_PLAN_SHA256 = (
    "41bed4632a10c9ff355c245ff866e61d8a445ade4fcb40c84b6057d900e61b7d"
)


class Wave3Stage2Error(RuntimeError):
    """A Wave 3 Stage 2 safety contract failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write(path: Path, value: Any) -> None:
    _atomic(path, _bytes(value))


def _write_once(path: Path, value: Any) -> str:
    content = _bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise Wave3Stage2Error(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Wave3Stage2Error(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _tree_sha(root: Path) -> str:
    rows = [
        [path.relative_to(root).as_posix(), _sha(path)]
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return canonical_request_payload_hash(rows)


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    prior = scale / "production-batch1-wave2-stage3a-extraction-r1"
    output = scale / VERSION
    promotion = scale / "production_batch1_manifest_promotion_r1"
    return {
        "output": output,
        "ledger": prior / "canary_stage3a_extraction_aggregate_ledger.json",
        "routing": prior / "routing",
        "wave_plan": promotion / "production_batch1_wave_plan.json",
        "aggregate_ledger": output / "wave3_stage2_aggregate_ledger.json",
        "checkpoint": output / "wave3_stage2_checkpoint.json",
        "approval": output / "wave3_stage2_execution_approval.json",
    }


class Wave3Stage2Router(Wave1Router):
    """Keep Stage 2 output bounded and prohibit thinking escalation."""

    def __init__(self, policy: RoutingPolicy) -> None:
        super().__init__(policy)
        self._wave3_policy = policy

    def route(self, context: TaskContext) -> RouteDecision:
        decision = super().route(context)
        if context.task_type.value not in {
            "literature_document_profile",
            "literature_section_map",
            "literature_chunk_classification",
        }:
            return decision
        maximum_output = min(
            4_500 if context.task_type.value == "literature_section_map" else 6_000,
            decision.max_output_tokens,
        )
        model = self._wave3_policy.model_config_for(str(decision.model_name))
        safety = max(
            self._wave3_policy.safety_margin_tokens,
            math.ceil(model.context_window * self._wave3_policy.safety_margin_fraction),
        )
        return decision.model_copy(
            update={
                "thinking_mode": ThinkingMode.DISABLED,
                "reasoning_effort": None,
                "max_output_tokens": maximum_output,
                "effective_input_limit": model.context_window - maximum_output - safety,
                "route_override": True,
                "override_reason": "wave3-stage2-output-safe-v1",
            }
        )


@dataclass
class _Bound:
    context: TaskContext
    decision: RouteDecision
    request_sha256: str
    cache_key: str


class Wave3Stage2Gate:
    """Freeze every concrete request before it reaches DeepSeek."""

    def __init__(self, provider: Any, *, output_dir: Path) -> None:
        self._provider = provider
        self.output_dir = output_dir
        self.bound: _Bound | None = None
        self.last_call_metrics: ProviderCallMetrics | None = None
        checkpoint = output_dir / "request_gate_checkpoint.json"
        saved = _json(checkpoint) if checkpoint.is_file() else {}
        self.requests = list(saved.get("requests") or [])
        self.request_hashes = {str(row["request_sha256"]) for row in self.requests}
        self.stage_counts = Counter(
            {
                str(key): int(value)
                for key, value in (saved.get("stage_counts") or {}).items()
            }
        )

    def bind_execution(
        self,
        *,
        context: TaskContext,
        decision: RouteDecision,
        canonical_request_sha256: str,
        cache_key: str,
    ) -> None:
        if context.document_id != DOCUMENT_ID:
            raise Wave3Stage2Error("cross-document request refused")
        if decision.thinking_mode != ThinkingMode.DISABLED:
            raise Wave3Stage2Error("thinking escalation refused")
        self.bound = _Bound(context, decision, canonical_request_sha256, cache_key)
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
            raise Wave3Stage2Error("request gate is unbound")
        if canonical_request_payload_hash(payload) != bound.request_sha256:
            raise Wave3Stage2Error("executor/provider request SHA mismatch")
        serialized = estimate_serialized_request_tokens(payload)
        if serialized >= 45_000:
            raise Wave3Stage2Error("serialized input is not below 45,000 tokens")
        task = bound.context.task_type.value
        stage = "structured_repair" if task == "json_repair" else "stage2"
        if stage == "stage2" and self.stage_counts[stage] >= 23:
            raise ProviderBudgetExceeded("Stage 2 formal request envelope exhausted")
        if stage == "structured_repair" and self.stage_counts[stage] >= 1:
            raise ProviderBudgetExceeded("structured repair reserve exhausted")
        if bound.request_sha256 in self.request_hashes:
            raise Wave3Stage2Error("duplicate billable request identity")
        ordinal = len(self.requests) + 1
        execution_id = f"PB1-W3-{DOCUMENT_ID}-S2-{ordinal:03d}"
        row = {
            "version": "production-batch1-wave3-stage2-concrete-request-v1",
            "execution_id": execution_id,
            "document_id": DOCUMENT_ID,
            "task_type": task,
            "stage": stage,
            "request_sha256": bound.request_sha256,
            "cache_key": bound.cache_key,
            "model": bound.decision.model_name,
            "model_tier": bound.decision.model_tier.value,
            "thinking": bound.decision.thinking_mode.value,
            "serialized_input_tokens": serialized,
            "configured_max_output_tokens": bound.decision.max_output_tokens,
            "provider_ready": True,
            "route_policy_version": bound.decision.routing_policy_version,
            "target_scope_frozen": True,
            "evidence_scope_frozen": True,
        }
        request_dir = self.output_dir / "concrete_requests" / f"{ordinal:03d}"
        request_dir.mkdir(parents=True, exist_ok=False)
        _write_once(request_dir / "concrete_execution_plan.json", row)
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
        identities = [
            {
                "execution_id": row["execution_id"],
                "request_sha256": row["request_sha256"],
                "cache_key": row["cache_key"],
            }
            for row in self.requests
        ]
        _write(
            self.output_dir / "request_gate_checkpoint.json",
            {
                "version": "production-batch1-wave3-stage2-request-gate-v1",
                "document_id": DOCUMENT_ID,
                "stage_counts": dict(sorted(self.stage_counts.items())),
                "requests": self.requests,
                "request_set_sha256": canonical_request_payload_hash(identities),
            },
        )


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    ledger = _json(paths["ledger"])
    if _sha(paths["ledger"]) != CURRENT_LEDGER_SHA256:
        raise Wave3Stage2Error("current ledger SHA changed")
    if ledger.get("cumulative_usage") != BASELINE:
        raise Wave3Stage2Error("current ledger values changed")
    if _sha(paths["wave_plan"]) != WAVE_PLAN_SHA256:
        raise Wave3Stage2Error("Production Batch 1 wave plan changed")
    wave_plan = _json(paths["wave_plan"])
    wave3 = next(
        row for row in wave_plan.get("waves", []) if row.get("wave_id") == "wave3"
    )
    if wave3.get("document_ids") != [DOCUMENT_ID]:
        raise Wave3Stage2Error("Wave 3 document set changed")
    if wave3.get("document_source_sha256", {}).get(DOCUMENT_ID) != SOURCE_SHA256:
        raise Wave3Stage2Error("Wave 3 source binding changed")

    config = load_literature_v2_config(settings.literature_v2_config)
    validation, entries = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not validation.valid:
        raise Wave3Stage2Error("corpus manifest invalid")
    entry = next((item for item in entries if item.document_id == DOCUMENT_ID), None)
    if entry is None:
        raise Wave3Stage2Error("Wave 3 manifest entry missing")
    source = settings.literature_v2_corpus_root / entry.relative_path
    if _sha(source) != SOURCE_SHA256 or entry.sha256 != SOURCE_SHA256:
        raise Wave3Stage2Error("Wave 3 source SHA changed")
    stage2_root = settings.literature_v2_stage2_root / "real" / DOCUMENT_ID
    if (stage2_root / "stage2_active_revision.json").is_file():
        raise Wave3Stage2Error("unexpected prior active Stage 2")
    locks = sorted(
        path.as_posix()
        for path in settings.project_root.joinpath("data/real_data/literature").rglob(
            "run.lock"
        )
    )
    if locks:
        raise Wave3Stage2Error(f"run.lock present: {locks}")
    frozen = {
        "version": f"{VERSION}-input-freeze-v1",
        "document_id": DOCUMENT_ID,
        "document_type": entry.document_type.value,
        "language": entry.language.value,
        "source_path": source.as_posix(),
        "source_sha256": SOURCE_SHA256,
        "corpus_manifest_sha256": _sha(settings.literature_v2_manifest_path),
        "corpus_manifest_validator": "valid",
        "ledger": BASELINE,
        "ledger_sha256": CURRENT_LEDGER_SHA256,
        "routing_tree_sha256": _tree_sha(paths["routing"]),
        "wave_plan_sha256": WAVE_PLAN_SHA256,
        "incremental_limit": INCREMENTAL_LIMIT,
        "cumulative_hard_limit": HARD_LIMIT,
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = canonical_request_payload_hash(frozen)
    return frozen


def _ledger_callback(paths: dict[str, Path]) -> Callable[[dict[str, int]], None]:
    def callback(snapshot: dict[str, int]) -> None:
        cumulative = {
            key: BASELINE[key] + int(snapshot.get(key, 0)) for key in BASELINE
        }
        for key, maximum in HARD_LIMIT.items():
            if cumulative[key] > maximum:
                raise ProviderBudgetExceeded(f"Wave 3 aggregate {key} exceeded")
        _write(
            paths["aggregate_ledger"],
            {
                "version": f"{VERSION}-aggregate-ledger-v1",
                "baseline": BASELINE,
                "incremental": snapshot,
                "cumulative": cumulative,
                "hard_limit": HARD_LIMIT,
            },
        )

    return callback


def _executor(
    settings: Settings, paths: dict[str, Path]
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, Wave3Stage2Gate]:
    document_dir = paths["output"] / "documents" / DOCUMENT_ID
    document_dir.mkdir(parents=True, exist_ok=True)
    prior_usage = None
    if paths["aggregate_ledger"].is_file():
        prior_usage = {
            str(key): int(value)
            for key, value in cast(
                dict[str, Any], _json(paths["aggregate_ledger"]).get("incremental") or {}
            ).items()
        }
    routed_settings = settings.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": document_dir / "cache",
            "deepseek_routing_usage_path": document_dir / "routing_log.csv",
        }
    )
    budgeted = BudgetedRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        RealAPIBudget(
            max_billable_calls=INCREMENTAL_LIMIT["billable_calls"],
            max_input_tokens=INCREMENTAL_LIMIT["input_tokens"],
            max_output_tokens=INCREMENTAL_LIMIT["output_tokens"],
        ),
        max_transport_retry_attempts=2,
        preserve_max_output_tokens=True,
        initial_usage=prior_usage,
        on_snapshot=_ledger_callback(paths),
    )
    raw = RawCapturingRoutedProvider(
        budgeted,
        capture_root=document_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    gate = Wave3Stage2Gate(raw, output_dir=document_dir)
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=gate,
        policy=policy,
        settings=routed_settings,
        router=Wave3Stage2Router(policy),
    )
    return executor, budgeted, gate


def run(*, preflight_only: bool = False, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = _freeze(settings, paths)
    freeze_sha = _write_once(paths["output"] / "wave3_stage2_input_freeze.json", frozen)
    approval: dict[str, Any] = {
        "version": f"{VERSION}-approval-v1",
        "authorization_source": "user_approved_next_step_quota_2026-08-08",
        "scope": f"{DOCUMENT_ID} Stage 2 only",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "incremental_limit": INCREMENTAL_LIMIT,
        "cumulative_hard_limit": HARD_LIMIT,
        "provider": "deepseek",
        "thinking": "disabled",
        "pro_high": 0,
        "mock_fallback_ocr": [0, 0, 0],
    }
    approval_sha = _write_once(paths["approval"], approval)
    if preflight_only:
        return {
            "status": "preflight_valid",
            "provider_calls_added": 0,
            "input_freeze_sha256": freeze_sha,
            "approval_sha256": approval_sha,
            "cumulative_hard_limit": HARD_LIMIT,
        }

    checkpoint: dict[str, Any] = (
        _json(paths["checkpoint"])
        if paths["checkpoint"].is_file()
        else {"version": f"{VERSION}-checkpoint-v1", "status": "not_attempted"}
    )
    if not resume_only and checkpoint.get("status") != "valid":
        executor, budgeted, gate = _executor(settings, paths)
        service = Stage2PipelineService(settings, executor=executor)
        checkpoint["status"] = "running"
        _write(paths["checkpoint"], checkpoint)
        try:
            result = service.run(
                manifest_path=settings.literature_v2_manifest_path,
                document_id=DOCUMENT_ID,
                mode="real",
                stop_after="classification",
                resume=True,
                allow_real_api=True,
                budget=RealAPIBudget(
                    max_billable_calls=INCREMENTAL_LIMIT["billable_calls"],
                    max_input_tokens=INCREMENTAL_LIMIT["input_tokens"],
                    max_output_tokens=INCREMENTAL_LIMIT["output_tokens"],
                ),
            )
            validation = validate_stage2_artifact_set(result.output_dir)
            checkpoint.update(
                {
                    "status": "valid" if validation.get("valid") else "explicit_unresolved",
                    "output_dir": result.output_dir.as_posix(),
                    "stage2_status": result.report.status,
                    "validator": validation,
                    "usage": budgeted.snapshot(),
                    "request_counts": dict(gate.stage_counts),
                    "request_set_sha256": canonical_request_payload_hash(
                        [row["request_sha256"] for row in gate.requests]
                    ),
                    "raw_capture_count": len(
                        list(
                            (
                                paths["output"]
                                / "documents"
                                / DOCUMENT_ID
                                / "raw_provider_responses"
                            ).rglob("*.json")
                        )
                    ),
                }
            )
        except Exception as exc:
            checkpoint.update(
                {
                    "status": "explicit_unresolved",
                    "failure": f"{type(exc).__name__}: {str(exc)[:2000]}",
                    "usage": budgeted.snapshot(),
                    "request_counts": dict(gate.stage_counts),
                }
            )
        _write(paths["checkpoint"], checkpoint)

    cumulative = (
        cast(dict[str, Any], _json(paths["aggregate_ledger"]).get("cumulative"))
        if paths["aggregate_ledger"].is_file()
        else dict(BASELINE)
    )
    report: dict[str, Any] = {
        "version": f"{VERSION}-report-v1",
        "status": checkpoint.get("status"),
        "document_id": DOCUMENT_ID,
        "checkpoint": checkpoint,
        "ledger_baseline": BASELINE,
        "ledger_current": cumulative,
        "actual_added": {key: int(cumulative[key]) - BASELINE[key] for key in BASELINE},
        "provider_mock_fallback_ocr_added": [
            int(cumulative["billable_calls"]) - BASELINE["billable_calls"],
            0,
            0,
            0,
        ],
        "next_gate": (
            "Wave 3 Stage3A zero-call planning"
            if checkpoint.get("status") == "valid"
            else "Wave 3 Stage2 deterministic remediation"
        ),
    }
    report_sha = _write_once(paths["output"] / "wave3_stage2_execution_report.json", report)
    resume_sha: str | None = None
    if resume_only:
        if checkpoint.get("status") != "valid":
            raise Wave3Stage2Error("cannot resume an invalid Stage 2 revision")
        resume: dict[str, Any] = {
            "version": f"{VERSION}-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_current": cumulative,
            "request_set_sha256": checkpoint.get("request_set_sha256"),
            "terminal_document_not_replayed": True,
        }
        resume_sha = _write_once(paths["output"] / "resume_proof.json", resume)
    return {
        "status": report["status"],
        "provider_calls_added": report["actual_added"]["billable_calls"],
        "ledger_current": cumulative,
        "input_freeze_sha256": freeze_sha,
        "approval_sha256": approval_sha,
        "request_set_sha256": checkpoint.get("request_set_sha256"),
        "report_sha256": report_sha,
        "resume_proof_sha256": resume_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(preflight_only=args.preflight_only, resume_only=args.resume_only),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
