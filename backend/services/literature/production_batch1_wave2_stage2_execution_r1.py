"""Execute Production Batch 1 Wave 2 Stage 2 inside a frozen safety envelope."""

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

VERSION = "production-batch1-wave2-stage2-execution-r1"
DOCUMENTS = (
    "LIT-9F629C04BE48",
    "LIT-C4E98A769737",
    "PAT-EC67F2823834",
)
SOURCE_SHA256 = {
    "LIT-9F629C04BE48": "9f629c04be48284bd3e4679e9a0a0bd6c2f34f00b1b91818649045b2232b3ee2",
    "LIT-C4E98A769737": "c4e98a76973736cb4e1a5332a3de5d53c3245b8d959cf2a3d187e8db933dfe7f",
    "PAT-EC67F2823834": "ec67f2823834e4b0bb42fbad5e49fc0be8fa2f175cd0338aebcf3341fe14e867",
}
BASELINE = {
    "billable_calls": 291,
    "input_tokens": 3_081_834,
    "output_tokens": 576_312,
}
HARD_LIMIT = {
    "billable_calls": 346,
    "input_tokens": 3_833_784,
    "output_tokens": 705_462,
}
DOCUMENT_LIMITS = {
    "LIT-9F629C04BE48": {
        "billable_calls": 21,
        "input_tokens": 298_350,
        "output_tokens": 51_300,
        "stage2_calls": 18,
    },
    "LIT-C4E98A769737": {
        "billable_calls": 21,
        "input_tokens": 298_350,
        "output_tokens": 51_300,
        "stage2_calls": 18,
    },
    "PAT-EC67F2823834": {
        "billable_calls": 13,
        "input_tokens": 155_250,
        "output_tokens": 26_550,
        "stage2_calls": 10,
    },
}
COMPLETION_GATE_SHA256 = (
    "188ff681b5baf43846e121863bb80365ff11a7f4f77f31c295215366b5d9e219"
)
LEDGER_SHA256 = "3a96251b56f4f06454d2711ff48675f288ab45da3e8abc79c487fb247e3dbded"
ROUTING_SHA256 = "8471793f3f5f428b567bc3dbe0450c9fef4386792d8aa120c168ca5262984590"


class Wave2Stage2Error(RuntimeError):
    """A Wave 2 Stage 2 safety contract failed."""


class Wave2Stage2Router(Wave1Router):
    """Use disabled thinking for output-safe section-map recovery."""

    def __init__(self, policy: RoutingPolicy) -> None:
        super().__init__(policy)
        self._wave2_policy = policy

    def route(self, context: TaskContext) -> RouteDecision:
        decision = super().route(context)
        if context.task_type.value != "literature_section_map":
            return decision
        maximum_output = min(4_500, decision.max_output_tokens)
        model = self._wave2_policy.model_config_for(str(decision.model_name))
        safety = max(
            self._wave2_policy.safety_margin_tokens,
            math.ceil(
                model.context_window * self._wave2_policy.safety_margin_fraction
            ),
        )
        return decision.model_copy(
            update={
                "thinking_mode": ThinkingMode.DISABLED,
                "reasoning_effort": None,
                "max_output_tokens": maximum_output,
                "effective_input_limit": model.context_window
                - maximum_output
                - safety,
                "route_override": True,
                "override_reason": "wave2-stage2-output-safe-section-map-v1",
            }
        )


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
        raise Wave2Stage2Error(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Wave2Stage2Error(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    prior = scale / "production_batch1_wave1_post_combined_execution_r1"
    gate = scale / "production-batch1-wave1-completion-gate-r2"
    output = scale / VERSION
    return {
        "output": output,
        "ledger": prior / "cumulative_ledger.json",
        "routing": prior / "routing/routing_usage.csv",
        "activation": gate / "wave2_activation_proposal.json",
        "completion_manifest": gate / "artifact_manifest.json",
        "aggregate_ledger": output / "wave2_stage2_aggregate_ledger.json",
        "checkpoint": output / "wave2_stage2_checkpoint.json",
        "approval": output / "wave2_stage2_execution_approval.json",
    }


@dataclass
class _Bound:
    context: TaskContext
    decision: RouteDecision
    request_sha256: str
    cache_key: str


class Wave2Stage2Gate:
    """Freeze each concrete Stage 2 request before provider execution."""

    def __init__(
        self,
        provider: Any,
        *,
        document_id: str,
        output_dir: Path,
        max_stage2_calls: int,
    ) -> None:
        self._provider = provider
        self.document_id = document_id
        self.output_dir = output_dir
        self.max_stage2_calls = max_stage2_calls
        self.bound: _Bound | None = None
        self.last_call_metrics: ProviderCallMetrics | None = None
        checkpoint = output_dir / "request_gate_checkpoint.json"
        saved = _json(checkpoint) if checkpoint.is_file() else {}
        self.requests = list(saved.get("requests") or [])
        self.request_hashes = {str(row["request_sha256"]) for row in self.requests}
        self.stage_counts = Counter(
            {str(key): int(value) for key, value in (saved.get("stage_counts") or {}).items()}
        )

    def bind_execution(
        self,
        *,
        context: TaskContext,
        decision: RouteDecision,
        canonical_request_sha256: str,
        cache_key: str,
    ) -> None:
        if context.document_id != self.document_id:
            raise Wave2Stage2Error("cross-document request refused")
        self.bound = _Bound(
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
            raise Wave2Stage2Error("request gate is unbound")
        payload_sha = canonical_request_payload_hash(payload)
        if payload_sha != bound.request_sha256:
            raise Wave2Stage2Error("executor/provider request SHA mismatch")
        serialized = estimate_serialized_request_tokens(payload)
        if serialized >= 45_000:
            raise Wave2Stage2Error("serialized input is not below 45,000 tokens")
        task = bound.context.task_type.value
        stage = "structured_repair" if task == "json_repair" else "stage2"
        if stage == "stage2" and self.stage_counts[stage] >= self.max_stage2_calls:
            raise ProviderBudgetExceeded("document Stage 2 call envelope exhausted")
        if stage == "structured_repair" and self.stage_counts[stage] >= 1:
            raise ProviderBudgetExceeded("document structured repair reserve exhausted")
        if bound.request_sha256 in self.request_hashes:
            raise Wave2Stage2Error("duplicate billable request identity")
        ordinal = len(self.requests) + 1
        execution_id = f"PB1-W2-{self.document_id}-S2-{ordinal:03d}"
        row = {
            "version": "production-batch1-wave2-stage2-concrete-request-v1",
            "execution_id": execution_id,
            "document_id": self.document_id,
            "task_type": task,
            "stage": stage,
            "request_sha256": bound.request_sha256,
            "cache_key": bound.cache_key,
            "model": bound.decision.model_name,
            "model_tier": bound.decision.model_tier.value,
            "thinking": bound.decision.thinking_mode.value,
            "reasoning_effort": bound.decision.reasoning_effort,
            "serialized_input_tokens": serialized,
            "configured_max_output_tokens": bound.decision.max_output_tokens,
            "provider_ready": True,
            "route_policy_version": bound.decision.routing_policy_version,
            "cross_document_dependency": False,
            "same_wave_output_dependency": False,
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
        request_rows = [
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
                "version": "production-batch1-wave2-stage2-request-gate-v1",
                "document_id": self.document_id,
                "stage_counts": dict(sorted(self.stage_counts.items())),
                "requests": self.requests,
                "request_set_sha256": canonical_request_payload_hash(request_rows),
            },
        )


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    if _sha(paths["ledger"]) != LEDGER_SHA256 or _json(paths["ledger"]).get(
        "cumulative"
    ) != BASELINE:
        raise Wave2Stage2Error("ledger baseline changed")
    if _sha(paths["routing"]) != ROUTING_SHA256:
        raise Wave2Stage2Error("routing baseline changed")
    if _sha(paths["activation"]) != COMPLETION_GATE_SHA256:
        raise Wave2Stage2Error("Wave 2 activation proposal changed")
    activation = _json(paths["activation"])
    if activation.get("document_ids") != list(DOCUMENTS):
        raise Wave2Stage2Error("Wave 2 document set changed")
    if activation.get("proposed_new_hard_limit") != HARD_LIMIT:
        raise Wave2Stage2Error("Wave 2 budget binding changed")
    config = load_literature_v2_config(settings.literature_v2_config)
    validation, entries = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not validation.valid:
        raise Wave2Stage2Error("corpus manifest invalid")
    by_id = {entry.document_id: entry for entry in entries}
    document_rows: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        entry = by_id.get(document_id)
        if entry is None:
            raise Wave2Stage2Error(f"manifest entry missing: {document_id}")
        source = settings.literature_v2_corpus_root / entry.relative_path
        actual = _sha(source)
        if actual != SOURCE_SHA256[document_id] or actual != entry.sha256:
            raise Wave2Stage2Error(f"source SHA changed: {document_id}")
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        if (stage2 / "stage2_active_revision.json").exists():
            raise Wave2Stage2Error(f"unexpected prior active Stage 2: {document_id}")
        document_rows[document_id] = {
            "source_path": source.as_posix(),
            "source_sha256": actual,
            "document_type": entry.document_type.value,
            "language": entry.language.value,
            "gold": entry.gold_candidate,
            "ocr_enabled": False,
        }
    locks = sorted(
        str(path)
        for path in settings.project_root.joinpath("data/real_data/literature").rglob(
            "run.lock"
        )
    )
    if locks:
        raise Wave2Stage2Error(f"run.lock present: {locks}")
    frozen = {
        "version": f"{VERSION}-input-freeze-v1",
        "ledger": BASELINE,
        "ledger_sha256": LEDGER_SHA256,
        "routing_sha256": ROUTING_SHA256,
        "activation_proposal_sha256": COMPLETION_GATE_SHA256,
        "completion_manifest_sha256": _sha(paths["completion_manifest"]),
        "documents": document_rows,
        "document_limits": DOCUMENT_LIMITS,
        "aggregate_hard_limit": HARD_LIMIT,
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = canonical_request_payload_hash(frozen)
    return frozen


def _ledger_callback(
    paths: dict[str, Path], document_id: str
) -> tuple[Path, Callable[[dict[str, int]], None]]:
    document_dir = paths["output"] / "documents" / document_id
    ledger_path = document_dir / "document_ledger.json"

    def callback(snapshot: dict[str, int]) -> None:
        _write(
            ledger_path,
            {
                "version": f"{VERSION}-document-ledger-v1",
                "document_id": document_id,
                "usage": snapshot,
            },
        )
        cumulative = dict(BASELINE)
        for current in DOCUMENTS:
            path = paths["output"] / "documents" / current / "document_ledger.json"
            if not path.is_file():
                continue
            usage = cast(dict[str, Any], _json(path).get("usage") or {})
            for key in cumulative:
                cumulative[key] += int(usage.get(key, 0))
        for key, maximum in HARD_LIMIT.items():
            if cumulative[key] > maximum:
                raise ProviderBudgetExceeded(f"Wave 2 aggregate {key} exceeded")
        _write(
            paths["aggregate_ledger"],
            {
                "version": f"{VERSION}-aggregate-ledger-v1",
                "baseline": BASELINE,
                "cumulative": cumulative,
            },
        )

    return ledger_path, callback


def _executor(
    settings: Settings, paths: dict[str, Path], document_id: str
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, Wave2Stage2Gate]:
    document_dir = paths["output"] / "documents" / document_id
    document_dir.mkdir(parents=True, exist_ok=True)
    ledger_path, callback = _ledger_callback(paths, document_id)
    initial = (
        {
            str(key): int(value)
            for key, value in cast(dict[str, Any], _json(ledger_path).get("usage") or {}).items()
        }
        if ledger_path.is_file()
        else None
    )
    limits = DOCUMENT_LIMITS[document_id]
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
            max_billable_calls=limits["billable_calls"],
            max_input_tokens=limits["input_tokens"],
            max_output_tokens=limits["output_tokens"],
        ),
        max_transport_retry_attempts=2,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=callback,
    )
    raw = RawCapturingRoutedProvider(
        budgeted,
        capture_root=document_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    gate = Wave2Stage2Gate(
        raw,
        document_id=document_id,
        output_dir=document_dir,
        max_stage2_calls=limits["stage2_calls"],
    )
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=gate,
        policy=policy,
        settings=routed_settings,
        router=Wave2Stage2Router(policy),
    )
    return executor, budgeted, gate


def _checkpoint(paths: dict[str, Path]) -> dict[str, Any]:
    if paths["checkpoint"].is_file():
        return _json(paths["checkpoint"])
    return {
        "version": f"{VERSION}-checkpoint-v1",
        "documents": {
            document_id: {"status": "not_attempted"} for document_id in DOCUMENTS
        },
    }


def _execute_document(
    settings: Settings,
    paths: dict[str, Path],
    document_id: str,
    checkpoint: dict[str, Any],
) -> None:
    state = cast(dict[str, Any], checkpoint["documents"][document_id])
    if state.get("status") == "valid":
        return
    executor, budgeted, gate = _executor(settings, paths, document_id)
    service = Stage2PipelineService(settings, executor=executor)
    state["status"] = "running"
    _write(paths["checkpoint"], checkpoint)
    try:
        result = service.run(
            manifest_path=settings.literature_v2_manifest_path,
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=True,
            allow_real_api=True,
            budget=RealAPIBudget(
                max_billable_calls=DOCUMENT_LIMITS[document_id]["billable_calls"],
                max_input_tokens=DOCUMENT_LIMITS[document_id]["input_tokens"],
                max_output_tokens=DOCUMENT_LIMITS[document_id]["output_tokens"],
            ),
        )
        validation = validate_stage2_artifact_set(result.output_dir)
        state.update(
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
                            / document_id
                            / "raw_provider_responses"
                        ).rglob("*.json")
                    )
                ),
            }
        )
    except Exception as exc:
        state.update(
            {
                "status": "explicit_unresolved",
                "failure": f"{type(exc).__name__}: {str(exc)[:1500]}",
                "usage": budgeted.snapshot(),
                "request_counts": dict(gate.stage_counts),
            }
        )
    _write(paths["checkpoint"], checkpoint)


def run(*, preflight_only: bool = False, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = _freeze(settings, paths)
    freeze_sha = _write_once(paths["output"] / "wave2_stage2_input_freeze.json", frozen)
    approval = {
        "version": f"{VERSION}-approval-v1",
        "authorization_source": "user_full_task_authorization_2026-08-07",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "scope": "Wave 2 Stage 2 only",
        "aggregate_hard_limit": HARD_LIMIT,
        "document_limits": DOCUMENT_LIMITS,
        "provider": "deepseek",
        "mock_fallback_ocr": [0, 0, 0],
    }
    approval_sha = _write_once(paths["approval"], approval)
    if preflight_only:
        return {
            "status": "preflight_valid",
            "provider_calls_added": 0,
            "input_freeze_sha256": freeze_sha,
            "approval_sha256": approval_sha,
        }
    checkpoint = _checkpoint(paths)
    if not resume_only:
        for document_id in DOCUMENTS:
            _execute_document(settings, paths, document_id, checkpoint)
    documents = cast(dict[str, dict[str, Any]], checkpoint["documents"])
    cumulative = (
        cast(dict[str, Any], _json(paths["aggregate_ledger"]).get("cumulative"))
        if paths["aggregate_ledger"].is_file()
        else dict(BASELINE)
    )
    report = {
        "version": f"{VERSION}-report-v1",
        "status": (
            "valid"
            if all(row.get("status") == "valid" for row in documents.values())
            else "partial"
        ),
        "documents": documents,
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
            "Wave 2 Stage3A zero-call planning"
            if all(row.get("status") == "valid" for row in documents.values())
            else "Stage2 deterministic remediation"
        ),
    }
    report_sha = _write_once(paths["output"] / "wave2_stage2_execution_report.json", report)
    resume_sha: str | None = None
    if resume_only:
        resume = {
            "version": f"{VERSION}-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "terminal_documents_not_replayed": True,
            "ledger_current": cumulative,
        }
        resume_sha = _write_once(paths["output"] / "resume_proof.json", resume)
    actual_added = cast(dict[str, int], report["actual_added"])
    return {
        "status": report["status"],
        "provider_calls_added": actual_added["billable_calls"],
        "ledger_current": cumulative,
        "document_status": {
            document_id: row.get("status") for document_id, row in documents.items()
        },
        "input_freeze_sha256": freeze_sha,
        "approval_sha256": approval_sha,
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
