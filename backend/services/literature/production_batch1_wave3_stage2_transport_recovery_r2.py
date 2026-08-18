"""Resume Wave 3 Stage 2 after a response-free transport failure."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor, canonical_request_payload_hash
from backend.llm.routing.models import RouteDecision, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_batch1_wave3_stage2_execution_r1 import (
    DOCUMENT_ID,
    HARD_LIMIT,
    SOURCE_SHA256,
    Wave3Stage2Error,
    Wave3Stage2Gate,
    Wave3Stage2Router,
    _json,
    _sha,
    _write,
    _write_once,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)

VERSION = "production-batch1-wave3-stage2-transport-recovery-r2"
R1_VERSION = "production-batch1-wave3-stage2-execution-r1"
R1_REPORT_SHA256 = "549c029c6504d30c2cbbff9fc249b0343e20246c1d67a6c79ba7a713f918cd67"
R1_REQUEST_SHA256 = "fed800fbd0094f7b4624dd21019291c4d8cc6cf814e68665711a4a4435decd78"
R1_CACHE_KEY = "528a3cbff60b7966cc9bd8c916de4f86cf4f616d0456a0e60b0b42561d0ece04"
BASELINE = {
    "billable_calls": 374,
    "input_tokens": 3_591_246,
    "output_tokens": 730_205,
}
REMAINING_LIMIT = {
    "billable_calls": HARD_LIMIT["billable_calls"] - BASELINE["billable_calls"],
    "input_tokens": HARD_LIMIT["input_tokens"] - BASELINE["input_tokens"],
    "output_tokens": HARD_LIMIT["output_tokens"] - BASELINE["output_tokens"],
}


class Wave3Stage2TransportRecoveryError(Wave3Stage2Error):
    """The transport recovery contract changed or could not close Stage 2."""


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    r1 = scale / R1_VERSION
    output = scale / VERSION
    return {
        "r1": r1,
        "r1_report": r1 / "wave3_stage2_execution_report.json",
        "r1_checkpoint": r1 / "wave3_stage2_checkpoint.json",
        "r1_request": r1
        / "documents"
        / DOCUMENT_ID
        / "concrete_requests"
        / "001"
        / "concrete_execution_plan.json",
        "output": output,
        "ledger": output / "wave3_stage2_r2_aggregate_ledger.json",
        "checkpoint": output / "wave3_stage2_r2_checkpoint.json",
    }


class RecoveryGate(Wave3Stage2Gate):
    """Require the first R2 payload to be the exact response-free R1 payload."""

    def bind_execution(
        self,
        *,
        context: TaskContext,
        decision: RouteDecision,
        canonical_request_sha256: str,
        cache_key: str,
    ) -> None:
        if not self.requests and (
            canonical_request_sha256 != R1_REQUEST_SHA256 or cache_key != R1_CACHE_KEY
        ):
            raise Wave3Stage2TransportRecoveryError(
                "transport replay request identity changed"
            )
        super().bind_execution(
            context=context,
            decision=decision,
            canonical_request_sha256=canonical_request_sha256,
            cache_key=cache_key,
        )


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    if _sha(paths["r1_report"]) != R1_REPORT_SHA256:
        raise Wave3Stage2TransportRecoveryError("R1 report changed")
    r1_report = _json(paths["r1_report"])
    if r1_report.get("ledger_current") != BASELINE:
        raise Wave3Stage2TransportRecoveryError("R1 ledger baseline changed")
    checkpoint = _json(paths["r1_checkpoint"])
    if checkpoint.get("status") != "explicit_unresolved":
        raise Wave3Stage2TransportRecoveryError("R1 is not transport-unresolved")
    usage = cast(dict[str, Any], checkpoint.get("usage") or {})
    if usage != {
        "billable_calls": 3,
        "input_tokens": 17_171,
        "output_tokens": 0,
        "semantic_calls": 1,
        "transport_retry_attempts": 2,
    }:
        raise Wave3Stage2TransportRecoveryError("R1 transport usage changed")
    request = _json(paths["r1_request"])
    if request.get("request_sha256") != R1_REQUEST_SHA256:
        raise Wave3Stage2TransportRecoveryError("R1 request SHA changed")
    if request.get("cache_key") != R1_CACHE_KEY:
        raise Wave3Stage2TransportRecoveryError("R1 cache key changed")
    r1_raw = list(
        (paths["r1"] / "documents" / DOCUMENT_ID / "raw_provider_responses").rglob(
            "*.json"
        )
    )
    r1_cache = list((paths["r1"] / "documents" / DOCUMENT_ID / "cache").glob("*.json"))
    if r1_raw or r1_cache:
        raise Wave3Stage2TransportRecoveryError(
            "response-free R1 unexpectedly has raw or success-cache artifacts"
        )
    source = next(
        path
        for path in settings.literature_v2_corpus_root.rglob("*")
        if path.is_file() and _sha(path) == SOURCE_SHA256
    )
    locks = sorted(
        path.as_posix()
        for path in settings.project_root.joinpath("data/real_data/literature").rglob(
            "run.lock"
        )
    )
    if locks:
        raise Wave3Stage2TransportRecoveryError(f"run.lock present: {locks}")
    value = {
        "version": f"{VERSION}-input-freeze-v1",
        "document_id": DOCUMENT_ID,
        "source_path": source.as_posix(),
        "source_sha256": SOURCE_SHA256,
        "r1_report_sha256": R1_REPORT_SHA256,
        "r1_request_sha256": R1_REQUEST_SHA256,
        "r1_cache_key": R1_CACHE_KEY,
        "r1_raw_capture_count": 0,
        "r1_success_cache_count": 0,
        "ledger": BASELINE,
        "remaining_limit": REMAINING_LIMIT,
        "cumulative_hard_limit": HARD_LIMIT,
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    value["input_freeze_sha256"] = canonical_request_payload_hash(value)
    return value


def _ledger_callback(paths: dict[str, Path]) -> Callable[[dict[str, int]], None]:
    def callback(snapshot: dict[str, int]) -> None:
        cumulative = {
            key: BASELINE[key] + int(snapshot.get(key, 0)) for key in BASELINE
        }
        for key, maximum in HARD_LIMIT.items():
            if cumulative[key] > maximum:
                raise ProviderBudgetExceeded(f"Wave 3 aggregate {key} exceeded")
        _write(
            paths["ledger"],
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
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, RecoveryGate]:
    document_dir = paths["output"] / "documents" / DOCUMENT_ID
    document_dir.mkdir(parents=True, exist_ok=True)
    prior_usage = None
    if paths["ledger"].is_file():
        prior_usage = {
            str(key): int(value)
            for key, value in cast(
                dict[str, Any], _json(paths["ledger"]).get("incremental") or {}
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
            max_billable_calls=REMAINING_LIMIT["billable_calls"],
            max_input_tokens=REMAINING_LIMIT["input_tokens"],
            max_output_tokens=REMAINING_LIMIT["output_tokens"],
        ),
        max_transport_retry_attempts=1,
        preserve_max_output_tokens=True,
        initial_usage=prior_usage,
        on_snapshot=_ledger_callback(paths),
    )
    raw = RawCapturingRoutedProvider(
        budgeted,
        capture_root=document_dir / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    gate = RecoveryGate(raw, output_dir=document_dir)
    policy = load_routing_policy(routed_settings)
    return (
        RoutedExecutor(
            provider=gate,
            policy=policy,
            settings=routed_settings,
            router=Wave3Stage2Router(policy),
        ),
        budgeted,
        gate,
    )


def run(*, preflight_only: bool = False, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = _freeze(settings, paths)
    freeze_sha = _write_once(paths["output"] / "wave3_stage2_r2_input_freeze.json", frozen)
    if preflight_only:
        return {
            "status": "preflight_valid",
            "provider_calls_added": 0,
            "input_freeze_sha256": freeze_sha,
            "remaining_limit": REMAINING_LIMIT,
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
                    max_billable_calls=REMAINING_LIMIT["billable_calls"],
                    max_input_tokens=REMAINING_LIMIT["input_tokens"],
                    max_output_tokens=REMAINING_LIMIT["output_tokens"],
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
        cast(dict[str, Any], _json(paths["ledger"]).get("cumulative"))
        if paths["ledger"].is_file()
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
        "r1_failed_attempts_preserved": 3,
        "next_gate": (
            "Wave 3 Stage3A zero-call planning"
            if checkpoint.get("status") == "valid"
            else "Wave 3 Stage2 blocked matrix"
        ),
    }
    report_sha = _write_once(paths["output"] / "wave3_stage2_r2_report.json", report)
    resume_sha: str | None = None
    if resume_only:
        if checkpoint.get("status") != "valid":
            raise Wave3Stage2TransportRecoveryError("cannot resume invalid Stage 2")
        resume_sha = _write_once(
            paths["output"] / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "provider_calls_added": 0,
                "ledger_current": cumulative,
                "request_set_sha256": checkpoint.get("request_set_sha256"),
                "terminal_document_not_replayed": True,
            },
        )
    return {
        "status": report["status"],
        "provider_calls_added": report["actual_added"]["billable_calls"],
        "ledger_current": cumulative,
        "input_freeze_sha256": freeze_sha,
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
