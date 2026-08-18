"""Resume Production Batch 1 Wave 2 Stage 2 from the R1 content cache.

R2 is deliberately narrow: it may spend only the unused portion of the
already-approved Wave 2 Stage 2 envelope.  Successful R1 requests are loaded
from the R1 content-addressed cache and are never re-billed.
"""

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
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    HARD_LIMIT,
    SOURCE_SHA256,
    Wave2Stage2Error,
    Wave2Stage2Gate,
    Wave2Stage2Router,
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

VERSION = "production-batch1-wave2-stage2-remediation-r2"
R1_VERSION = "production-batch1-wave2-stage2-execution-r1"
R1_REPORT_SHA256 = "5e53d4c8269bd88cdfded6aaa94ef668caf7a95d8f87cc4ba9699cca424ea7c1"
BASELINE = {
    "billable_calls": 331,
    "input_tokens": 3_284_249,
    "output_tokens": 667_927,
}
REMAINING_LIMITS = {
    "LIT-9F629C04BE48": {
        "billable_calls": 6,
        "input_tokens": 120_000,
        "output_tokens": 14_000,
    },
    "LIT-C4E98A769737": {
        "billable_calls": 6,
        "input_tokens": 120_000,
        "output_tokens": 14_000,
    },
    "PAT-EC67F2823834": {
        "billable_calls": 3,
        "input_tokens": 60_000,
        "output_tokens": 9_535,
    },
}


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    output = scale / VERSION
    r1 = scale / R1_VERSION
    return {
        "output": output,
        "r1": r1,
        "r1_report": r1 / "wave2_stage2_execution_report.json",
        "r1_ledger": r1 / "wave2_stage2_aggregate_ledger.json",
        "checkpoint": output / "wave2_stage2_r2_checkpoint.json",
        "ledger": output / "wave2_stage2_r2_aggregate_ledger.json",
    }


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    if _sha(paths["r1_report"]) != R1_REPORT_SHA256:
        raise Wave2Stage2Error("R1 execution report changed")
    r1_ledger = cast(dict[str, Any], _json(paths["r1_ledger"]).get("cumulative"))
    if r1_ledger != BASELINE:
        raise Wave2Stage2Error("R2 ledger baseline changed")
    rows: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        source = next(
            path
            for path in settings.literature_v2_corpus_root.rglob("*")
            if path.is_file() and _sha(path) == SOURCE_SHA256[document_id]
        )
        r1_doc = paths["r1"] / "documents" / document_id
        cache_files = sorted((r1_doc / "cache").glob("*.json"))
        raw_files = sorted((r1_doc / "raw_provider_responses").rglob("*.json"))
        if not cache_files or not raw_files:
            raise Wave2Stage2Error(f"R1 reusable results missing: {document_id}")
        rows[document_id] = {
            "source_path": source.as_posix(),
            "source_sha256": _sha(source),
            "r1_cache_count": len(cache_files),
            "r1_cache_set_sha256": canonical_request_payload_hash(
                [[path.name, _sha(path)] for path in cache_files]
            ),
            "r1_raw_capture_count": len(raw_files),
            "r1_raw_set_sha256": canonical_request_payload_hash(
                [[path.relative_to(r1_doc).as_posix(), _sha(path)] for path in raw_files]
            ),
        }
    locks = sorted(
        path.as_posix()
        for path in settings.project_root.joinpath("data/real_data/literature").rglob(
            "run.lock"
        )
    )
    if locks:
        raise Wave2Stage2Error(f"run.lock present: {locks}")
    value = {
        "version": f"{VERSION}-input-freeze-v1",
        "r1_report_sha256": R1_REPORT_SHA256,
        "r1_ledger": BASELINE,
        "aggregate_hard_limit": HARD_LIMIT,
        "remaining_document_limits": REMAINING_LIMITS,
        "documents": rows,
        "run_locks": [],
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    value["input_freeze_sha256"] = canonical_request_payload_hash(value)
    return value


def _ledger_callback(
    paths: dict[str, Path], document_id: str
) -> tuple[Path, Callable[[dict[str, int]], None]]:
    ledger_path = paths["output"] / "documents" / document_id / "document_ledger.json"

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
            paths["ledger"],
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
    _, callback = _ledger_callback(paths, document_id)
    limits = REMAINING_LIMITS[document_id]
    routed_settings = settings.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            # This is the critical R2 reuse binding.
            "deepseek_routing_cache_dir": paths["r1"]
            / "documents"
            / document_id
            / "cache",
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
        max_transport_retry_attempts=1,
        preserve_max_output_tokens=True,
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
        max_stage2_calls=limits["billable_calls"],
    )
    policy = load_routing_policy(routed_settings)
    return (
        RoutedExecutor(
            provider=gate,
            policy=policy,
            settings=routed_settings,
            router=Wave2Stage2Router(policy),
        ),
        budgeted,
        gate,
    )


def run(*, preflight_only: bool = False, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = _freeze(settings, paths)
    freeze_sha = _write_once(paths["output"] / "input_freeze.json", frozen)
    approval = {
        "version": f"{VERSION}-approval-v1",
        "authorization_source": "user_complete_all_tasks_2026-08-08",
        "scope": "Wave 2 Stage 2 unused approved envelope only",
        "r1_report_sha256": R1_REPORT_SHA256,
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "baseline": BASELINE,
        "aggregate_hard_limit": HARD_LIMIT,
        "remaining_document_limits": REMAINING_LIMITS,
    }
    approval_sha = _write_once(paths["output"] / "budget_approval.json", approval)
    if preflight_only:
        return {
            "status": "preflight_valid",
            "provider_calls_added": 0,
            "input_freeze_sha256": freeze_sha,
            "approval_sha256": approval_sha,
        }
    checkpoint = (
        _json(paths["checkpoint"])
        if paths["checkpoint"].is_file()
        else {
            "version": f"{VERSION}-checkpoint-v1",
            "documents": {item: {"status": "not_attempted"} for item in DOCUMENTS},
        }
    )
    if not resume_only:
        checkpoint_documents = cast(
            dict[str, dict[str, Any]], checkpoint["documents"]
        )
        for document_id in DOCUMENTS:
            state = checkpoint_documents[document_id]
            if state.get("status") == "valid":
                continue
            executor, budgeted, gate = _executor(settings, paths, document_id)
            result = Stage2PipelineService(settings, executor=executor).run(
                manifest_path=settings.literature_v2_manifest_path,
                document_id=document_id,
                mode="real",
                stop_after="classification",
                resume=True,
                allow_real_api=True,
                budget=RealAPIBudget(
                    max_billable_calls=REMAINING_LIMITS[document_id]["billable_calls"],
                    max_input_tokens=REMAINING_LIMITS[document_id]["input_tokens"],
                    max_output_tokens=REMAINING_LIMITS[document_id]["output_tokens"],
                ),
            )
            validation = validate_stage2_artifact_set(result.output_dir)
            state.update(
                {
                    "status": "valid" if validation.get("valid") else "explicit_unresolved",
                    "stage2_status": result.report.status,
                    "output_dir": result.output_dir.as_posix(),
                    "validation": validation,
                    "new_usage": budgeted.snapshot(),
                    "new_request_counts": dict(gate.stage_counts),
                    "new_raw_capture_count": len(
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
            _write(paths["checkpoint"], checkpoint)
    current = (
        cast(dict[str, Any], _json(paths["ledger"]).get("cumulative"))
        if paths["ledger"].is_file()
        else dict(BASELINE)
    )
    documents = cast(dict[str, dict[str, Any]], checkpoint["documents"])
    actual_added = {
        key: int(current[key]) - BASELINE[key] for key in BASELINE
    }
    report = {
        "version": f"{VERSION}-report-v1",
        "status": (
            "valid"
            if all(row.get("status") == "valid" for row in documents.values())
            else "partial"
        ),
        "documents": documents,
        "baseline": BASELINE,
        "ledger_current": current,
        "actual_added": actual_added,
        "provider_mock_fallback_ocr_added": [
            actual_added["billable_calls"],
            0,
            0,
            0,
        ],
    }
    report_sha = _write_once(paths["output"] / "execution_report.json", report)
    resume_sha = None
    if resume_only:
        resume_sha = _write_once(
            paths["output"] / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "provider_calls_added": 0,
                "ledger": current,
                "report_sha256": report_sha,
            },
        )
    return {
        "status": report["status"],
        "provider_calls_added": actual_added["billable_calls"],
        "ledger_current": current,
        "document_status": {key: value.get("status") for key, value in documents.items()},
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
            run(
                preflight_only=args.preflight_only,
                resume_only=args.resume_only,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
