"""Execute the approved pre-scale R2 Stage 3A recovery frontier."""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.services.literature.production_expansion_pre_scale_r2_shared_runner import (
    DOCUMENTS,
    _actual_executor,
    _atomic,
    _capture_next,
    _run_stage,
    _sha,
    _tree_sha,
    _validation,
)
from backend.services.literature.production_expansion_r2_planner import _canonical_sha
from backend.services.literature.production_jobs import LiteratureProductionJobService
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set

VERSION = "production-expansion-pre-scale-r2-stage3a-recovery-execution-r1"
PLAN_REVISION = "stage3a-recovery-plan-r1-revision1"
OUTPUT_REVISION = "stage3a-recovery-execution-r1"
PLAN_REPORT_SHA256 = (
    "13c91bbef922d71c16fc324348359b3aa673fd9b33361023bdedcaf311c8cb6b"
)
BUDGET_PROPOSAL_SHA256 = (
    "32fb5441e2186e6fc643589a5739b52d1e3c1c13d0e1e3b254baf434786ba349"
)
REQUEST_SET_SHA256 = (
    "c446f6ac5e855a8b93912d8b80e2896fc8f465b02437856a93e0ce78da71dc4c"
)
EXECUTION_UNIT_SET_SHA256 = (
    "8fe0a53b2c69f71199d753bf7ee0d1e8bc0453ba16bddaa60b6e9fec62c30094"
)
PRIOR_CHECKPOINT_SHA256 = (
    "68dc2956574846e74945b3e1ee6c58e7e47f8de650024f4d77e7dadbfce96494"
)
BASELINE = {
    "billable_calls": 82,
    "input_tokens": 469_373,
    "output_tokens": 158_059,
    "semantic_calls": 82,
    "transport_retry_attempts": 0,
}
HARD_LIMIT = {
    "billable_calls": 120,
    "input_tokens": 806_006,
    "output_tokens": 530_795,
}
STRUCTURED_REPAIR_LIMIT = 6
TRANSPORT_RETRY_LIMIT = 6
PER_REQUEST_TRANSPORT_RETRY_LIMIT = 2


class RecoveryExecutionError(RuntimeError):
    """A frozen request, input, or budget gate changed."""


def _is_dynamic_structured_repair(
    unit: dict[str, Any], approved: dict[str, Any] | None
) -> bool:
    """Return whether a request consumes the post-frontier repair reserve."""

    return approved is None and str(unit.get("task")) == "json_repair"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _is_transport_failure(errors: list[str]) -> bool:
    allowed = (
        "DNS",
        "ConnectError",
        "ConnectTimeout",
        "TLS",
        "RemoteProtocolError",
        "connection reset",
        "ReadTimeout",
        "HTTP 408",
        "HTTP 429",
        "HTTP 500",
        "HTTP 502",
        "HTTP 503",
        "HTTP 504",
    )
    return bool(errors) and any(token in "\n".join(errors) for token in allowed)


def _preflight(settings: Settings, output: Path) -> dict[str, Any]:
    plan = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
        / PLAN_REVISION
    )
    report = plan / "report.json"
    budget = plan / "budget_proposal.json"
    units_path = plan / "remaining_extraction_units.jsonl"
    prior_checkpoint = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2/"
        "execution-r2-shared-ledger/execution_checkpoint.json"
    )
    if _sha(report) != PLAN_REPORT_SHA256:
        raise RecoveryExecutionError("approved plan report changed")
    if _sha(budget) != BUDGET_PROPOSAL_SHA256:
        raise RecoveryExecutionError("approved budget proposal changed")
    if _sha(prior_checkpoint) != PRIOR_CHECKPOINT_SHA256:
        raise RecoveryExecutionError("prior checkpoint changed")
    prior = json.loads(prior_checkpoint.read_text(encoding="utf-8"))
    if prior.get("aggregate_usage") != BASELINE:
        raise RecoveryExecutionError("approved ledger baseline changed")
    if list(settings.project_root.rglob("run.lock")):
        raise RecoveryExecutionError("run.lock present")
    units = _load_jsonl(units_path)
    if _canonical_sha([row["canonical_request_sha256"] for row in units]) != REQUEST_SET_SHA256:
        raise RecoveryExecutionError("request set changed")
    if _canonical_sha([row["execution_id"] for row in units]) != EXECUTION_UNIT_SET_SHA256:
        raise RecoveryExecutionError("execution unit set changed")
    if len(units) != 26 or len({row["cache_key"] for row in units}) != 26:
        raise RecoveryExecutionError("approved request/cache cardinality changed")
    documents: list[dict[str, Any]] = []
    jobs = LiteratureProductionJobService(settings)
    aggregate = Counter[str]()
    for document_id, job_id, profile in DOCUMENTS:
        if not validate_stage2_artifact_set(
            settings.literature_v2_stage2_root / "real" / document_id
        ).get("valid"):
            raise RecoveryExecutionError(f"Stage 2 changed: {document_id}")
        record = jobs.store.read(job_id)
        if record.document_id != document_id or record.routing_profile != profile:
            raise RecoveryExecutionError(f"job identity changed: {document_id}")
        for key in BASELINE:
            aggregate[key] += int(record.usage.get(key, 0))
        documents.append(
            {
                "document_id": document_id,
                "job_id": job_id,
                "stage2_sha256": _tree_sha(
                    settings.literature_v2_stage2_root / "real" / document_id
                ),
                "stage3a_partial_sha256": _tree_sha(
                    settings.literature_v2_stage3a_root / "real" / document_id
                ),
                "cache_sha256": _tree_sha(settings.literature_job_root / job_id / "cache"),
                "raw_sha256": _tree_sha(
                    settings.literature_job_root / job_id / "raw_provider_responses"
                ),
            }
        )
    if dict(aggregate) != BASELINE:
        raise RecoveryExecutionError(f"job ledgers do not equal baseline: {dict(aggregate)}")
    payload = {
        "version": VERSION,
        "status": "valid",
        "approved_plan_report_sha256": PLAN_REPORT_SHA256,
        "approved_budget_proposal_sha256": BUDGET_PROPOSAL_SHA256,
        "request_set_sha256": REQUEST_SET_SHA256,
        "execution_unit_set_sha256": EXECUTION_UNIT_SET_SHA256,
        "baseline": BASELINE,
        "hard_limit": HARD_LIMIT,
        "structured_repair_limit": STRUCTURED_REPAIR_LIMIT,
        "transport_retry_limit": TRANSPORT_RETRY_LIMIT,
        "units": units,
        "documents": documents,
        "provider_calls": 0,
    }
    _atomic(output / "preflight.json", payload, write_once=True)
    return payload


def _unit_matches(actual: dict[str, Any], approved: dict[str, Any]) -> bool:
    comparisons = {
        "document_id": actual.get("document_id") == approved.get("document_id"),
        "request": actual.get("canonical_request_sha256")
        == approved.get("canonical_request_sha256"),
        "cache": actual.get("cache_key") == approved.get("cache_key"),
        "model": actual.get("model") == approved.get("model"),
        "tier": actual.get("model_tier") == approved.get("model_tier"),
        "thinking": actual.get("thinking_mode") == approved.get("thinking_mode"),
        "reasoning": actual.get("reasoning_effort") == approved.get("reasoning_effort"),
        "output": int(actual.get("configured_max_output_tokens") or 0)
        == int(approved.get("configured_max_output_tokens") or 0),
        "input": int(actual.get("serialized_input_tokens") or 0)
        == int(approved.get("serialized_input_tokens") or 0),
    }
    return all(comparisons.values())


def run() -> dict[str, Any]:
    settings = Settings().model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 0,
        }
    )
    if not settings.deepseek_api_key:
        raise RecoveryExecutionError("DEEPSEEK_API_KEY is required")
    output = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
        / OUTPUT_REVISION
    )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "execution_checkpoint.json").is_file():
        preflight = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
        if preflight.get("hard_limit") != HARD_LIMIT:
            raise RecoveryExecutionError("persisted hard limit changed")
        if list(settings.project_root.rglob("run.lock")):
            raise RecoveryExecutionError("run.lock present during resume")
    else:
        preflight = _preflight(settings, output)
    approved_by_sha = {
        str(row["canonical_request_sha256"]): row for row in preflight["units"]
    }
    jobs = LiteratureProductionJobService(settings)
    state_path = output / "execution_checkpoint.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "version": VERSION,
            "aggregate_usage": BASELINE,
            "documents": {document_id: {"status": "running"} for document_id, _, _ in DOCUMENTS},
            "attempts": [],
            "formal_request_shas_attempted": [],
            "structured_repair_request_shas": [],
            "transport_retry_attempts": 0,
            "waves_completed": 0,
        }
        _atomic(state_path, state)

    while any(row.get("status") == "running" for row in state["documents"].values()):
        if int(state["aggregate_usage"]["billable_calls"]) >= HARD_LIMIT["billable_calls"]:
            for document_id, row in state["documents"].items():
                if row.get("status") == "running":
                    state["documents"][document_id] = {
                        "status": "budget_blocked",
                        "reason": "aggregate call hard limit exhausted",
                    }
            _atomic(state_path, state)
            break
        progressed = False
        wave_number = int(state["waves_completed"]) + 1
        wave_root = output / "waves" / f"wave-{wave_number:03d}"
        for document_id, job_id, profile in DOCUMENTS:
            if state["documents"][document_id].get("status") != "running":
                continue
            try:
                unit, complete = _capture_next(
                    settings,
                    document_id=document_id,
                    job_id=job_id,
                    profile=profile,
                    stage="stage3a",
                )
            except Exception as exc:
                state["documents"][document_id] = {
                    "status": "validation_blocked",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                _atomic(state_path, state)
                progressed = True
                continue
            if complete:
                state["documents"][document_id] = {"status": "stage3a_valid"}
                _atomic(state_path, state)
                progressed = True
                continue
            if unit is None:
                state["documents"][document_id] = {
                    "status": "validation_blocked",
                    "error": "no provider boundary and Stage3A invalid",
                }
                _atomic(state_path, state)
                progressed = True
                continue

            request_sha = str(unit["canonical_request_sha256"])
            approved = approved_by_sha.get(request_sha)
            # A JSON-repair task can itself be one of the explicitly approved
            # frontier units.  Only an unplanned repair generated after a
            # frontier response consumes the dynamic structured-repair pool.
            is_structured_repair = _is_dynamic_structured_repair(unit, approved)
            if approved is not None:
                if not _unit_matches(unit, approved):
                    raise RecoveryExecutionError(
                        f"approved request identity changed: {request_sha}"
                    )
                request_class = "formal_frontier"
            elif is_structured_repair:
                repair_shas = set(state["structured_repair_request_shas"])
                if request_sha not in repair_shas and len(repair_shas) >= STRUCTURED_REPAIR_LIMIT:
                    state["documents"][document_id] = {
                        "status": "validation_blocked",
                        "reason": "structured repair reserve exhausted",
                        "request_sha256": request_sha,
                    }
                    _atomic(state_path, state)
                    progressed = True
                    continue
                request_class = "structured_repair"
            else:
                state["documents"][document_id] = {
                    "status": "awaiting_next_zero_call_plan",
                    "next_request_sha256": request_sha,
                    "next_task": unit.get("task"),
                }
                _atomic(state_path, state)
                progressed = True
                continue

            prior_attempts = [
                row for row in state["attempts"] if row["request_sha256"] == request_sha
            ]
            transport_retries_for_request = sum(
                row.get("attempt_class") == "transport_retry" for row in prior_attempts
            )
            if prior_attempts:
                if prior_attempts[-1].get("status") != "transport_failed":
                    state["documents"][document_id] = {
                        "status": "validation_blocked",
                        "reason": "non-transport request repeated",
                        "request_sha256": request_sha,
                    }
                    _atomic(state_path, state)
                    progressed = True
                    continue
                if (
                    int(state["transport_retry_attempts"]) >= TRANSPORT_RETRY_LIMIT
                    or transport_retries_for_request >= PER_REQUEST_TRANSPORT_RETRY_LIMIT
                ):
                    state["documents"][document_id] = {
                        "status": "transport_blocked",
                        "request_sha256": request_sha,
                        "attempts": len(prior_attempts),
                    }
                    _atomic(state_path, state)
                    progressed = True
                    continue
                wait_seconds = 3 if transport_retries_for_request == 0 else 10
                time.sleep(wait_seconds)
                attempt_class = "transport_retry"
            else:
                wait_seconds = 0
                attempt_class = request_class

            usage_before = dict(state["aggregate_usage"])
            if usage_before["billable_calls"] + 1 > HARD_LIMIT["billable_calls"]:
                state["documents"][document_id] = {"status": "budget_blocked"}
                _atomic(state_path, state)
                progressed = True
                continue
            if (
                usage_before["input_tokens"] + int(unit["serialized_input_tokens"])
                > HARD_LIMIT["input_tokens"]
                or usage_before["output_tokens"]
                + int(unit["configured_max_output_tokens"])
                > HARD_LIMIT["output_tokens"]
            ):
                state["documents"][document_id] = {
                    "status": "budget_blocked",
                    "request_sha256": request_sha,
                }
                _atomic(state_path, state)
                progressed = True
                continue

            _atomic(
                wave_root / f"{document_id}_{request_sha[:12]}_materialization.json",
                {
                    "version": VERSION,
                    "wave": wave_number,
                    "request_class": request_class,
                    "attempt_class": attempt_class,
                    "wait_seconds": wait_seconds,
                    "unit": unit,
                    "usage_before": usage_before,
                    "provider_calls_during_materialization": 0,
                },
                write_once=True,
            )
            executor, budgeted, exact = _actual_executor(
                settings,
                document_id=document_id,
                job_id=job_id,
                profile=profile,
                unit=unit,
                aggregate_usage=usage_before,
                wave_root=wave_root,
                hard_limit=HARD_LIMIT,
            )
            result = _run_stage(
                settings,
                document_id=document_id,
                job_root=settings.literature_job_root / job_id,
                stage="stage3a",
                executor=executor,
                budget=budgeted.budget,
            )
            usage_after = budgeted.snapshot()
            if not exact.attempted:
                raise RecoveryExecutionError("frozen request was not attempted")
            delta = {
                key: int(usage_after[key]) - int(usage_before.get(key, 0))
                for key in usage_after
            }
            record = jobs.store.read(job_id)
            jobs.store.update(
                job_id,
                usage={
                    key: int(record.usage.get(key, 0)) + int(delta[key])
                    for key in usage_after
                },
            )
            raw_available = any(
                request_sha == row.get("canonical_request_sha256")
                for path in (
                    settings.literature_job_root / job_id / "raw_provider_responses"
                ).rglob("*.json")
                for row in [json.loads(path.read_text(encoding="utf-8"))]
            )
            cache_path = (
                settings.literature_job_root
                / job_id
                / "cache"
                / f"{unit['cache_key']}.json"
            )
            if cache_path.is_file():
                status = "provider_completed"
            elif raw_available:
                status = "provider_response_captured"
            elif _is_transport_failure(result.report.errors):
                status = "transport_failed"
            else:
                status = "provider_failed"
            terminal = {
                "attempt_id": f"ATTEMPT-{len(state['attempts']) + 1:04d}",
                "execution_id": unit["execution_id"],
                "document_id": document_id,
                "request_sha256": request_sha,
                "cache_key": unit["cache_key"],
                "request_class": request_class,
                "attempt_class": attempt_class,
                "wait_seconds": wait_seconds,
                "status": status,
                "usage_delta": delta,
                "aggregate_usage_after": usage_after,
                "stage_report_status": result.report.status,
                "stage_errors": result.report.errors,
                "raw_response_available": raw_available,
                "success_cache_available": cache_path.is_file(),
                "recorded_at": datetime.now(UTC).isoformat(),
            }
            _atomic(
                wave_root / f"{document_id}_{request_sha[:12]}_result.json",
                terminal,
                write_once=True,
            )
            state["aggregate_usage"] = usage_after
            state["attempts"].append(terminal)
            if approved is not None and request_sha not in state["formal_request_shas_attempted"]:
                state["formal_request_shas_attempted"].append(request_sha)
            if is_structured_repair and request_sha not in state["structured_repair_request_shas"]:
                state["structured_repair_request_shas"].append(request_sha)
            if attempt_class == "transport_retry":
                state["transport_retry_attempts"] += 1
            state["waves_completed"] = wave_number
            _atomic(state_path, state)
            progressed = True

        if not progressed:
            break

    validations = {
        document_id: _validation(settings, document_id, "stage3a")
        for document_id, _, _ in DOCUMENTS
    }
    report = {
        "version": VERSION,
        "status": (
            "frontier_completed"
            if len(state["formal_request_shas_attempted"]) == len(approved_by_sha)
            else "frontier_completed_with_blocks"
        ),
        "request_set_sha256": REQUEST_SET_SHA256,
        "execution_unit_set_sha256": EXECUTION_UNIT_SET_SHA256,
        "aggregate_usage": state["aggregate_usage"],
        "hard_limit": HARD_LIMIT,
        "formal_requests": {
            "approved": len(approved_by_sha),
            "attempted": len(state["formal_request_shas_attempted"]),
        },
        "structured_repairs": len(state["structured_repair_request_shas"]),
        "transport_retries": state["transport_retry_attempts"],
        "attempt_status": dict(Counter(row["status"] for row in state["attempts"])),
        "documents": state["documents"],
        "stage3a_validations": validations,
        "provider_calls_added": int(state["aggregate_usage"]["billable_calls"]) - 82,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "next_stage_authorized": False,
    }
    _atomic(output / "execution_report.json", report)
    return {"output_dir": output.as_posix(), "report": report}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
