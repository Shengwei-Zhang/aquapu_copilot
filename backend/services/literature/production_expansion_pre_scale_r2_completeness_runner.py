"""Execute the approved pre-scale R2 Stage 3A completeness frontier."""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.policies import load_routing_policy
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
from backend.services.literature.production_expansion_pre_scale_r2_stage3a_recovery_runner import (
    RecoveryExecutionError,
    _is_dynamic_structured_repair,
    _is_transport_failure,
    _load_jsonl,
    _unit_matches,
)
from backend.services.literature.production_expansion_r2_planner import (
    _canonical_sha,
    _PlanningProvider,
    _raw_replay_map,
)
from backend.services.literature.production_jobs import (
    LiteratureProductionJobService,
    _ProductionProfileRouter,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set

VERSION = "production-expansion-pre-scale-r2-stage3a-completeness-execution-r1"
PLAN_REVISION = "stage3a-completeness-plan-r1"
OUTPUT_REVISION = "stage3a-completeness-execution-r1"
PLAN_REPORT_SHA256 = (
    "fc2b406ebee914a7a1510b46ab64b2c60780f51c733a8d7f84516dc7f40ab324"
)
BUDGET_PROPOSAL_SHA256 = (
    "1476dab01ac94a76cb4eb45dfcee1a7f71315971fada8d3a283adea3d67b349f"
)
EXECUTION_UNITS_SHA256 = (
    "669b3f7be78d09cad07b3a99feb382f646ea844327ec98c8469c8254a433bcc7"
)
REQUEST_SET_SHA256 = (
    "b4a5d6e10eaca2a29c665a62345e3278236218ed7227c9ce82d93e9d30d0663b"
)
EXECUTION_UNIT_SET_SHA256 = (
    "ead3c5fed15faf2068a8c5aa6fc66d3f0c8d82766d30c2c4572e7f34a7f78bcc"
)
RECOVERY_CHECKPOINT_SHA256 = (
    "4a8b7db8ae5c74264257cea58f5214acb2bc49bab0362cde3317394835c462cd"
)
RECOVERY_REPORT_REVISION_SHA256 = (
    "0bed49ea2ed65ecd46025cb0a91c034b6528f0372a7063428f4b0fd0d48bedd0"
)
BASELINE = {
    "billable_calls": 109,
    "input_tokens": 706_179,
    "output_tokens": 208_899,
    "semantic_calls": 109,
    "transport_retry_attempts": 0,
}
HARD_LIMIT = {
    "billable_calls": 133,
    "input_tokens": 1_229_038,
    "output_tokens": 405_507,
}
STRUCTURED_REPAIR_LIMIT = 2
TRANSPORT_RETRY_LIMIT = 3
PER_REQUEST_TRANSPORT_RETRY_LIMIT = 2
COMPLETED_DOCUMENT = "LIT-04E2B784D659"


def _preflight(settings: Settings, output: Path) -> dict[str, Any]:
    root = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
    )
    plan = root / PLAN_REVISION
    recovery = root / "stage3a-recovery-execution-r1"
    report_path = plan / "plan_report.json"
    budget_path = plan / "budget_proposal.json"
    units_path = plan / "completeness_units.jsonl"
    checkpoint_path = recovery / "execution_checkpoint.json"
    revised_report_path = recovery / "execution_report_revision1.json"
    expected = {
        report_path: PLAN_REPORT_SHA256,
        budget_path: BUDGET_PROPOSAL_SHA256,
        units_path: EXECUTION_UNITS_SHA256,
        checkpoint_path: RECOVERY_CHECKPOINT_SHA256,
        revised_report_path: RECOVERY_REPORT_REVISION_SHA256,
    }
    for path, digest in expected.items():
        if _sha(path) != digest:
            raise RecoveryExecutionError(f"approved artifact changed: {path}")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("aggregate_usage") != BASELINE:
        raise RecoveryExecutionError("approved ledger baseline changed")
    if list(settings.project_root.rglob("run.lock")):
        raise RecoveryExecutionError("run.lock present")
    units = _load_jsonl(units_path)
    if _canonical_sha([row["canonical_request_sha256"] for row in units]) != REQUEST_SET_SHA256:
        raise RecoveryExecutionError("completeness request set changed")
    if _canonical_sha([row["execution_id"] for row in units]) != EXECUTION_UNIT_SET_SHA256:
        raise RecoveryExecutionError("completeness execution unit set changed")
    if len(units) != 19 or len({row["cache_key"] for row in units}) != 19:
        raise RecoveryExecutionError("request/cache cardinality changed")

    jobs = LiteratureProductionJobService(settings)
    aggregate = Counter[str]()
    documents: list[dict[str, Any]] = []
    for document_id, job_id, profile in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        if not validate_stage2_artifact_set(stage2).get("valid"):
            raise RecoveryExecutionError(f"Stage 2 changed: {document_id}")
        record = jobs.store.read(job_id)
        if record.document_id != document_id or record.routing_profile != profile:
            raise RecoveryExecutionError(f"job identity changed: {document_id}")
        for key in BASELINE:
            aggregate[key] += int(record.usage.get(key, 0))
        stage3a_valid = _validation(settings, document_id, "stage3a").get("valid") is True
        if document_id == COMPLETED_DOCUMENT and not stage3a_valid:
            raise RecoveryExecutionError("completed Stage 3A document became invalid")
        documents.append(
            {
                "document_id": document_id,
                "job_id": job_id,
                "routing_profile": profile,
                "stage2_sha256": _tree_sha(stage2),
                "stage3a_sha256": _tree_sha(
                    settings.literature_v2_stage3a_root / "real" / document_id
                ),
                "cache_sha256": _tree_sha(settings.literature_job_root / job_id / "cache"),
                "raw_sha256": _tree_sha(
                    settings.literature_job_root / job_id / "raw_provider_responses"
                ),
                "stage3a_valid": stage3a_valid,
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


def _resume_proof(settings: Settings) -> dict[str, Any]:
    jobs = LiteratureProductionJobService(settings)
    before = {
        "stage3a": {
            document_id: _tree_sha(
                settings.literature_v2_stage3a_root / "real" / document_id
            )
            for document_id, _, _ in DOCUMENTS
        },
        "usage": {
            document_id: jobs.store.read(job_id).usage
            for document_id, job_id, _ in DOCUMENTS
        },
    }
    results: dict[str, Any] = {}
    for document_id, job_id, profile in DOCUMENTS:
        job_root = settings.literature_job_root / job_id
        provider = _PlanningProvider(_raw_replay_map(job_root / "raw_provider_responses"))
        executor = RoutedExecutor(
            provider=provider,
            policy=load_routing_policy(settings),
            settings=settings,
            router=_ProductionProfileRouter(settings, profile),
        )
        result = _run_stage(
            settings,
            document_id=document_id,
            job_root=job_root,
            stage="stage3a",
            executor=executor,
            budget=RealAPIBudget(
                max_billable_calls=999,
                max_input_tokens=999_999_999,
                max_output_tokens=999_999_999,
            ),
        )
        if provider.provider_calls or provider.captured:
            raise RecoveryExecutionError(f"resume reached provider: {document_id}")
        results[document_id] = {
            "resumed": result.resumed,
            "valid": _validation(settings, document_id, "stage3a").get("valid") is True,
            "provider_calls_added": 0,
        }
    after = {
        "stage3a": {
            document_id: _tree_sha(
                settings.literature_v2_stage3a_root / "real" / document_id
            )
            for document_id, _, _ in DOCUMENTS
        },
        "usage": {
            document_id: jobs.store.read(job_id).usage
            for document_id, job_id, _ in DOCUMENTS
        },
    }
    return {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": all(row["resumed"] for row in results.values()),
        "provider_calls_added": 0,
        "documents": results,
        "stage3a_sha_unchanged": before["stage3a"] == after["stage3a"],
        "ledger_unchanged": before["usage"] == after["usage"],
        "before_sha256": _canonical_sha(before),
        "after_sha256": _canonical_sha(after),
    }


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
    state_path = output / "execution_checkpoint.json"
    if state_path.is_file():
        preflight = json.loads((output / "preflight.json").read_text(encoding="utf-8"))
        if preflight.get("hard_limit") != HARD_LIMIT:
            raise RecoveryExecutionError("persisted hard limit changed")
    else:
        preflight = _preflight(settings, output)
    if list(settings.project_root.rglob("run.lock")):
        raise RecoveryExecutionError("run.lock present during execution")
    approved_by_sha = {
        str(row["canonical_request_sha256"]): row for row in preflight["units"]
    }
    jobs = LiteratureProductionJobService(settings)
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "version": VERSION,
            "aggregate_usage": BASELINE,
            "documents": {
                document_id: {
                    "status": "stage3a_valid" if document_id == COMPLETED_DOCUMENT else "running"
                }
                for document_id, _, _ in DOCUMENTS
            },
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
            is_structured_repair = _is_dynamic_structured_repair(unit, approved)
            if approved is not None:
                if not _unit_matches(unit, approved):
                    raise RecoveryExecutionError(
                        f"approved request identity changed: {request_sha}"
                    )
                request_class = "formal_completeness"
            elif is_structured_repair:
                repair_shas = set(state["structured_repair_request_shas"])
                if request_sha not in repair_shas and len(repair_shas) >= STRUCTURED_REPAIR_LIMIT:
                    state["documents"][document_id] = {
                        "status": "structured_repair_blocked",
                        "request_sha256": request_sha,
                    }
                    _atomic(state_path, state)
                    progressed = True
                    continue
                request_class = "structured_repair"
            else:
                state["documents"][document_id] = {
                    "status": "awaiting_new_semantic_repair_plan",
                    "next_request_sha256": request_sha,
                    "next_task": unit.get("task"),
                }
                _atomic(state_path, state)
                progressed = True
                continue

            prior_attempts = [
                row for row in state["attempts"] if row["request_sha256"] == request_sha
            ]
            retries_for_request = sum(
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
                    or retries_for_request >= PER_REQUEST_TRANSPORT_RETRY_LIMIT
                ):
                    state["documents"][document_id] = {
                        "status": "transport_blocked",
                        "request_sha256": request_sha,
                    }
                    _atomic(state_path, state)
                    progressed = True
                    continue
                wait_seconds = 3 if retries_for_request == 0 else 10
                time.sleep(wait_seconds)
                attempt_class = "transport_retry"
            else:
                wait_seconds = 0
                attempt_class = request_class

            usage_before = dict(state["aggregate_usage"])
            if (
                usage_before["billable_calls"] + 1 > HARD_LIMIT["billable_calls"]
                or usage_before["input_tokens"] + int(unit["serialized_input_tokens"])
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
                settings.literature_job_root / job_id / "cache" / f"{unit['cache_key']}.json"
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
    all_valid = all(row.get("valid") is True for row in validations.values())
    resume = None
    if all_valid:
        resume = _resume_proof(settings)
        _atomic(output / "resume_proof.json", resume, write_once=True)
    report = {
        "version": VERSION,
        "status": "stage3a_valid" if all_valid else "completed_with_followup_required",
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
        "resume": resume,
        "provider_calls_added": int(state["aggregate_usage"]["billable_calls"])
        - BASELINE["billable_calls"],
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3b_authorized": False,
    }
    _atomic(output / "execution_report.json", report)
    return {"output_dir": output.as_posix(), "report": report}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
