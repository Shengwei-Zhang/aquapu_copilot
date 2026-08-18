"""Execute the approved six-document pre-scale validation batch.

The runner deliberately composes the production job/batch services.  It does
not introduce another extraction pipeline.  The frozen pre-scale manifest is
the authority for source identity, document order, routing profile, target
stage, and per-document/aggregate budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureBatchCreateRequest,
    LiteratureExecutionMode,
    LiteratureJobBudget,
    LiteratureJobStartRequest,
    LiteratureJobStatus,
    LiteratureTargetStage,
)
from backend.domain.literature_v2 import DocumentLanguage, DocumentType
from backend.services.literature.production_batches import (
    LiteratureProductionBatchService,
)
from backend.services.literature.production_jobs import (
    LiteratureProductionJobService,
)

VERSION = "production-expansion-pre-scale-r2-execution-r1"
PLAN_VERSION = "production-expansion-pre-scale-r2"
FROZEN_SHA256 = {
    "input_snapshot.json": "8b9ae6e03390d3e2ea012dc8bd546576169298087c91c759028896966d44172e",
    "selected_native_preflight.jsonl": (
        "d2d92bab20455cf493f09d3adaa690c804c61df8765cfc8c7992764d31e6e00f"
    ),
    "ocr_exclusions.jsonl": "6728f4f6f856978768ebb7d100cc5124a22ac78489132a20d24d0d28d4fc4dce",
    "validation_batch_manifest.json": (
        "a1347cf0a206504aa616f454636616e5b6172efc5db8516392ac820b41863c1e"
    ),
    "validation_batch_budget_proposal.json": (
        "2f534160cdf4bbda1b654a2b6e295ed5d55384fe95aa423eb937cf840f9da1b6"
    ),
    "validation_batch_stability_proof.json": (
        "c0cc65732dbe79abd903aaec354c4f5cee00c54b66e9900ba8762385df6d5f64"
    ),
    "artifact_manifest.json": "6898c5b80c55fea5d43659f1f78b2549ef51dd46af59522036876c15af8bdff3",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _atomic_write_once(path: Path, payload: Any) -> None:
    content = _json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"write-once execution artifact mismatch: {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _tree_sha(root: Path) -> str:
    rows = {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "run.lock"
    }
    return hashlib.sha256(
        json.dumps(
            rows,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _preflight(
    settings: Settings,
    plan_root: Path,
    batch_manifest: dict[str, Any],
    budget: dict[str, Any],
) -> dict[str, Any]:
    actual = {name: _sha(plan_root / name) for name in FROZEN_SHA256}
    mismatches = {
        name: {"expected": FROZEN_SHA256[name], "actual": value}
        for name, value in actual.items()
        if value != FROZEN_SHA256[name]
    }
    if mismatches:
        raise RuntimeError(f"frozen planning SHA mismatch: {mismatches}")
    if batch_manifest.get("version") != PLAN_VERSION:
        raise RuntimeError("unexpected batch manifest version")
    if batch_manifest.get("status") != "awaiting_explicit_provider_execution_approval":
        raise RuntimeError("batch manifest is not awaiting execution approval")
    if batch_manifest.get("target_stage") != "stage3b":
        raise RuntimeError("approved target stage changed")
    if budget.get("aggregate_hard_limit") != {
        "max_billable_calls": 82,
        "max_input_tokens": 982_800,
        "max_output_tokens": 172_800,
    }:
        raise RuntimeError("aggregate budget differs from approved plan")
    if list(settings.project_root.rglob("run.lock")):
        raise RuntimeError("active run.lock blocks execution")
    if not settings.deepseek_api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required")
    documents: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    for document in batch_manifest.get("documents") or []:
        source = settings.project_root / str(document["source_path"])
        actual_source_sha = _sha(source) if source.is_file() else None
        expected_source_sha = str(document["source_sha256"])
        if actual_source_sha != expected_source_sha:
            raise RuntimeError(f"source SHA mismatch: {document['document_id']}")
        if expected_source_sha in seen_sha:
            raise RuntimeError("duplicate source SHA in approved batch")
        seen_sha.add(expected_source_sha)
        documents.append(
            {
                "document_id": document["document_id"],
                "source_path": source.as_posix(),
                "source_sha256": expected_source_sha,
                "document_type": document["document_type"],
                "language": document["language"],
                "routing_profile": document["routing_profile"],
                "budget": budget["per_document_hard_limits"][document["document_id"]],
            }
        )
    if len(documents) != 6:
        raise RuntimeError("approved six-document set changed")
    return {
        "version": VERSION,
        "status": "valid",
        "frozen_sha256": actual,
        "documents": documents,
        "target_stage": "stage3b",
        "aggregate_hard_limit": budget["aggregate_hard_limit"],
        "provider": "deepseek",
        "provider_concurrency": 1,
        "pro_high": 0,
        "ocr": 0,
        "mock": 0,
        "fallback": 0,
    }


def _registration(
    service: LiteratureProductionJobService,
    document: dict[str, Any],
) -> dict[str, Any]:
    source = Path(str(document["source_path"]))
    record = service.create(
        content=source.read_bytes(),
        filename=source.name,
        title=source.stem,
        document_type=DocumentType(str(document["document_type"])),
        language=DocumentLanguage(str(document["language"])),
        rights_confirmed=True,
        document_id_override=str(document["document_id"]),
    )
    if record.status != LiteratureJobStatus.READY:
        raise RuntimeError(
            f"production registration did not pass native-text gate: "
            f"{record.document_id}={record.status.value}"
        )
    if record.source_sha256 != document["source_sha256"]:
        raise RuntimeError("registered source identity changed")
    return {
        "document_id": record.document_id,
        "job_id": record.job_id,
        "source_sha256": record.source_sha256,
        "status": record.status.value,
        "page_count": record.page_count,
        "block_count": record.block_count,
        "table_count": record.table_count,
    }


def run() -> dict[str, Any]:
    base = Settings()
    # Execution approval activates the real-provider gate only inside this
    # process.  Zero retries are safer than silently exceeding the frozen
    # document reserve; ordinary document failures remain isolated by batch.
    settings = base.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 0,
        }
    )
    plan_root = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness"
        / PLAN_VERSION
    )
    output = plan_root / "execution-r1"
    if output.exists():
        raise RuntimeError("execution-r1 already exists; use the persisted batch/job state")
    batch_manifest = json.loads(
        (plan_root / "validation_batch_manifest.json").read_text(encoding="utf-8")
    )
    budget = json.loads(
        (plan_root / "validation_batch_budget_proposal.json").read_text(
            encoding="utf-8"
        )
    )
    preflight = _preflight(settings, plan_root, batch_manifest, budget)
    _atomic_write_once(output / "execution_preflight.json", preflight)

    jobs = LiteratureProductionJobService(settings)
    registrations = [_registration(jobs, row) for row in preflight["documents"]]
    registration_by_document = {row["document_id"]: row for row in registrations}
    _atomic_write_once(output / "job_registrations.json", registrations)

    document_budgets = {
        registration_by_document[document_id]["job_id"]: LiteratureJobBudget(
            **limits
        )
        for document_id, limits in budget["per_document_hard_limits"].items()
    }
    routing_profiles = {
        registration_by_document[row["document_id"]]["job_id"]: row[
            "routing_profile"
        ]
        for row in preflight["documents"]
    }
    batches = LiteratureProductionBatchService(settings)
    batch = batches.create(
        LiteratureBatchCreateRequest(
            job_ids=[row["job_id"] for row in registrations],
            mode=LiteratureExecutionMode.DEEPSEEK,
            target_stage=LiteratureTargetStage.STAGE3B,
            aggregate_budget=LiteratureJobBudget(**budget["aggregate_hard_limit"]),
            document_budgets=document_budgets,
            document_routing_profiles=routing_profiles,
            confirm_real_api=True,
            continue_on_document_error=True,
        )
    )
    approval = {
        "version": VERSION,
        "approval_source": "user instruction: execute next step",
        "approved_scope": "six frozen documents through Stage3B",
        "batch_id": batch.batch_id,
        "jobs": registrations,
        "frozen_sha256": preflight["frozen_sha256"],
        "aggregate_hard_limit": budget["aggregate_hard_limit"],
        "per_document_hard_limits": budget["per_document_hard_limits"],
        "provider": "deepseek",
        "provider_concurrency": 1,
        "mock_fallback_ocr": [0, 0, 0],
    }
    _atomic_write_once(output / "execution_approval.json", approval)
    queued = batches.queue(batch.batch_id)
    if queued.status.value != "queued":
        raise RuntimeError("batch was not queued")
    completed = batches.run(batch.batch_id)

    document_results = []
    for item in completed.items:
        job = jobs.store.read(item.job_id)
        document_results.append(
            {
                "document_id": item.document_id,
                "job_id": item.job_id,
                "status": item.status,
                "quality_gate": item.quality_gate,
                "usage": item.usage,
                "error": item.error,
                "stage_states": [state.model_dump(mode="json") for state in job.stage_states],
                "artifacts": job.artifacts,
                "raw_response_count": sum(
                    1
                    for path in (
                        settings.literature_job_root
                        / item.job_id
                        / "raw_provider_responses"
                    ).rglob("*.json")
                    if path.is_file()
                ),
            }
        )
    report = {
        "version": VERSION,
        "status": completed.status.value,
        "batch_id": completed.batch_id,
        "aggregate_usage": completed.aggregate_usage,
        "aggregate_hard_limit": budget["aggregate_hard_limit"],
        "quality_summary": completed.quality_summary,
        "documents": document_results,
        "provider_calls": int(completed.aggregate_usage.get("billable_calls", 0)),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "next_stage_authorized": False,
    }
    _atomic_write_once(output / "execution_report.json", report)

    # Resume every successful job against validated active artifacts.  No
    # provider call is allowed because all stages through Stage3B must resolve
    # from the validated artifact sets and content-addressed checkpoints.
    resume_rows: list[dict[str, Any]] = []
    for item in completed.items:
        before = jobs.store.read(item.job_id)
        if before.status not in {
            LiteratureJobStatus.COMPLETED,
            LiteratureJobStatus.COMPLETED_WITH_ISSUES,
        }:
            resume_rows.append(
                {
                    "document_id": item.document_id,
                    "resumed": False,
                    "reason": "document_not_completed",
                }
            )
            continue
        before_artifacts = {
            key: _tree_sha(Path(value))
            for key, value in before.artifacts.items()
            if key in {"stage2", "stage3a", "stage3b"} and Path(value).is_dir()
        }
        before_usage = dict(before.usage)
        request = LiteratureJobStartRequest(
            mode=LiteratureExecutionMode.DEEPSEEK,
            target_stage=LiteratureTargetStage.STAGE3B,
            budget=before.budget,
            confirm_real_api=True,
            routing_profile=before.routing_profile,
        )
        jobs.start(item.job_id, request)
        after = jobs.run(item.job_id)
        after_artifacts = {
            key: _tree_sha(Path(value))
            for key, value in after.artifacts.items()
            if key in {"stage2", "stage3a", "stage3b"} and Path(value).is_dir()
        }
        resume_rows.append(
            {
                "document_id": item.document_id,
                "resumed": True,
                "provider_calls_added": int(after.usage.get("billable_calls", 0))
                - int(before_usage.get("billable_calls", 0)),
                "usage_unchanged": after.usage == before_usage,
                "artifact_sha_unchanged": after_artifacts == before_artifacts,
            }
        )
    resume = {
        "version": VERSION,
        "rows": resume_rows,
        "successful_resume_zero_call": all(
            (not row.get("resumed"))
            or (
                row.get("provider_calls_added") == 0
                and row.get("usage_unchanged")
                and row.get("artifact_sha_unchanged")
            )
            for row in resume_rows
        ),
    }
    _atomic_write_once(output / "resume_proof.json", resume)
    return {"report": report, "resume": resume, "output_dir": output.as_posix()}
