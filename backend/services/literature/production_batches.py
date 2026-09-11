"""Persistent, budgeted batch execution for the production Literature V2 pipeline.

The batch layer deliberately delegates every document to
``LiteratureProductionJobService``.  It adds only orchestration concerns:
write-once ordering, aggregate budget gates, document-level failure isolation,
quality summaries, and restart-safe state.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureBatchCreateRequest,
    LiteratureBatchItem,
    LiteratureBatchListResponse,
    LiteratureBatchRecord,
    LiteratureBatchStatus,
    LiteratureExecutionMode,
    LiteratureJobStartRequest,
    LiteratureJobStatus,
    LiteratureTargetStage,
)
from backend.services.literature.production_jobs import (
    LiteratureJobError,
    LiteratureProductionJobService,
)

_BATCH_STORE_LOCK = threading.RLock()
_BATCH_EXECUTION_LOCK = threading.Lock()
_STAGES = tuple(LiteratureTargetStage)


class LiteratureBatchStore:
    """Atomic JSON storage below the job root."""

    def __init__(self, settings: Settings) -> None:
        self.root = settings.literature_job_root / "batches"

    def path(self, batch_id: str) -> Path:
        if not re.fullmatch(r"BATCH-[A-F0-9]{20}", batch_id):
            raise LiteratureJobError("Invalid literature batch ID")
        return self.root / batch_id / "batch.json"

    def write(self, record: LiteratureBatchRecord) -> None:
        with _BATCH_STORE_LOCK:
            path = self.path(record.batch_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, path)

    def read(self, batch_id: str) -> LiteratureBatchRecord:
        path = self.path(batch_id)
        if not path.is_file():
            raise KeyError(batch_id)
        return LiteratureBatchRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> LiteratureBatchListResponse:
        records: list[LiteratureBatchRecord] = []
        if self.root.is_dir():
            for path in self.root.glob("BATCH-*/batch.json"):
                try:
                    records.append(
                        LiteratureBatchRecord.model_validate_json(
                            path.read_text(encoding="utf-8")
                        )
                    )
                except (OSError, ValueError):
                    continue
        records.sort(key=lambda item: item.created_at, reverse=True)
        return LiteratureBatchListResponse(total=len(records), items=records)

    def update(self, batch_id: str, **updates: Any) -> LiteratureBatchRecord:
        with _BATCH_STORE_LOCK:
            record = self.read(batch_id)
            updates["updated_at"] = datetime.now(UTC)
            updated = record.model_copy(update=updates)
            self.write(updated)
            return updated


class LiteratureProductionBatchService:
    """Execute independent document jobs sequentially with aggregate controls."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.store = LiteratureBatchStore(self.settings)
        self.jobs = LiteratureProductionJobService(self.settings)

    def create(self, request: LiteratureBatchCreateRequest) -> LiteratureBatchRecord:
        records = []
        for job_id in request.job_ids:
            try:
                record = self.jobs.store.read(job_id)
            except KeyError as exc:
                raise LiteratureJobError(f"Unknown batch job: {job_id}") from exc
            if record.status != LiteratureJobStatus.READY:
                raise LiteratureJobError(
                    f"Batch job {job_id} must be ready, got {record.status.value}"
                )
            if not record.native_text or record.ocr_blocking_page_count:
                raise LiteratureJobError(f"Batch job {job_id} is not native-text eligible")
            records.append(record)
        batch = LiteratureBatchRecord(
            batch_id=f"BATCH-{uuid.uuid4().hex[:20].upper()}",
            status=LiteratureBatchStatus.READY,
            request=request,
            items=[
                LiteratureBatchItem(job_id=record.job_id, document_id=record.document_id)
                for record in records
            ],
        )
        self.store.write(batch)
        return batch

    def queue(self, batch_id: str) -> LiteratureBatchRecord:
        record = self.store.read(batch_id)
        if record.status not in {
            LiteratureBatchStatus.READY,
            LiteratureBatchStatus.COMPLETED_WITH_ISSUES,
            LiteratureBatchStatus.FAILED,
        }:
            raise LiteratureJobError(f"Batch cannot start from {record.status.value}")
        if record.request.mode == LiteratureExecutionMode.DEEPSEEK:
            if not self.settings.aquapu_allow_real_api:
                raise LiteratureJobError("AQUAPU_ALLOW_REAL_API=true is required")
            if not self.settings.deepseek_api_key:
                raise LiteratureJobError("DEEPSEEK_API_KEY is required")
        return self.store.update(batch_id, status=LiteratureBatchStatus.QUEUED, errors=[])

    def run(self, batch_id: str) -> LiteratureBatchRecord:
        """Run documents one at a time; ordinary document failures remain isolated."""

        with _BATCH_EXECUTION_LOCK:
            batch = self.store.read(batch_id)
            if batch.status != LiteratureBatchStatus.QUEUED:
                raise LiteratureJobError("Only queued batches can be executed")
            batch = self.store.update(
                batch_id,
                status=LiteratureBatchStatus.RUNNING,
                started_at=batch.started_at or datetime.now(UTC),
            )
            for item in batch.items:
                if item.status in {"completed", "completed_with_issues"}:
                    continue
                try:
                    self._run_item(batch_id, item.job_id)
                except Exception as exc:
                    self._set_item(
                        batch_id,
                        item.job_id,
                        status="failed",
                        quality_gate="failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    if not batch.request.continue_on_document_error:
                        break
                self._assert_aggregate_budget(self.store.read(batch_id))
                batch = self.store.read(batch_id)
            final = self.store.read(batch_id)
            status = (
                LiteratureBatchStatus.COMPLETED
                if all(item.status == "completed" for item in final.items)
                else LiteratureBatchStatus.COMPLETED_WITH_ISSUES
            )
            final = self.store.update(
                batch_id,
                status=status,
                completed_at=datetime.now(UTC),
            )
            return self._write_report(final)

    def _run_item(self, batch_id: str, job_id: str) -> None:
        batch = self.store.read(batch_id)
        document_budget = batch.request.document_budgets.get(job_id)
        start = LiteratureJobStartRequest(
            mode=batch.request.mode,
            target_stage=batch.request.target_stage,
            budget=document_budget,
            enforce_cumulative_budget=batch.request.enforce_cumulative_budget,
            confirm_real_api=batch.request.confirm_real_api,
            confirm_ai_final_review=batch.request.confirm_ai_final_review,
            ai_final_minimum_confidence=batch.request.ai_final_minimum_confidence,
            routing_profile=batch.request.document_routing_profiles.get(job_id),
        )
        self._set_item(batch_id, job_id, status="running")
        queued = self.jobs.start(job_id, start)
        completed = self.jobs.run(queued.job_id)
        quality = _quality_gate(completed)
        self._set_item(
            batch_id,
            job_id,
            status=completed.status.value,
            quality_gate=quality,
            usage=completed.usage,
            error="; ".join(completed.errors) or None,
        )

    def _set_item(self, batch_id: str, job_id: str, **updates: Any) -> None:
        batch = self.store.read(batch_id)
        items = [
            item.model_copy(update=updates) if item.job_id == job_id else item
            for item in batch.items
        ]
        usage = _aggregate_usage(items)
        quality: dict[str, int] = {}
        for item in items:
            quality[item.quality_gate] = quality.get(item.quality_gate, 0) + 1
        self.store.update(
            batch_id,
            items=items,
            aggregate_usage=usage,
            quality_summary=quality,
        )

    def _assert_aggregate_budget(self, batch: LiteratureBatchRecord) -> None:
        if not batch.request.enforce_cumulative_budget:
            return
        budget = batch.request.aggregate_budget
        if budget is None:
            return
        limits = budget.model_dump()
        usage_keys = {
            "max_billable_calls": "billable_calls",
            "max_input_tokens": "input_tokens",
            "max_output_tokens": "output_tokens",
        }
        for limit_key, limit in limits.items():
            usage_key = usage_keys[limit_key]
            if batch.aggregate_usage.get(usage_key, 0) > limit:
                raise LiteratureJobError(f"Batch aggregate {usage_key} budget exceeded")

    def _write_report(self, batch: LiteratureBatchRecord) -> LiteratureBatchRecord:
        root = self.store.path(batch.batch_id).parent
        report_path = root / "batch_quality_report.json"
        report = {
            "schema_version": "literature-production-batch-quality-v1",
            "batch_id": batch.batch_id,
            "status": batch.status.value,
            "target_stage": batch.request.target_stage.value,
            "document_count": len(batch.items),
            "aggregate_usage": batch.aggregate_usage,
            "enforce_cumulative_budget": batch.request.enforce_cumulative_budget,
            "quality_summary": batch.quality_summary,
            "documents": [item.model_dump(mode="json") for item in batch.items],
            "generated_at": datetime.now(UTC).isoformat(),
        }
        temporary = report_path.with_name(f".{report_path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, report_path)
        return self.store.update(batch.batch_id, report_path=report_path.as_posix())


def _quality_gate(record: Any) -> str:
    if record.status == LiteratureJobStatus.FAILED:
        return "failed"
    target = record.target_stage
    selected = set(_STAGES[: _STAGES.index(target) + 1]) if target else set()
    states = [state for state in record.stage_states if state.stage in selected]
    if not states or any(state.validation_status != "valid" for state in states):
        return "failed"
    if record.errors:
        return "failed"
    return "review_required" if record.warnings else "valid"


def _aggregate_usage(items: list[LiteratureBatchItem]) -> dict[str, int]:
    keys = ("billable_calls", "input_tokens", "output_tokens")
    return {key: sum(int(item.usage.get(key, 0)) for item in items) for key in keys}
