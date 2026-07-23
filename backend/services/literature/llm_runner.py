"""Cached, resumable structured extraction with non-sensitive usage accounting."""

import csv
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from backend.domain.unified_extraction_schemas import ExtractionTaskRecord
from backend.llm.base import ProviderCallMetrics, TextGenerationClient
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RiskLevel, TaskContext
from backend.llm.routing.task_types import TaskType

T = TypeVar("T", bound=BaseModel)
_USAGE_LOCK = threading.Lock()
USAGE_FIELDS = (
    "document_id",
    "task_type",
    "model",
    "call_count",
    "retry_count",
    "repair_count",
    "latency_seconds",
    "input_characters",
    "output_characters",
    "cache_hit",
    "success",
    "error_type",
)


class StructuredExtractionRunner:
    """Run provider extraction once per content/prompt/schema/model cache key."""

    def __init__(
        self,
        *,
        client: TextGenerationClient | None = None,
        model_name: str | None = None,
        routed_executor: RoutedExecutor | None = None,
        cache_dir: Path,
        usage_report_path: Path,
    ) -> None:
        if routed_executor is None and (client is None or model_name is None):
            raise ValueError("Legacy client/model or routed_executor is required.")
        self._client = client
        self._model_name = model_name or "routed"
        self._routed_executor = routed_executor
        self._cache_dir = cache_dir
        self._usage_report_path = usage_report_path
        self.last_model_name: str | None = model_name

    def run(
        self,
        *,
        document_id: str,
        task_type: str,
        page_range: str,
        table_ids: list[str],
        prompt_version: str,
        schema_version: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        force: bool = False,
    ) -> T:
        """Return a validated response, using a content-addressed cache when possible."""

        if self._routed_executor is not None:
            routed = self._routed_executor.execute(
                context=_task_context(
                    task_type,
                    document_id=document_id,
                    input_characters=len(system_prompt) + len(user_prompt),
                    page_count=_page_count(page_range),
                    table_count=len(table_ids),
                ),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_model=response_model,
                prompt_version=prompt_version,
                schema_version=schema_version,
            )
            if routed.parsed_result is None:
                raise RuntimeError(
                    f"Route requires {routed.validation_status}; model was not called."
                )
            self.last_model_name = routed.model_name
            return routed.parsed_result

        input_hash = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()
        cache_key = build_llm_cache_key(
            document_id=document_id,
            task_type=task_type,
            page_range=page_range,
            table_ids=table_ids,
            input_content_hash=input_hash,
            prompt_version=prompt_version,
            schema_version=schema_version,
            model_name=self._model_name,
        )
        cache_path = self._cache_dir / f"{cache_key}.json"
        if cache_path.exists() and not force:
            result = response_model.model_validate_json(cache_path.read_text(encoding="utf-8"))
            self._record_usage(
                document_id=document_id,
                task_type=task_type,
                metrics=None,
                cache_hit=True,
                success=True,
                error_type=None,
            )
            return result

        started_at = time.perf_counter()
        try:
            assert self._client is not None
            result = self._client.generate_structured(
                system_prompt,
                user_prompt,
                response_model,
            )
        except Exception as exc:
            metrics = getattr(self._client, "last_call_metrics", None)
            self._record_usage(
                document_id=document_id,
                task_type=task_type,
                metrics=metrics,
                cache_hit=False,
                success=False,
                error_type=type(exc).__name__,
                fallback_latency=time.perf_counter() - started_at,
                fallback_input_characters=len(system_prompt) + len(user_prompt),
            )
            raise

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(result.model_dump_json(), encoding="utf-8")
        temporary.replace(cache_path)
        metrics = getattr(self._client, "last_call_metrics", None)
        self._record_usage(
            document_id=document_id,
            task_type=task_type,
            metrics=metrics,
            cache_hit=False,
            success=True,
            error_type=None,
            fallback_latency=time.perf_counter() - started_at,
            fallback_input_characters=len(system_prompt) + len(user_prompt),
            fallback_output_characters=len(result.model_dump_json()),
        )
        return result

    def _record_usage(
        self,
        *,
        document_id: str,
        task_type: str,
        metrics: ProviderCallMetrics | None,
        cache_hit: bool,
        success: bool,
        error_type: str | None,
        fallback_latency: float = 0.0,
        fallback_input_characters: int = 0,
        fallback_output_characters: int = 0,
    ) -> None:
        row: dict[str, Any] = {
            "document_id": document_id,
            "task_type": task_type,
            "model": metrics.model if metrics else self._model_name,
            "call_count": (
                0
                if cache_hit
                else 1
                + (metrics.retry_count if metrics else 0)
                + (metrics.repair_count if metrics else 0)
            ),
            "retry_count": metrics.retry_count if metrics else 0,
            "repair_count": metrics.repair_count if metrics else 0,
            "latency_seconds": round(
                metrics.latency_seconds if metrics else fallback_latency,
                6,
            ),
            "input_characters": (
                metrics.input_character_count if metrics else fallback_input_characters
            ),
            "output_characters": (
                metrics.output_character_count if metrics else fallback_output_characters
            ),
            "cache_hit": cache_hit,
            "success": success,
            "error_type": (
                metrics.error_type if metrics is not None and metrics.error_type else error_type
            ),
        }
        self._usage_report_path.parent.mkdir(parents=True, exist_ok=True)
        with _USAGE_LOCK:
            exists = self._usage_report_path.exists()
            with self._usage_report_path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=USAGE_FIELDS)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)


def build_llm_cache_key(
    *,
    document_id: str,
    task_type: str,
    page_range: str,
    table_ids: list[str],
    input_content_hash: str,
    prompt_version: str,
    schema_version: str,
    model_name: str,
) -> str:
    """Build a stable key without storing source content or API credentials."""

    payload = {
        "document_id": document_id,
        "task_type": task_type,
        "page_range": page_range,
        "table_ids": sorted(table_ids),
        "input_content_hash": input_content_hash,
        "prompt_version": prompt_version,
        "schema_version": schema_version,
        "model_name": model_name,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


_ROUTED_TASK_TYPES = {
    "metadata_enrichment": TaskType.METADATA_EXTRACTION,
    "metadata_extraction": TaskType.METADATA_EXTRACTION,
    "document_classification": TaskType.DOCUMENT_CLASSIFICATION,
    "section_classification": TaskType.SECTION_CLASSIFICATION,
    "literature_document_profile": TaskType.LITERATURE_DOCUMENT_PROFILE,
    "literature_section_map": TaskType.LITERATURE_SECTION_MAP,
    "literature_chunk_classification": TaskType.LITERATURE_CHUNK_CLASSIFICATION,
    "literature_chunk_classification_ambiguous": (
        TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS
    ),
    "literature_pu_sample_formulation_extraction": (
        TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION
    ),
    "literature_pu_sample_formulation_extraction_complex": (
        TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX
    ),
    "literature_pu_procedure_extraction": TaskType.LITERATURE_PU_PROCEDURE_EXTRACTION,
    "literature_pu_test_measurement_extraction": (
        TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION
    ),
    "literature_pu_test_measurement_extraction_complex": (
        TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION_COMPLEX
    ),
    "literature_pu_extraction_completeness_audit": (
        TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT
    ),
    "figure_classification": TaskType.FIGURE_CLASSIFICATION,
    "table_semantic_classification": TaskType.TABLE_SEMANTIC_CLASSIFICATION,
    "formulation_extraction": TaskType.SINGLE_TABLE_EXTRACTION,
    "material_extraction": TaskType.MATERIAL_ROLE_CLASSIFICATION,
    "sample_definition": TaskType.SAMPLE_DEFINITION,
    "experiment_series_definition": TaskType.EXPERIMENT_SERIES_DEFINITION,
    "procedure_extraction": TaskType.PROCEDURE_EXTRACTION,
    "procedure_branch_reconstruction": TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
    "test_method_extraction": TaskType.TEST_METHOD_EXTRACTION,
    "measurement_extraction": TaskType.MEASUREMENT_EXTRACTION,
    "experiment_extraction": TaskType.MEASUREMENT_EXTRACTION,
    "cross_table_linking": TaskType.CROSS_TABLE_LINKING,
    "cross_page_linking": TaskType.CROSS_PAGE_LINKING,
    "conflict_resolution": TaskType.CONFLICT_RESOLUTION,
    "evidence_audit": TaskType.EVIDENCE_AUDIT,
    "final_machine_audit": TaskType.FINAL_MACHINE_AUDIT,
    "json_repair": TaskType.JSON_REPAIR,
}


def _task_context(
    task_type: str,
    *,
    document_id: str,
    input_characters: int,
    page_count: int,
    table_count: int,
) -> TaskContext:
    routed_type = _ROUTED_TASK_TYPES.get(task_type)
    if routed_type is None:
        raise ValueError(f"Unregistered routed literature task: {task_type}")
    bounded_classification = routed_type in {
        TaskType.METADATA_EXTRACTION,
        TaskType.DOCUMENT_CLASSIFICATION,
        TaskType.SECTION_CLASSIFICATION,
        TaskType.LITERATURE_DOCUMENT_PROFILE,
        TaskType.LITERATURE_SECTION_MAP,
        TaskType.LITERATURE_CHUNK_CLASSIFICATION,
    }
    return TaskContext(
        task_type=routed_type,
        document_id=document_id,
        input_token_estimate=max(1, input_characters // 4),
        page_count=page_count,
        table_count=table_count,
        has_cross_page_context=page_count > 2 and not bounded_classification,
        has_cross_table_context=table_count > 1,
        risk_level=(
            RiskLevel.HIGH
            if routed_type
            in {
                TaskType.EVIDENCE_AUDIT,
                TaskType.FINAL_MACHINE_AUDIT,
            }
            else RiskLevel.LOW
        ),
    )


def _page_count(page_range: str) -> int:
    values = [int(value) for value in re.findall(r"\d+", page_range)]
    if len(values) >= 2:
        return max(1, values[-1] - values[0] + 1)
    return 1


UNIFIED_USAGE_FIELDS = (
    "task_id",
    "document_id",
    "task_type",
    "prompt_version",
    "schema_version",
    "model_name",
    "input_hash",
    "source_pages",
    "latency_seconds",
    "prompt_tokens",
    "completion_tokens",
    "cache_status",
    "success",
    "error_type",
)


@dataclass(frozen=True)
class UnifiedRunResult(Generic[T]):
    value: T
    task_record: ExtractionTaskRecord


class UnifiedStructuredExtractionRunner:
    """Audited runner for v1 tasks without changing legacy cache semantics."""

    def __init__(
        self,
        *,
        client: TextGenerationClient | None = None,
        model_name: str | None = None,
        routed_executor: RoutedExecutor | None = None,
        cache_dir: Path,
        usage_report_path: Path,
    ) -> None:
        if routed_executor is None and (client is None or model_name is None):
            raise ValueError("Legacy client/model or routed_executor is required.")
        self._client = client
        self._model_name = model_name or "routed"
        self._routed_executor = routed_executor
        self._cache_dir = cache_dir
        self._usage_report_path = usage_report_path
        self.last_task_record: ExtractionTaskRecord | None = None

    def run(
        self,
        *,
        document_id: str,
        task_type: str,
        prompt_version: str,
        schema_version: str,
        source_pages: list[int],
        artifact_hashes: list[str],
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        force: bool = False,
    ) -> UnifiedRunResult[T]:
        if self._routed_executor is not None:
            started_at = time.perf_counter()
            context = _task_context(
                task_type,
                document_id=document_id,
                input_characters=len(system_prompt) + len(user_prompt),
                page_count=len(source_pages),
                table_count=len(artifact_hashes),
            )
            routed = self._routed_executor.execute(
                context=context,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_model=response_model,
                prompt_version=prompt_version,
                schema_version=schema_version,
            )
            if routed.parsed_result is None:
                raise RuntimeError(
                    f"Route requires {routed.validation_status}; model was not called."
                )
            input_hash = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()
            record = ExtractionTaskRecord(
                task_id=f"UTASK-{hashlib.sha256(input_hash.encode()).hexdigest()[:24]}",
                document_id=document_id,
                task_type=task_type,
                prompt_version=prompt_version,
                schema_version=schema_version,
                model_name=routed.model_name or "deterministic",
                input_hash=input_hash,
                source_pages=source_pages,
                latency_seconds=routed.latency_seconds
                or time.perf_counter() - started_at,
                prompt_tokens=routed.input_tokens,
                completion_tokens=routed.output_tokens,
                cache_status="hit" if routed.cache_hit else "miss",
                success=True,
            )
            self.last_task_record = record
            return UnifiedRunResult(value=routed.parsed_result, task_record=record)

        input_hash = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()
        key_payload = {
            "document_id": document_id,
            "task_type": task_type,
            "prompt_version": prompt_version,
            "schema_version": schema_version,
            "model_name": self._model_name,
            "input_hash": input_hash,
            "source_pages": sorted(source_pages),
            "artifact_hashes": sorted(artifact_hashes),
        }
        cache_key = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        task_id = f"UTASK-{cache_key[:24]}"
        cache_path = self._cache_dir / f"{cache_key}.json"
        if cache_path.exists() and not force:
            value = response_model.model_validate_json(cache_path.read_text(encoding="utf-8"))
            record = self._task_record(
                task_id=task_id,
                document_id=document_id,
                task_type=task_type,
                prompt_version=prompt_version,
                schema_version=schema_version,
                input_hash=input_hash,
                source_pages=source_pages,
                latency=0.0,
                metrics=None,
                cache_status="hit",
                success=True,
                error_type=None,
            )
            self.last_task_record = record
            self._write_unified_usage(record)
            return UnifiedRunResult(value=value, task_record=record)

        started_at = time.perf_counter()
        try:
            assert self._client is not None
            value = self._client.generate_structured(
                system_prompt,
                user_prompt,
                response_model,
            )
        except Exception as exc:
            record = self._task_record(
                task_id=task_id,
                document_id=document_id,
                task_type=task_type,
                prompt_version=prompt_version,
                schema_version=schema_version,
                input_hash=input_hash,
                source_pages=source_pages,
                latency=time.perf_counter() - started_at,
                metrics=getattr(self._client, "last_call_metrics", None),
                cache_status="miss",
                success=False,
                error_type=type(exc).__name__,
            )
            self.last_task_record = record
            self._write_unified_usage(record)
            raise
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(value.model_dump_json(), encoding="utf-8")
        temporary.replace(cache_path)
        record = self._task_record(
            task_id=task_id,
            document_id=document_id,
            task_type=task_type,
            prompt_version=prompt_version,
            schema_version=schema_version,
            input_hash=input_hash,
            source_pages=source_pages,
            latency=time.perf_counter() - started_at,
            metrics=getattr(self._client, "last_call_metrics", None),
            cache_status="miss",
            success=True,
            error_type=None,
        )
        self.last_task_record = record
        self._write_unified_usage(record)
        return UnifiedRunResult(value=value, task_record=record)

    def _task_record(
        self,
        *,
        task_id: str,
        document_id: str,
        task_type: str,
        prompt_version: str,
        schema_version: str,
        input_hash: str,
        source_pages: list[int],
        latency: float,
        metrics: ProviderCallMetrics | None,
        cache_status: str,
        success: bool,
        error_type: str | None,
    ) -> ExtractionTaskRecord:
        return ExtractionTaskRecord(
            task_id=task_id,
            document_id=document_id,
            task_type=task_type,
            prompt_version=prompt_version,
            schema_version=schema_version,
            model_name=self._model_name,
            input_hash=input_hash,
            source_pages=source_pages,
            latency_seconds=metrics.latency_seconds if metrics else latency,
            prompt_tokens=metrics.prompt_tokens if metrics else None,
            completion_tokens=metrics.completion_tokens if metrics else None,
            cache_status=cache_status,
            success=success,
            error_type=(metrics.error_type if metrics and metrics.error_type else error_type),
        )

    def _write_unified_usage(self, record: ExtractionTaskRecord) -> None:
        self._usage_report_path.parent.mkdir(parents=True, exist_ok=True)
        row = record.model_dump(mode="json")
        row["source_pages"] = json.dumps(row["source_pages"])
        with _USAGE_LOCK:
            exists = self._usage_report_path.exists()
            with self._usage_report_path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=UNIFIED_USAGE_FIELDS)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
