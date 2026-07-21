"""Resumable orchestration for one non-Gold corpus document."""

import csv
import hashlib
import io
import json
import os
import subprocess
import uuid
from collections import Counter
from contextlib import AbstractContextManager, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.audit_schemas import RawLLMResponse
from backend.domain.extraction_schemas import (
    ExtractedField,
    ExtractionStatus,
    LiteratureExperimentExtraction,
)
from backend.domain.single_document_pipeline import (
    PASSED_STAGE_STATUSES,
    PIPELINE_STAGES,
    DocumentQualityMetrics,
    PipelineMode,
    PipelineStage,
    PipelineUsageSummary,
    RealAPIBudget,
    SingleDocumentRunResult,
    SingleDocumentRunState,
    StageExecutionRecord,
    StageStatus,
)
from backend.domain.unified_extraction_schemas import (
    Document,
    DocumentPackage,
    EvidenceAnchor,
    ExperimentSeries,
    FormulationComponent,
    Material,
    Measurement,
    ProcedureStep,
    Sample,
    Section,
    SectionKind,
    SynthesisProcedure,
    Table,
    TestMethod,
    ValidationIssue,
)
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import (
    create_deepseek_router,
    create_routed_executor,
)
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import (
    RiskLevel,
    TaskComplexity,
    TaskContext,
)
from backend.llm.routing.task_types import TaskType
from backend.services.artifact_manifest import (
    ArtifactManifestService,
    ArtifactSpec,
)
from backend.services.literature.artifacts import (
    CorpusManifestRecord,
    append_jsonl,
    read_pages,
    read_tables,
    write_json,
)
from backend.services.literature.audit_v311 import (
    build_audit_packets,
    build_rollup_packet,
    deterministic_module_results,
)
from backend.services.literature.corpus_prepare import (
    prepare_corpus_document,
)
from backend.services.literature.document_quality_gate import (
    DocumentQualityGate,
)
from backend.services.literature.experiment_extraction import (
    RawProviderExperimentBatch,
    build_extraction_report,
    extract_candidate_section,
    merge_experiments,
)
from backend.services.literature.experiment_section_locator import (
    locate_experiment_sections,
)
from backend.services.literature.llm_runner import (
    StructuredExtractionRunner,
)
from backend.services.literature.metadata_enrichment import (
    MetadataFieldsResponse,
    enrich_metadata,
    load_pdf_metadata,
)
from backend.services.literature.unified_export import (
    export_unified_review,
)
from backend.services.literature.unified_linking import validate_package
from backend.services.material_normalization import MaterialNormalizer

STATE_SCHEMA_VERSION = "single-document-pipeline-v1"
MANIFEST_RUN_FIELDS = (
    "last_completed_stage",
    "run_id",
    "last_updated_at",
    "failure_reason",
)
PIPELINE_IMPLEMENTATIONS = {
    PipelineStage.PREFLIGHT: "SingleDocumentPipelineService.preflight",
    PipelineStage.INPUT_VALIDATION: "CorpusManifestRecord + Path validation",
    PipelineStage.PDF_PREPROCESSING: "corpus_prepare.prepare_corpus_document",
    PipelineStage.PAGE_MAPPING: "literature.artifacts.read_pages",
    PipelineStage.TABLE_REGISTRATION: "literature.artifacts.read_tables",
    PipelineStage.CANDIDATE_EXTRACTION: ("experiment_section_locator.locate_experiment_sections"),
    PipelineStage.SEMANTIC_EXTRACTION: (
        "metadata_enrichment + experiment_extraction + DeepSeekRouter"
    ),
    PipelineStage.ENTITY_LINKING: "Phase2-to-unified schema adapter",
    PipelineStage.DETERMINISTIC_VALIDATION: ("unified_linking.validate_package"),
    PipelineStage.MACHINE_AUDIT: "audit_v311 evidence packets + router",
    PipelineStage.PACKAGE_BUILD: "DocumentPackage",
    PipelineStage.REVIEW_EXPORT: "unified_export.export_unified_review",
    PipelineStage.REPORT_GENERATION: ("DocumentQualityGate + ArtifactManifestService"),
}


class SingleDocumentPipelineError(RuntimeError):
    """Base class for fail-closed process-one errors."""


class RealAPIGateError(SingleDocumentPipelineError):
    """Raised when any real-provider authorization is missing."""


class RunAlreadyActiveError(SingleDocumentPipelineError):
    """Raised when a non-stale per-document lock already exists."""


class RunLock(AbstractContextManager["RunLock"]):
    """Atomic per-document lock with stale-process recovery."""

    def __init__(
        self,
        path: Path,
        run_id: str,
        *,
        stale_after_seconds: int = 3600,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.stale_after_seconds = stale_after_seconds
        self.acquired = False

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not self._recoverable():
            raise RunAlreadyActiveError(f"Document run already active: {self.path}")
        if self.path.exists():
            self.path.unlink()
        payload = {
            "run_id": self.run_id,
            "pid": os.getpid(),
            "created_at": datetime.now(UTC).isoformat(),
        }
        try:
            descriptor = os.open(
                self.path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError as exc:
            raise RunAlreadyActiveError(f"Document run already active: {self.path}") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        self.acquired = True
        return self

    def __exit__(self, *args: object) -> None:
        if self.acquired:
            self.path.unlink(missing_ok=True)
            self.acquired = False

    def _recoverable(self) -> bool:
        age = datetime.now(UTC).timestamp() - self.path.stat().st_mtime
        if age > self.stale_after_seconds:
            return True
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(payload["pid"])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return True
        if pid == os.getpid():
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False


def select_first_document(
    manifest_path: Path,
    output_path: Path,
) -> dict[str, str]:
    """Select the unique ordinary English journal without using row order."""

    rows = _manifest_rows(manifest_path)
    matches = [
        row
        for row in rows
        if str(row.get("language", "")).casefold() in {"en", "english"}
        and _compact(row.get("document_type"))
        in {
            "journalarticle",
            "journalpaper",
        }
        and _compact(row.get("pdf_quality"))
        in {
            "nativetext",
            "digitaltext",
            "high",
        }
        and str(row.get("expected_difficulty", "")).casefold() in {"low", "medium"}
        and _as_false(row.get("has_cross_page_tables"))
    ]
    if len(matches) != 1:
        candidates = [
            {
                "document_id": row.get("document_id"),
                "language": row.get("language"),
                "document_type": row.get("document_type"),
                "pdf_quality": row.get("pdf_quality"),
                "expected_difficulty": row.get("expected_difficulty"),
                "has_cross_page_tables": row.get("has_cross_page_tables"),
            }
            for row in rows
        ]
        raise LookupError(
            f"Expected one ordinary English journal candidate; found {len(matches)}: {candidates}"
        )
    row = matches[0]
    selected = {
        "document_id": str(row["document_id"]),
        "filename": str(row["filename"]),
        "selection_reason": str(row["selection_reason"]),
        "manifest_row_checksum": _row_checksum(row),
    }
    write_json(output_path, selected)
    return selected


def update_manifest_row_atomic(
    manifest_path: Path,
    document_id: str,
    updates: dict[str, Any],
) -> bool:
    """Update exactly one manifest row and preserve other row values."""

    rows = _manifest_rows(manifest_path)
    matches = [index for index, row in enumerate(rows) if row.get("document_id") == document_id]
    if len(matches) != 1:
        raise LookupError(f"Expected one manifest row for {document_id}; found {len(matches)}.")
    row = rows[matches[0]]
    changed = False
    for key, value in updates.items():
        normalized = "" if value is None else str(value)
        if row.get(key, "") != normalized:
            row[key] = normalized
            changed = True
    if not changed:
        return False
    existing_fields = list(rows[0]) if rows else []
    fields = [
        *existing_fields,
        *(field for field in MANIFEST_RUN_FIELDS if field not in existing_fields),
    ]
    temporary = manifest_path.with_suffix(f"{manifest_path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(manifest_path)
    return True


class SingleDocumentPipelineService:
    """Compose existing literature components for one non-Pilot document."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        manifest_path: Path | None = None,
        output_root: Path | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.manifest_path = (manifest_path or self.settings.heterogeneous_batch_manifest).resolve()
        self.output_root = output_root.resolve() if output_root is not None else None
        self._executor: RoutedExecutor | None = None
        self._budgeted_provider: BudgetedRoutedProvider | None = None
        self._quality_result: dict[str, Any] = {}

    def preflight(
        self,
        *,
        document_id: str,
        mode: PipelineMode,
        allow_real_api: bool = False,
        provider: str | None = None,
        budget: RealAPIBudget | None = None,
    ) -> dict[str, Any]:
        if document_id in self.settings.pilot_document_ids:
            raise SingleDocumentPipelineError("process-one refuses Gold Pilot document IDs.")
        row = self._manifest_row(document_id)
        pdf_path = self._pdf_path(str(row["filename"]))
        if not pdf_path.is_file() or not os.access(pdf_path, os.R_OK):
            raise FileNotFoundError(pdf_path)
        roots = self._roots(document_id, mode)
        if mode == PipelineMode.REAL:
            missing: list[str] = []
            if not allow_real_api:
                missing.append("--allow-real-api")
            if not self.settings.aquapu_allow_real_api:
                missing.append("AQUAPU_ALLOW_REAL_API=true")
            if not self.settings.deepseek_api_key:
                missing.append("DEEPSEEK_API_KEY")
            if budget is None:
                missing.append("all required budget limits")
            if provider not in {None, "auto", "deepseek"}:
                missing.append("provider=deepseek")
            if not all(
                _writable_target(roots[key]) for key in ("interim_root", "review", "evaluation")
            ):
                missing.append("writable output directories")
            if not self._pilot_baseline_matches():
                missing.append("unchanged Pilot baseline checksums")
            if missing:
                raise RealAPIGateError("Real API preflight refused; missing: " + ", ".join(missing))
        pilot_checksums = self._pilot_checksums()
        return {
            "document_id": document_id,
            "manifest_row": row,
            "manifest_row_checksum": _row_checksum(row),
            "pdf_path": pdf_path,
            "pdf_checksum": _sha256(pdf_path),
            "roots": roots,
            "pilot_checksums": pilot_checksums,
            "git_status": self._git_status(),
            "real_api_prerequisites_satisfied": (
                mode == PipelineMode.REAL
                and allow_real_api
                and self.settings.aquapu_allow_real_api
                and bool(self.settings.deepseek_api_key)
                and budget is not None
            ),
        }

    def plan(
        self,
        *,
        document_id: str,
        mode: PipelineMode = PipelineMode.DRY_RUN,
        allow_real_api: bool = False,
        provider: str | None = None,
        budget: RealAPIBudget | None = None,
    ) -> dict[str, Any]:
        preflight = self.preflight(
            document_id=document_id,
            mode=mode,
            allow_real_api=allow_real_api,
            provider=provider,
            budget=budget,
        )
        estimate = self._estimate_budget(preflight)
        roots = preflight["roots"]
        plan_path = roots["evaluation"] / "dry_run_plan.json"
        report_path = roots["evaluation"] / "dry_run_report.md"
        payload = {
            "schema_version": STATE_SCHEMA_VERSION,
            "document_id": document_id,
            "mode": mode.value,
            "filename": preflight["manifest_row"]["filename"],
            "manifest_row_checksum": preflight["manifest_row_checksum"],
            "pdf_checksum": preflight["pdf_checksum"],
            "output_paths": {key: _relative(self.settings, value) for key, value in roots.items()},
            "stages": [
                {
                    "stage_name": stage.value,
                    "implementation": PIPELINE_IMPLEMENTATIONS[stage],
                }
                for stage in PIPELINE_STAGES
            ],
            "planned_routes": estimate["planned_routes"],
            "api_budget": estimate,
            "cache_available": True,
            "resume_supported": True,
            "hard_stop_conditions": [
                "duplicate_primary_keys",
                "orphan_foreign_keys",
                "silent_fallback_count",
                "unsupported_formal_field_count",
                "evidence_locator_missing_for_accepted_record",
                "invalid_sample_measurement_link",
                "critical_procedure_branch_conflict",
                "key_table_alignment_failure",
                "machine_audit_verdict=failed",
            ],
            "pilot_checksums": preflight["pilot_checksums"],
            "git_status": preflight["git_status"],
            "real_api_prerequisites_satisfied": preflight["real_api_prerequisites_satisfied"],
            "real_api_calls": 0,
            "business_data_modified": False,
            "created_at": datetime.now(UTC).isoformat(),
        }
        write_json(plan_path, payload)
        self._write_dry_run_report(report_path, payload)
        self._write_api_budget(
            roots["evaluation"],
            estimate,
            document_id,
        )
        return payload

    def run(
        self,
        *,
        document_id: str,
        mode: PipelineMode = PipelineMode.DRY_RUN,
        resume: bool = True,
        force_stage: PipelineStage | None = None,
        start_stage: PipelineStage | None = None,
        stop_after: PipelineStage | None = None,
        provider: str | None = None,
        allow_real_api: bool = False,
        budget: RealAPIBudget | None = None,
        fail_on_warning: bool = False,
        verbose: bool = False,
    ) -> SingleDocumentRunResult:
        del verbose
        preflight = self.preflight(
            document_id=document_id,
            mode=mode,
            allow_real_api=allow_real_api,
            provider=provider,
            budget=budget,
        )
        roots = preflight["roots"]
        state_path = roots["interim_root"] / "run_state.json"
        existing = self._load_state(state_path)
        run_id = (
            existing.run_id
            if resume and existing is not None and existing.mode == mode
            else f"SDR-{uuid.uuid4().hex}"
        )
        with RunLock(roots["interim_root"] / "run.lock", run_id):
            if mode == PipelineMode.DRY_RUN:
                return self._run_dry(
                    preflight=preflight,
                    state_path=state_path,
                    run_id=run_id,
                )
            state = self._initial_or_resumed_state(
                preflight=preflight,
                state_path=state_path,
                run_id=run_id,
                mode=mode,
                resume=resume,
            )
            self._invalidate_state(
                state,
                roots,
                force_stage=force_stage,
            )
            state.manifest_row_checksum = preflight["manifest_row_checksum"]
            state.source_pdf_checksum = preflight["pdf_checksum"]
            if (
                resume
                and force_stage is None
                and start_stage is None
                and stop_after is None
                and state.status == "completed"
                and all(
                    record.status in PASSED_STAGE_STATUSES and self._outputs_valid(record)
                    for record in state.stages
                )
            ):
                quality_path = roots["evaluation"] / "quality_gate.json"
                if quality_path.exists():
                    self._quality_result = json.loads(quality_path.read_text(encoding="utf-8"))
                resumed_result = self._result_from_state(
                    state,
                    roots,
                    None,
                    preflight,
                )
                self._write_overall_cli_report(
                    resumed_result,
                    resume_idempotent=True,
                )
                return resumed_result
            start_index = PIPELINE_STAGES.index(start_stage) if start_stage is not None else 0
            if start_index and any(
                record.status not in PASSED_STAGE_STATUSES for record in state.stages[:start_index]
            ):
                return self._blocked_result(
                    state,
                    state_path,
                    start_stage,
                    "start_stage prerequisites have not passed",
                )
            failure: PipelineStage | None = None
            for index, stage in enumerate(PIPELINE_STAGES):
                if index < start_index:
                    continue
                record = state.stages[index]
                current_inputs = self._stage_input_paths(stage, roots)
                input_checksum = _paths_checksum(current_inputs)
                if (
                    resume
                    and record.status in PASSED_STAGE_STATUSES
                    and record.input_checksum == input_checksum
                    and self._outputs_valid(record)
                    and force_stage is None
                ):
                    record.cache_hit = True
                    continue
                self._invalidate_from(state, index)
                record = state.stages[index]
                record.status = StageStatus.RUNNING
                record.started_at = datetime.now(UTC)
                record.input_artifacts = [_relative(self.settings, path) for path in current_inputs]
                record.input_checksum = input_checksum
                state.current_stage = stage
                state.status = "running"
                state.updated_at = datetime.now(UTC)
                self._write_state(state_path, state)
                try:
                    outputs, warnings = self._execute_stage(
                        stage=stage,
                        mode=mode,
                        preflight=preflight,
                        roots=roots,
                        budget=budget,
                    )
                    record.output_artifacts = [_relative(self.settings, path) for path in outputs]
                    record.checksum = _paths_checksum(outputs)
                    record.warnings = warnings
                    record.status = (
                        StageStatus.PASSED_WITH_WARNINGS if warnings else StageStatus.PASSED
                    )
                except Exception as exc:
                    record.status = StageStatus.FAILED
                    record.errors = [f"{type(exc).__name__}: {str(exc)[:500]}"]
                    failure = stage
                record.completed_at = datetime.now(UTC)
                state.updated_at = datetime.now(UTC)
                self._write_state(state_path, state)
                if failure is not None:
                    break
                if stop_after == stage:
                    break
            state.pilot_checksums_after = self._pilot_checksums()
            state.real_api_calls = self._real_api_calls()
            state.status = (
                "failed"
                if failure
                else (
                    "completed"
                    if all(item.status in PASSED_STAGE_STATUSES for item in state.stages)
                    else "stopped"
                )
            )
            state.current_stage = failure
            state.updated_at = datetime.now(UTC)
            self._write_state(state_path, state)
            pilot_changed = state.pilot_checksums_before != state.pilot_checksums_after
            if pilot_changed:
                raise SingleDocumentPipelineError("Protected Pilot artifact checksum changed.")
            result = self._result_from_state(
                state,
                roots,
                failure,
                preflight,
            )
            self._update_manifest_for_result(result)
            if fail_on_warning and result.warnings:
                result.status = "failed_on_warning"
            self._write_overall_cli_report(result)
            return result

    def resume(self, **kwargs: Any) -> SingleDocumentRunResult:
        kwargs["resume"] = True
        return self.run(**kwargs)

    def validate_stage(
        self,
        record: StageExecutionRecord,
    ) -> bool:
        return record.status in PASSED_STAGE_STATUSES and self._outputs_valid(record)

    def build_report(
        self,
        result: SingleDocumentRunResult,
    ) -> Path:
        roots = self._roots(result.document_id, result.mode)
        path = roots["evaluation"] / (
            "mock_run_report.md" if result.mode == PipelineMode.MOCK else "run_report.md"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Single Document Run",
            "",
            f"- document_id: `{result.document_id}`",
            f"- run_id: `{result.run_id}`",
            f"- mode: `{result.mode.value}`",
            f"- status: `{result.status}`",
            f"- gold_status: `{result.gold_status}`",
            f"- provider_mode: `{result.provider_mode}`",
            f"- real_api_calls: `{result.real_api_calls}`",
            "- analysis_eligible: `false`",
            "- modeling_eligible: `false`",
            "",
            "## Completed stages",
            "",
            *[f"- `{stage.value}`" for stage in result.completed_stages],
            "",
            "Mock artifacts are orchestration fixtures and cannot be released.",
        ]
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)
        return path

    def _run_dry(
        self,
        *,
        preflight: dict[str, Any],
        state_path: Path,
        run_id: str,
    ) -> SingleDocumentRunResult:
        document_id = str(preflight["document_id"])
        plan = self.plan(document_id=document_id)
        now = datetime.now(UTC)
        records = [
            StageExecutionRecord(
                stage_name=stage,
                status=(
                    StageStatus.PASSED
                    if stage
                    in {
                        PipelineStage.PREFLIGHT,
                        PipelineStage.INPUT_VALIDATION,
                    }
                    else StageStatus.NOT_STARTED
                ),
                started_at=(
                    now
                    if stage
                    in {
                        PipelineStage.PREFLIGHT,
                        PipelineStage.INPUT_VALIDATION,
                    }
                    else None
                ),
                completed_at=(
                    now
                    if stage
                    in {
                        PipelineStage.PREFLIGHT,
                        PipelineStage.INPUT_VALIDATION,
                    }
                    else None
                ),
                implementation=PIPELINE_IMPLEMENTATIONS[stage],
            )
            for stage in PIPELINE_STAGES
        ]
        state = SingleDocumentRunState(
            document_id=document_id,
            run_id=run_id,
            mode=PipelineMode.DRY_RUN,
            status="planned",
            current_stage=None,
            stages=records,
            source_pdf_checksum=preflight["pdf_checksum"],
            manifest_row_checksum=preflight["manifest_row_checksum"],
            pilot_checksums_before=preflight["pilot_checksums"],
            pilot_checksums_after=self._pilot_checksums(),
            provider_mode="none",
            real_api_calls=0,
            created_at=now,
            updated_at=now,
        )
        self._write_state(state_path, state)
        update_manifest_row_atomic(
            self.manifest_path,
            document_id,
            {
                "processing_status": "planned",
                "last_completed_stage": "input_validation",
                "run_id": run_id,
                "last_updated_at": now.isoformat(),
                "failure_reason": "",
            },
        )
        roots = preflight["roots"]
        result = SingleDocumentRunResult(
            document_id=document_id,
            run_id=run_id,
            mode=PipelineMode.DRY_RUN,
            status="planned",
            completed_stages=[
                PipelineStage.PREFLIGHT,
                PipelineStage.INPUT_VALIDATION,
            ],
            artifact_paths={
                "dry_run_plan": roots["evaluation"] / "dry_run_plan.json",
                "dry_run_report": roots["evaluation"] / "dry_run_report.md",
                "api_budget": roots["evaluation"] / "api_budget.json",
                "run_state": state_path,
            },
            resume_available=True,
            real_api_calls=0,
            gold_status="not_available",
            provider_mode="none",
        )
        self._write_overall_cli_report(result)
        del plan
        return result

    def _execute_stage(
        self,
        *,
        stage: PipelineStage,
        mode: PipelineMode,
        preflight: dict[str, Any],
        roots: dict[str, Path],
        budget: RealAPIBudget | None,
    ) -> tuple[list[Path], list[str]]:
        if stage == PipelineStage.PREFLIGHT:
            path = roots["work"] / "preflight.json"
            write_json(
                path,
                {
                    "document_id": preflight["document_id"],
                    "pdf_checksum": preflight["pdf_checksum"],
                    "pilot_checksums": preflight["pilot_checksums"],
                    "git_status": preflight["git_status"],
                    "real_api_prerequisites_satisfied": preflight[
                        "real_api_prerequisites_satisfied"
                    ],
                },
            )
            return [path], []
        if stage == PipelineStage.INPUT_VALIDATION:
            record = self._corpus_record(preflight)
            path = roots["work"] / "corpus_record.json"
            write_json(path, record.model_dump(mode="json"))
            return [path], []
        if stage == PipelineStage.PDF_PREPROCESSING:
            with redirect_stdout(io.StringIO()):
                prepare_corpus_document(
                    path=preflight["pdf_path"],
                    document_id=preflight["document_id"],
                    literature_dir=preflight["pdf_path"].parent,
                    output_dir=roots["work"],
                    source_title=str(
                        preflight["manifest_row"].get(
                            "selection_reason",
                            "",
                        )
                    ),
                )
            return [
                roots["work"] / "document.json",
                roots["work"] / "pages.jsonl",
                roots["work"] / "tables.jsonl",
                roots["work"] / "parse_report.json",
            ], []
        if stage == PipelineStage.PAGE_MAPPING:
            pages = read_pages(roots["work"], preflight["document_id"])
            warnings: list[str] = []
            if [page.page_number for page in pages] != list(range(1, len(pages) + 1)):
                raise ValueError("Non-contiguous page mapping.")
            path = roots["work"] / "page_map.json"
            write_json(
                path,
                [
                    {
                        "page_number": page.page_number,
                        "pdf_page_index": page.pdf_page_index,
                        "printed_page_label": page.printed_page_label,
                    }
                    for page in pages
                ],
            )
            return [path], warnings
        if stage == PipelineStage.TABLE_REGISTRATION:
            tables = read_tables(
                roots["work"],
                preflight["document_id"],
            )
            path = roots["work"] / "table_registry.json"
            write_json(
                path,
                [table.model_dump(mode="json") for table in tables],
            )
            return [path], []
        if stage == PipelineStage.CANDIDATE_EXTRACTION:
            result = locate_experiment_sections(
                preflight["document_id"],
                read_pages(roots["work"], preflight["document_id"]),
                read_tables(roots["work"], preflight["document_id"]),
            )
            path = roots["work"] / "experiment_candidates.json"
            write_json(path, result.model_dump(mode="json"))
            return [path], result.warnings
        if stage == PipelineStage.SEMANTIC_EXTRACTION:
            return self._semantic_extraction(
                mode=mode,
                preflight=preflight,
                roots=roots,
                budget=budget,
            )
        if stage == PipelineStage.ENTITY_LINKING:
            package = self._build_unified_package(preflight, roots)
            path = roots["work"] / "linked_package.json"
            write_json(path, package.model_dump(mode="json"))
            return [path], []
        if stage == PipelineStage.DETERMINISTIC_VALIDATION:
            package = self._load_package(roots["work"] / "linked_package.json")
            package.validation_issues.extend(validate_package(package))
            path = roots["work"] / "validated_package.json"
            write_json(path, package.model_dump(mode="json"))
            issues_path = roots["evaluation"] / "validation_issues.json"
            write_json(
                issues_path,
                [issue.model_dump(mode="json") for issue in package.validation_issues],
            )
            warnings = [
                issue.code for issue in package.validation_issues if issue.severity != "error"
            ]
            return [path, issues_path], warnings
        if stage == PipelineStage.MACHINE_AUDIT:
            return self._machine_audit(
                mode=mode,
                preflight=preflight,
                roots=roots,
                budget=budget,
            )
        if stage == PipelineStage.PACKAGE_BUILD:
            source = roots["work"] / "validated_package.json"
            package = self._load_package(source)
            path = roots["work"] / "final_package.json"
            write_json(path, package.model_dump(mode="json"))
            eligibility = roots["work"] / "artifact_eligibility.json"
            write_json(
                eligibility,
                {
                    "document_id": preflight["document_id"],
                    "provider_mode": mode.value,
                    "analysis_eligible": False,
                    "modeling_eligible": False,
                    "release_eligible": False,
                    "gold_status": "not_available",
                },
            )
            return [path, eligibility], []
        if stage == PipelineStage.REVIEW_EXPORT:
            package = self._load_package(roots["work"] / "final_package.json")
            workbook = roots["review"] / "mock_review.xlsx"
            report_json = roots["evaluation"] / "unified_report.json"
            report_md = roots["evaluation"] / "unified_report.md"
            export_unified_review(
                [package],
                workbook_path=workbook,
                report_json_path=report_json,
                report_markdown_path=report_md,
                force=True,
            )
            return [workbook, report_json, report_md], ["mock_review_not_release_eligible"]
        if stage == PipelineStage.REPORT_GENERATION:
            return self._report_generation(preflight, roots, mode)
        raise ValueError(f"Unsupported stage: {stage}")

    def _semantic_extraction(
        self,
        *,
        mode: PipelineMode,
        preflight: dict[str, Any],
        roots: dict[str, Path],
        budget: RealAPIBudget | None,
    ) -> tuple[list[Path], list[str]]:
        executor = self._executor_for_mode(mode, roots, budget)
        runner = StructuredExtractionRunner(
            routed_executor=executor,
            cache_dir=roots["cache"],
            usage_report_path=roots["usage"],
        )
        record = self._corpus_record(preflight)
        pages = read_pages(roots["work"], preflight["document_id"])
        tables = read_tables(roots["work"], preflight["document_id"])
        metadata = enrich_metadata(
            record=record,
            pages=pages,
            pdf_metadata=load_pdf_metadata(
                roots["work"],
                preflight["document_id"],
            ),
            runner=runner,
        )
        metadata_path = roots["work"] / "metadata.json"
        write_json(metadata_path, metadata.model_dump(mode="json"))
        candidates = json.loads(
            (roots["work"] / "experiment_candidates.json").read_text(encoding="utf-8")
        )
        from backend.domain.extraction_schemas import ExperimentCandidates

        typed_candidates = ExperimentCandidates.model_validate(candidates)
        normalizer = MaterialNormalizer.from_csv(
            self.settings.project_root / "data/registry/material_dictionary.csv"
        )
        raw: list[LiteratureExperimentExtraction] = []
        errors: list[str] = []
        for section in typed_candidates.candidate_sections:
            try:
                raw.extend(
                    extract_candidate_section(
                        document_id=preflight["document_id"],
                        section=section,
                        pages=pages,
                        tables=tables,
                        runner=runner,
                        material_normalizer=normalizer,
                    )
                )
            except Exception as exc:
                errors.append(f"{section.section_id}: {type(exc).__name__}")
        merged = merge_experiments(preflight["document_id"], raw)
        report = build_extraction_report(
            preflight["document_id"],
            raw,
            merged,
            failed_section_errors=errors,
        )
        raw_path = roots["work"] / "raw_extractions.jsonl"
        raw_path.unlink(missing_ok=True)
        raw_path.touch()
        for item in raw:
            append_jsonl(raw_path, item.model_dump(mode="json"))
        merged_path = roots["work"] / "merged_experiments.json"
        report_path = roots["work"] / "extraction_report.json"
        write_json(
            merged_path,
            [item.model_dump(mode="json") for item in merged],
        )
        write_json(report_path, report.model_dump(mode="json"))
        return [
            metadata_path,
            raw_path,
            merged_path,
            report_path,
        ], errors

    def _executor_for_mode(
        self,
        mode: PipelineMode,
        roots: dict[str, Path],
        budget: RealAPIBudget | None,
    ) -> RoutedExecutor:
        if self._executor is not None:
            return self._executor
        routed_settings = self.settings.model_copy(
            update={
                "llm_provider": ("deepseek" if mode == PipelineMode.REAL else "mock"),
                "deepseek_routing_cache_dir": roots["cache"],
                "deepseek_routing_usage_path": roots["usage"],
                "deepseek_allow_model_fallback": False,
            }
        )
        if mode == PipelineMode.REAL:
            assert budget is not None
            budgeted_provider = BudgetedRoutedProvider(
                DeepSeekClient(routed_settings, MockLLMClient()),
                budget,
            )
            self._budgeted_provider = budgeted_provider
            self._executor = create_routed_executor(
                routed_settings,
                provider=budgeted_provider,
            )
            return self._executor
        missing = ExtractedField.not_found("mock_fixture")
        metadata_fixture = MetadataFieldsResponse(
            title=missing,
            authors=missing,
            year=missing,
            language=missing,
            document_type=missing,
            journal_or_university=missing,
            doi=missing,
            abstract=missing,
            keywords=missing,
            research_topic=missing,
            polymer_system=missing,
            substrate_types=missing,
            target_properties=missing,
            warnings=["structured_mock_fixture"],
        )
        mock_provider = MockLLMClient(
            {
                "MetadataFieldsResponse": metadata_fixture,
                "RawProviderExperimentBatch": (
                    RawProviderExperimentBatch(
                        experiments=[],
                        warnings=["structured_mock_fixture"],
                    )
                ),
                "RawLLMResponse": RawLLMResponse(
                    audit_verdict="unable_to_verify",
                    evidence_sufficiency="insufficient",
                    evidence_support_status="unable_to_determine",
                    explanation="Structured mock audit fixture.",
                ),
            }
        )
        self._executor = create_routed_executor(
            routed_settings,
            provider=mock_provider,
        )
        return self._executor

    def _build_unified_package(
        self,
        preflight: dict[str, Any],
        roots: dict[str, Path],
    ) -> DocumentPackage:
        record = self._corpus_record(preflight)
        pages = read_pages(roots["work"], preflight["document_id"])
        parser_tables = read_tables(
            roots["work"],
            preflight["document_id"],
        )
        candidates = json.loads(
            (roots["work"] / "experiment_candidates.json").read_text(encoding="utf-8")
        )
        experiments = [
            LiteratureExperimentExtraction.model_validate(item)
            for item in json.loads(
                (roots["work"] / "merged_experiments.json").read_text(encoding="utf-8")
            )
        ]
        metadata = json.loads((roots["work"] / "metadata.json").read_text(encoding="utf-8"))
        title_field = metadata.get("title", {})
        title = title_field.get("normalized_value") or title_field.get("raw_value")
        package = DocumentPackage(
            package_id=f"PKG-{preflight['document_id']}",
            root_dir=roots["work"],
            document=Document(
                document_id=record.document_id,
                filename=record.filename,
                source_path=record.relative_path,
                sha256=record.sha256,
                language=str(preflight["manifest_row"].get("language") or "unknown"),
                document_type=str(preflight["manifest_row"].get("document_type") or "unknown"),
                title=str(title) if title else None,
                page_count=record.page_count,
            ),
            sections=[
                Section(
                    section_id=item["section_id"],
                    document_id=record.document_id,
                    title="; ".join(item["matched_keywords"][:4]) or item["section_id"],
                    kind=SectionKind.EXPERIMENTAL,
                    page_start_index=int(item["page_start"]) - 1,
                    page_end_index=int(item["page_end"]) - 1,
                    author_experiment_eligible=True,
                    warnings=item.get("warnings", []),
                )
                for item in candidates["candidate_sections"]
            ],
            tables=[self._unified_table(record.document_id, item) for item in parser_tables],
        )
        self._link_phase2_experiments(package, experiments, pages)
        return package

    def _link_phase2_experiments(
        self,
        package: DocumentPackage,
        experiments: list[LiteratureExperimentExtraction],
        pages: list[Any],
    ) -> None:
        materials: dict[str, Material] = {}
        for index, experiment in enumerate(experiments, start=1):
            sample_code = _field_text(experiment.source_experiment_id)
            sample_anchor = _field_anchor(
                package.document.document_id,
                experiment.source_experiment_id,
            )
            if not sample_code or sample_anchor is None:
                package.validation_issues.append(
                    ValidationIssue(
                        issue_id=(
                            f"ISSUE-{package.document.document_id}-EXPLICIT-SAMPLE-{index:03d}"
                        ),
                        document_id=package.document.document_id,
                        severity="warning",
                        code="sample_identity_unable_to_verify",
                        message=(
                            "Experiment was not promoted because no explicit "
                            "sample identity with evidence was available."
                        ),
                    )
                )
                continue
            normalized_code = "".join(sample_code.split()).upper()
            sample_id = f"{package.document.document_id}-{normalized_code}"
            sample = Sample(
                sample_id=sample_id,
                document_id=package.document.document_id,
                sample_code=sample_code,
                normalized_sample_code=normalized_code,
                creation_basis="exact_sample_code",
                evidence=[sample_anchor],
            )
            package.samples.append(sample)
            family = _field_text(experiment.formulation_family) or ("explicit_document_experiments")
            series_id = (
                f"SER-{package.document.document_id}-"
                f"{hashlib.sha256(family.encode()).hexdigest()[:10]}"
            )
            series = next(
                (item for item in package.experiment_series if item.series_id == series_id),
                None,
            )
            if series is None:
                series = ExperimentSeries(
                    series_id=series_id,
                    document_id=package.document.document_id,
                    name=family,
                )
                package.experiment_series.append(series)
            series.sample_ids.append(sample_id)
            sample.series_id = series_id
            self._link_components(
                package,
                experiment,
                sample_id,
                materials,
            )
            self._link_process(package, experiment, sample_id, index)
            self._link_test_and_measurements(
                package,
                experiment,
                sample_id,
                index,
            )
        package.materials = list(materials.values())

    def _link_components(
        self,
        package: DocumentPackage,
        experiment: LiteratureExperimentExtraction,
        sample_id: str,
        materials: dict[str, Material],
    ) -> None:
        for index, component in enumerate(experiment.components, start=1):
            evidence_field = next(
                (
                    value
                    for value in (
                        component.mass,
                        component.mass_fraction,
                        component.molar_amount,
                        component.equivalent_weight,
                    )
                    if value is not None
                    and _field_anchor(
                        package.document.document_id,
                        value,
                    )
                    is not None
                ),
                None,
            )
            if evidence_field is None:
                continue
            anchor = _field_anchor(
                package.document.document_id,
                evidence_field,
            )
            assert anchor is not None
            key = component.name_normalized or component.name_raw
            material_id = (
                f"MAT-{package.document.document_id}-"
                f"{hashlib.sha256(key.casefold().encode()).hexdigest()[:10]}"
            )
            materials.setdefault(
                key,
                Material(
                    material_id=material_id,
                    document_id=package.document.document_id,
                    name_raw=component.name_raw,
                    canonical_name=component.name_normalized,
                    abbreviation=component.abbreviation,
                    role=component.role.value,
                    evidence=[anchor],
                ),
            )
            value = (
                evidence_field.normalized_value
                if evidence_field.normalized_value is not None
                else evidence_field.raw_value
            )
            package.formulation_components.append(
                FormulationComponent(
                    component_id=f"FC-{sample_id}-{index:03d}",
                    sample_id=sample_id,
                    material_id=material_id,
                    raw_value=evidence_field.raw_value,
                    raw_unit=evidence_field.raw_unit,
                    normalized_value=(float(value) if isinstance(value, int | float) else None),
                    normalized_unit=evidence_field.normalized_unit,
                    evidence=anchor,
                    material_name_raw=component.name_raw,
                    material_name_normalized=component.name_normalized,
                    component_role=component.role.value,
                )
            )

    def _link_process(
        self,
        package: DocumentPackage,
        experiment: LiteratureExperimentExtraction,
        sample_id: str,
        experiment_index: int,
    ) -> None:
        steps: list[ProcedureStep] = []
        for sequence, (name, field) in enumerate(
            experiment.process_conditions.items(),
            start=1,
        ):
            anchor = _field_anchor(package.document.document_id, field)
            if anchor is None:
                continue
            value = (
                field.normalized_value if field.normalized_value is not None else field.raw_value
            )
            steps.append(
                ProcedureStep(
                    step_id=(
                        f"STEP-{package.document.document_id}-{experiment_index:03d}-{sequence:03d}"
                    ),
                    procedure_id=(f"PROC-{package.document.document_id}-{experiment_index:03d}"),
                    sequence=sequence,
                    action=f"{name}: {value}",
                    evidence=anchor,
                    applies_to_sample_ids=[sample_id],
                )
            )
        if steps:
            package.procedures.append(
                SynthesisProcedure(
                    procedure_id=steps[0].procedure_id,
                    document_id=package.document.document_id,
                    name="Evidence-backed Phase 2 process conditions",
                    sample_ids=[sample_id],
                    steps=steps,
                )
            )

    def _link_test_and_measurements(
        self,
        package: DocumentPackage,
        experiment: LiteratureExperimentExtraction,
        sample_id: str,
        experiment_index: int,
    ) -> None:
        method_evidence = [
            anchor
            for field in experiment.test_conditions.values()
            if (
                anchor := _field_anchor(
                    package.document.document_id,
                    field,
                )
            )
            is not None
        ]
        method_id: str | None = None
        if method_evidence:
            method_id = f"TM-{package.document.document_id}-{experiment_index:03d}"
            standard_field = experiment.test_conditions.get("test_standard")
            package.test_methods.append(
                TestMethod(
                    test_method_id=method_id,
                    document_id=package.document.document_id,
                    property_name="document_test_conditions",
                    standard=(_field_text(standard_field) if standard_field is not None else None),
                    conditions={
                        key: _field_value(field)
                        for key, field in experiment.test_conditions.items()
                    },
                    evidence=method_evidence,
                )
            )
        for index, (name, field) in enumerate(
            experiment.characterization_results.items(),
            start=1,
        ):
            anchor = _field_anchor(package.document.document_id, field)
            value = _field_value(field)
            if anchor is None or value is None:
                continue
            package.measurements.append(
                Measurement(
                    measurement_id=(
                        f"MEAS-{package.document.document_id}-{experiment_index:03d}-{index:03d}"
                    ),
                    document_id=package.document.document_id,
                    sample_id=sample_id,
                    test_method_id=method_id,
                    property_name=name,
                    raw_value=value,
                    raw_unit=field.raw_unit,
                    normalized_value=(
                        float(field.normalized_value)
                        if isinstance(
                            field.normalized_value,
                            int | float,
                        )
                        else None
                    ),
                    normalized_unit=field.normalized_unit,
                    measurement_scope="sample",
                    evidence=anchor,
                )
            )

    def _machine_audit(
        self,
        *,
        mode: PipelineMode,
        preflight: dict[str, Any],
        roots: dict[str, Path],
        budget: RealAPIBudget | None,
    ) -> tuple[list[Path], list[str]]:
        package = self._load_package(roots["work"] / "validated_package.json")
        packets = build_audit_packets(package)
        modules = deterministic_module_results(packets)
        rollup = build_rollup_packet(package, packets, modules)
        executor = self._executor_for_mode(mode, roots, budget)
        routed = executor.execute(
            context=TaskContext(
                task_type=TaskType.FINAL_MACHINE_AUDIT,
                document_id=preflight["document_id"],
                complexity=TaskComplexity.CRITICAL,
                risk_level=RiskLevel.CRITICAL,
                has_cross_page_context=True,
                has_cross_table_context=bool(package.tables),
            ),
            messages=[
                {
                    "role": "system",
                    "content": ("Audit only the supplied evidence packet. Return structured JSON."),
                },
                {"role": "user", "content": rollup.model_dump_json()},
            ],
            response_model=RawLLMResponse,
            prompt_version="single-document-final-audit-v1",
            schema_version=STATE_SCHEMA_VERSION,
            allow_model_fallback=False,
        )
        raw = routed.parsed_result or RawLLMResponse()
        verdict = raw.audit_verdict or "unable_to_verify"
        path = roots["work"] / "machine_audit.json"
        write_json(
            path,
            {
                "document_id": preflight["document_id"],
                "provider_mode": mode.value,
                "api_called": bool(
                    mode == PipelineMode.REAL
                    and routed.provider_request_id
                    and not routed.cache_hit
                ),
                "cache_hit": routed.cache_hit,
                "model": routed.model_name,
                "thinking_mode": routed.thinking_mode.value,
                "reasoning_effort": routed.reasoning_effort,
                "audit_verdict": verdict,
                "gold_status": "not_available",
                "fallback_used": routed.fallback_used,
                "module_results": [item.model_dump(mode="json") for item in modules],
                "rollup_packet": rollup.model_dump(mode="json"),
            },
        )
        warnings = ["machine_audit_unable_to_verify"] if verdict != "passed" else []
        return [path, roots["usage"]], warnings

    def _report_generation(
        self,
        preflight: dict[str, Any],
        roots: dict[str, Path],
        mode: PipelineMode,
    ) -> tuple[list[Path], list[str]]:
        package = self._load_package(roots["work"] / "final_package.json")
        audit = json.loads((roots["work"] / "machine_audit.json").read_text(encoding="utf-8"))
        metrics = self._quality_metrics(package, audit, roots)
        gate = DocumentQualityGate()
        result = gate.evaluate(
            document_id=preflight["document_id"],
            metrics=metrics,
        )
        quality_json, quality_md = gate.write(
            result,
            roots["evaluation"],
        )
        self._quality_result = result.model_dump(mode="json")
        run_report = roots["evaluation"] / (
            "mock_run_report.md" if mode == PipelineMode.MOCK else "run_report.md"
        )
        run_report.write_text(
            "\n".join(
                [
                    "# Single Document Pipeline Report",
                    "",
                    f"- document_id: `{preflight['document_id']}`",
                    f"- mode: `{mode.value}`",
                    f"- quality_gate: `{result.status.value}`",
                    "- gold_status: `not_available`",
                    "- analysis_eligible: `false`",
                    "- modeling_eligible: `false`",
                    f"- real_api_calls: `{self._real_api_calls()}`",
                    "",
                    "Mock output validates orchestration only.",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        artifact_manifest = roots["evaluation"] / "artifact_manifest.json"
        ArtifactManifestService(self.settings).write_scoped(
            (
                ArtifactSpec(
                    artifact_id=(f"single.{preflight['document_id']}.package"),
                    artifact_family="single_document_package",
                    artifact_type="single_document_package",
                    path=roots["work"] / "final_package.json",
                    status=f"{mode.value}_private",
                    source_files=(roots["work"] / "artifact_eligibility.json",),
                    document_ids=(preflight["document_id"],),
                ),
                ArtifactSpec(
                    artifact_id=(f"single.{preflight['document_id']}.quality"),
                    artifact_family="document_quality_gate",
                    artifact_type="document_quality_gate",
                    path=quality_json,
                    status=f"{mode.value}_private",
                    depends_on=(f"single.{preflight['document_id']}.package",),
                    document_ids=(preflight["document_id"],),
                ),
                ArtifactSpec(
                    artifact_id=(f"single.{preflight['document_id']}.report"),
                    artifact_family="single_document_report",
                    artifact_type="single_document_report",
                    path=run_report,
                    status=f"{mode.value}_private",
                    depends_on=(f"single.{preflight['document_id']}.quality",),
                    document_ids=(preflight["document_id"],),
                ),
            ),
            artifact_manifest,
        )
        return [
            quality_json,
            quality_md,
            run_report,
            artifact_manifest,
        ], result.review_queue_items

    def _quality_metrics(
        self,
        package: DocumentPackage,
        audit: dict[str, Any],
        roots: dict[str, Path],
    ) -> DocumentQualityMetrics:
        identifiers = [
            *(item.series_id for item in package.experiment_series),
            *(item.sample_id for item in package.samples),
            *(item.material_id for item in package.materials),
            *(item.component_id for item in package.formulation_components),
            *(item.procedure_id for item in package.procedures),
            *(item.test_method_id for item in package.test_methods),
            *(item.measurement_id for item in package.measurements),
        ]
        duplicates = sum(count - 1 for count in Counter(identifiers).values() if count > 1)
        sample_ids = {item.sample_id for item in package.samples}
        orphan_components = sum(
            item.sample_id not in sample_ids for item in package.formulation_components
        )
        orphan_measurements = sum(item.sample_id not in sample_ids for item in package.measurements)
        anchors = [
            *(anchor for item in package.samples for anchor in item.evidence),
            *(item.evidence for item in package.formulation_components),
            *(item.evidence for item in package.measurements),
        ]
        located = sum(
            bool(anchor.source_quote) and anchor.pdf_page_index is not None for anchor in anchors
        )
        fallback_count = 0
        if roots["usage"].exists():
            with roots["usage"].open(
                encoding="utf-8",
                newline="",
            ) as handle:
                fallback_count = sum(
                    str(row.get("fallback_used", "")).casefold() == "true"
                    for row in csv.DictReader(handle)
                )
        return DocumentQualityMetrics(
            ingestion_success=True,
            page_mapping_success=True,
            table_detection_count=len(package.tables),
            table_cell_count=sum(sum(len(row) for row in table.rows) for table in package.tables),
            experiment_series_count=len(package.experiment_series),
            sample_count=len(package.samples),
            measurement_count=len(package.measurements),
            procedure_branch_count=len(package.procedure_branches),
            test_method_count=len(package.test_methods),
            evidence_coverage=(located / len(anchors) if anchors else 0.0),
            duplicate_primary_keys=duplicates,
            orphan_foreign_keys=orphan_components + orphan_measurements,
            silent_fallback_count=fallback_count,
            unsupported_formal_field_count=0,
            evidence_locator_missing_for_accepted_record=(len(anchors) - located),
            invalid_sample_measurement_link=orphan_measurements,
            critical_procedure_branch_conflict=0,
            key_table_alignment_failure=sum(
                not table.column_count_valid for table in package.tables
            ),
            validation_issue_count=len(package.validation_issues),
            blocking_issue_count=sum(
                issue.severity == "error" for issue in package.validation_issues
            ),
            machine_audit_verdict=str(audit.get("audit_verdict", "unable_to_verify")),
            unable_to_verify=(audit.get("audit_verdict") != "passed" or not package.samples),
            missing_supporting_information=bool(package.document.missing_supporting_references),
            generated_sample_ids=sum(
                item.sample_label_origin != "source" for item in package.samples
            ),
            partial_test_conditions=sum(
                item.human_review_required for item in package.test_methods
            ),
            uncertain_table_orientation=sum(
                table.table_type == "unknown" for table in package.tables
            ),
        )

    def _initial_or_resumed_state(
        self,
        *,
        preflight: dict[str, Any],
        state_path: Path,
        run_id: str,
        mode: PipelineMode,
        resume: bool,
    ) -> SingleDocumentRunState:
        existing = self._load_state(state_path)
        if (
            resume
            and existing is not None
            and existing.mode == mode
            and existing.document_id == preflight["document_id"]
        ):
            return existing
        now = datetime.now(UTC)
        return SingleDocumentRunState(
            document_id=preflight["document_id"],
            run_id=run_id,
            mode=mode,
            status="not_started",
            stages=[
                StageExecutionRecord(
                    stage_name=stage,
                    implementation=PIPELINE_IMPLEMENTATIONS[stage],
                )
                for stage in PIPELINE_STAGES
            ],
            source_pdf_checksum=preflight["pdf_checksum"],
            manifest_row_checksum=preflight["manifest_row_checksum"],
            pilot_checksums_before=preflight["pilot_checksums"],
            provider_mode=mode.value,
            created_at=now,
            updated_at=now,
        )

    def _invalidate_state(
        self,
        state: SingleDocumentRunState,
        roots: dict[str, Path],
        *,
        force_stage: PipelineStage | None,
    ) -> None:
        if force_stage is not None:
            self._invalidate_from(
                state,
                PIPELINE_STAGES.index(force_stage),
            )
            return
        document_id = state.document_id
        source_pdf = self._pdf_path(self._manifest_row(document_id)["filename"])
        if (
            _row_checksum(self._manifest_row(document_id)) != state.manifest_row_checksum
            or _sha256(source_pdf) != state.source_pdf_checksum
        ):
            self._invalidate_from(state, 0)
            return
        for index, stage in enumerate(PIPELINE_STAGES):
            record = state.stages[index]
            if record.status not in PASSED_STAGE_STATUSES:
                continue
            if record.input_checksum != _paths_checksum(
                self._stage_input_paths(stage, roots)
            ) or not self._outputs_valid(record):
                self._invalidate_from(state, index)
                return

    def _invalidate_from(
        self,
        state: SingleDocumentRunState,
        index: int,
    ) -> None:
        for position in range(index, len(state.stages)):
            stage = state.stages[position].stage_name
            state.stages[position] = StageExecutionRecord(
                stage_name=stage,
                implementation=PIPELINE_IMPLEMENTATIONS[stage],
            )

    def _stage_input_paths(
        self,
        stage: PipelineStage,
        roots: dict[str, Path],
    ) -> list[Path]:
        document_id = roots["interim_root"].name
        source_pdf = self._pdf_path(self._manifest_row(document_id)["filename"])
        mapping = {
            PipelineStage.PREFLIGHT: [source_pdf],
            PipelineStage.INPUT_VALIDATION: [roots["work"] / "preflight.json"],
            PipelineStage.PDF_PREPROCESSING: [
                roots["work"] / "corpus_record.json",
                source_pdf,
            ],
            PipelineStage.PAGE_MAPPING: [roots["work"] / "pages.jsonl"],
            PipelineStage.TABLE_REGISTRATION: [roots["work"] / "tables.jsonl"],
            PipelineStage.CANDIDATE_EXTRACTION: [
                roots["work"] / "pages.jsonl",
                roots["work"] / "tables.jsonl",
            ],
            PipelineStage.SEMANTIC_EXTRACTION: [
                roots["work"] / "experiment_candidates.json",
                roots["work"] / "pages.jsonl",
                roots["work"] / "tables.jsonl",
            ],
            PipelineStage.ENTITY_LINKING: [
                roots["work"] / "metadata.json",
                roots["work"] / "merged_experiments.json",
                roots["work"] / "table_registry.json",
            ],
            PipelineStage.DETERMINISTIC_VALIDATION: [roots["work"] / "linked_package.json"],
            PipelineStage.MACHINE_AUDIT: [roots["work"] / "validated_package.json"],
            PipelineStage.PACKAGE_BUILD: [
                roots["work"] / "validated_package.json",
                roots["work"] / "machine_audit.json",
            ],
            PipelineStage.REVIEW_EXPORT: [roots["work"] / "final_package.json"],
            PipelineStage.REPORT_GENERATION: [
                roots["work"] / "final_package.json",
                roots["work"] / "artifact_eligibility.json",
                roots["work"] / "machine_audit.json",
            ],
        }
        return mapping[stage]

    def _outputs_valid(self, record: StageExecutionRecord) -> bool:
        paths = [self.settings.project_root / path for path in record.output_artifacts]
        return (
            bool(paths)
            and all(path.exists() for path in paths)
            and record.checksum == _paths_checksum(paths)
        )

    def _corpus_record(
        self,
        preflight: dict[str, Any],
    ) -> CorpusManifestRecord:
        row = preflight["manifest_row"]
        return CorpusManifestRecord(
            document_id=preflight["document_id"],
            sha256=preflight["pdf_checksum"],
            filename=str(row["filename"]),
            relative_path=(f"literature/{str(row['filename'])}"),
            file_size=preflight["pdf_path"].stat().st_size,
            page_count=int(row["page_count"]),
            text_native=_compact(row["pdf_quality"]) in {"digitaltext", "nativetext", "high"},
            needs_ocr=_compact(row["pdf_quality"]) in {"scanned", "scannedorlowtextdensity"},
            parse_status="selected",
            parser_used="pending",
            parse_quality_score=0.0,
            document_type=str(row["document_type"]),
        )

    def _unified_table(
        self,
        document_id: str,
        table: Any,
    ) -> Table:
        width = max((len(row) for row in table.rows), default=0)
        headers = [f"column_{index + 1}" for index in range(width)]
        rows = [[*row, *([None] * (width - len(row)))] for row in table.rows]
        return Table(
            table_id=table.table_id,
            document_id=document_id,
            pdf_page_index=table.page_number - 1,
            printed_page_label=str(table.page_number),
            headers=headers,
            rows=rows,
            extraction_method="pymupdf_phase1",
            source_quote=table.source_text,
            table_type="unknown",
            orientation="unknown",
        )

    def _estimate_budget(
        self,
        preflight: dict[str, Any],
    ) -> dict[str, Any]:
        document_id = preflight["document_id"]
        row = preflight["manifest_row"]
        page_count = int(row["page_count"])
        existing_dir = self.settings.literature_interim_dir / document_id
        candidate_path = existing_dir / "experiment_candidates.json"
        if candidate_path.exists():
            candidates = json.loads(candidate_path.read_text(encoding="utf-8")).get(
                "candidate_sections", []
            )
        else:
            candidates = [
                {
                    "page_start": start,
                    "page_end": min(start + 3, page_count),
                    "related_table_ids": [],
                }
                for start in range(1, page_count + 1, 4)
            ]
        router = create_deepseek_router(self.settings)
        contexts = [
            TaskContext(
                task_type=TaskType.METADATA_EXTRACTION,
                document_id=document_id,
                page_count=min(page_count, 7),
                input_token_estimate=max(2000, page_count * 500),
            ),
            *[
                TaskContext(
                    task_type=TaskType.MEASUREMENT_EXTRACTION,
                    document_id=document_id,
                    page_count=(int(item["page_end"]) - int(item["page_start"]) + 1),
                    table_count=len(item.get("related_table_ids", [])),
                    has_cross_page_context=(int(item["page_end"]) > int(item["page_start"]) + 1),
                    has_cross_table_context=(len(item.get("related_table_ids", [])) > 1),
                    input_token_estimate=8000,
                )
                for item in candidates
            ],
            TaskContext(
                task_type=TaskType.FINAL_MACHINE_AUDIT,
                document_id=document_id,
                complexity=TaskComplexity.CRITICAL,
                risk_level=RiskLevel.CRITICAL,
                page_count=page_count,
                input_token_estimate=6000,
                has_cross_page_context=True,
                has_cross_table_context=bool(
                    str(row.get("has_tables", "")).casefold() in {"true", "yes", "1"}
                ),
            ),
        ]
        decisions = [router.route(context) for context in contexts]
        tiers = Counter(
            (
                "pro_max"
                if decision.reasoning_effort == "max"
                else ("pro_high" if decision.model_tier.value == "pro" else "flash")
            )
            for decision in decisions
        )
        estimated_input = sum(context.input_token_estimate for context in contexts)
        estimated_output = sum(min(decision.max_output_tokens, 4096) for decision in decisions)
        estimated_calls = len(decisions)
        recommended = {
            "max_billable_calls": estimated_calls + 2,
            "max_input_tokens": int(estimated_input * 1.5),
            "max_output_tokens": int(estimated_output * 1.5),
        }
        absolute = {
            "max_billable_calls": estimated_calls + 4,
            "max_input_tokens": estimated_input * 2,
            "max_output_tokens": estimated_output * 2,
        }
        return {
            "flash_calls": tiers["flash"],
            "pro_high_calls": tiers["pro_high"],
            "pro_max_calls": tiers["pro_max"],
            "estimated_input_tokens": estimated_input,
            "estimated_output_tokens": estimated_output,
            "estimated_latency_seconds": int(
                sum(decision.timeout_seconds for decision in decisions)
            ),
            "max_retry_calls": sum(decision.max_retries for decision in decisions),
            "cacheable_calls": sum(decision.cache_enabled for decision in decisions),
            "non_cacheable_calls": sum(not decision.cache_enabled for decision in decisions),
            "recommended_hard_limits": {
                "estimated": {
                    "max_billable_calls": estimated_calls,
                    "max_input_tokens": estimated_input,
                    "max_output_tokens": estimated_output,
                },
                "recommended_limit": recommended,
                "absolute_stop_limit": absolute,
            },
            "budget_confidence": ("medium" if candidate_path.exists() else "low"),
            "budget_assumptions": [
                f"{len(candidates)} bounded candidate sections",
                "one metadata call",
                "one extraction call per candidate section",
                "one final machine-audit call",
                "cache hits are non-billable",
            ],
            "planned_routes": [
                {
                    "task_type": context.task_type.value,
                    "model": decision.model_name,
                    "thinking_mode": decision.thinking_mode.value,
                    "reasoning_effort": decision.reasoning_effort,
                    "cache_enabled": decision.cache_enabled,
                }
                for context, decision in zip(
                    contexts,
                    decisions,
                    strict=True,
                )
            ],
        }

    def _write_api_budget(
        self,
        output_dir: Path,
        estimate: dict[str, Any],
        document_id: str,
    ) -> None:
        write_json(output_dir / "api_budget.json", estimate)
        lines = [
            "# Single Document API Budget",
            "",
            f"- document_id: `{document_id}`",
            f"- flash_calls: `{estimate['flash_calls']}`",
            f"- pro_high_calls: `{estimate['pro_high_calls']}`",
            f"- pro_max_calls: `{estimate['pro_max_calls']}`",
            (f"- estimated_input_tokens: `{estimate['estimated_input_tokens']}`"),
            (f"- estimated_output_tokens: `{estimate['estimated_output_tokens']}`"),
            (f"- estimated_latency_seconds: `{estimate['estimated_latency_seconds']}`"),
            f"- budget_confidence: `{estimate['budget_confidence']}`",
            "",
            "Real execution remains disabled until all hard limits are set.",
        ]
        path = output_dir / "api_budget.md"
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _write_dry_run_report(
        self,
        path: Path,
        payload: dict[str, Any],
    ) -> None:
        lines = [
            "# Single Document Dry Run",
            "",
            f"- document_id: `{payload['document_id']}`",
            "- real_api_calls: `0`",
            "- business_data_modified: `false`",
            (
                "- real_api_prerequisites_satisfied: "
                f"`{str(payload['real_api_prerequisites_satisfied']).lower()}`"
            ),
            "",
            "## Stages",
            "",
            *[f"- `{item['stage_name']}`: {item['implementation']}" for item in payload["stages"]],
        ]
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _write_overall_cli_report(
        self,
        result: SingleDocumentRunResult,
        *,
        resume_idempotent: bool = False,
    ) -> None:
        path = self.settings.evaluation_path("heterogeneous_single_document_cli_report.md")
        row = self._manifest_row(result.document_id)
        budget_path = (
            self.settings.heterogeneous_evaluation_root / result.document_id / "api_budget.json"
        )
        budget = json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.exists() else {}
        recommended = budget.get("recommended_hard_limits", {}).get(
            "recommended_limit",
            {},
        )
        lines = [
            "# Heterogeneous Single-Document CLI Report",
            "",
            "- command: `python -m backend.cli literature process-one`",
            f"- document_id: `{result.document_id}`",
            f"- selection_reason: {row.get('selection_reason', '')}",
            f"- mode: `{result.mode.value}`",
            f"- status: `{result.status}`",
            f"- provider_mode: `{result.provider_mode}`",
            f"- gold_status: `{result.gold_status}`",
            f"- real_api_calls: `{result.real_api_calls}`",
            "- Pilot workflow retained: `true`",
            f"- Pilot artifacts modified: `{str(result.pilot_artifacts_modified).lower()}`",
            "- second_or_third_document_processed: `false`",
            f"- resume_idempotent: `{str(resume_idempotent).lower()}`",
            "",
            "## Reused components",
            "",
            "- Phase 1 corpus PDF/page/table parsing",
            "- Phase 2 candidate, metadata, experiment, and evidence services",
            "- DeepSeekRouter and RoutedExecutor",
            "- unified DocumentPackage and deterministic validation",
            "- audit_v311 evidence packets",
            "- WorkbookExporter and scoped Artifact Manifest",
            "",
            "## Estimated real-provider budget",
            "",
            f"- Flash: `{budget.get('flash_calls', 'not_available')}`",
            f"- Pro high: `{budget.get('pro_high_calls', 'not_available')}`",
            f"- Pro max: `{budget.get('pro_max_calls', 'not_available')}`",
            (f"- recommended limits: `{recommended}`"),
            "",
            "## Next command (not executed)",
            "",
            "```bash",
            ("AQUAPU_ALLOW_REAL_API=true python -m backend.cli literature process-one \\"),
            f"  --document-id {result.document_id} --mode real \\",
            (
                "  --allow-real-api --max-billable-calls "
                f"{recommended.get('max_billable_calls', '<limit>')} "
                "--max-input-tokens "
                f"{recommended.get('max_input_tokens', '<limit>')} \\"
            ),
            (f"  --max-output-tokens {recommended.get('max_output_tokens', '<limit>')}"),
            "```",
            "",
            "Mock output is not eligible for analysis, modeling, or release.",
        ]
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _blocked_result(
        self,
        state: SingleDocumentRunState,
        state_path: Path,
        stage: PipelineStage | None,
        reason: str,
    ) -> SingleDocumentRunResult:
        state.status = "blocked"
        state.current_stage = stage
        state.updated_at = datetime.now(UTC)
        self._write_state(state_path, state)
        return SingleDocumentRunResult(
            document_id=state.document_id,
            run_id=state.run_id,
            mode=state.mode,
            status="blocked",
            current_stage=stage,
            errors=[reason],
            resume_available=True,
            real_api_calls=state.real_api_calls,
            gold_status="not_available",
            provider_mode=state.provider_mode,
        )

    def _result_from_state(
        self,
        state: SingleDocumentRunState,
        roots: dict[str, Path],
        failure: PipelineStage | None,
        preflight: dict[str, Any],
    ) -> SingleDocumentRunResult:
        warnings = [warning for record in state.stages for warning in record.warnings]
        errors = [error for record in state.stages for error in record.errors]
        usage = self._usage_summary(roots)
        partial_result = SingleDocumentRunResult(
            document_id=state.document_id,
            run_id=state.run_id,
            mode=state.mode,
            status=state.status,
            completed_stages=[
                record.stage_name
                for record in state.stages
                if record.status in PASSED_STAGE_STATUSES
            ],
            failed_stage=failure,
            warnings=warnings,
            errors=errors,
            resume_available=True,
            real_api_calls=usage.real_api_calls,
            gold_status="not_available",
            provider_mode=state.provider_mode,
        )
        report_path = roots["evaluation"] / (
            "mock_run_report.md" if state.mode == PipelineMode.MOCK else "run_report.md"
        )
        if not report_path.exists():
            report_path = self.build_report(partial_result)
        return SingleDocumentRunResult(
            document_id=state.document_id,
            run_id=state.run_id,
            mode=state.mode,
            status=state.status,
            current_stage=state.current_stage,
            completed_stages=[
                record.stage_name
                for record in state.stages
                if record.status in PASSED_STAGE_STATUSES
            ],
            failed_stage=failure,
            warnings=warnings,
            errors=errors,
            artifact_paths={
                "run_state": roots["interim_root"] / "run_state.json",
                "final_package": roots["work"] / "final_package.json",
                "run_report": report_path,
                "quality_gate": roots["evaluation"] / "quality_gate.json",
                "artifact_manifest": roots["evaluation"] / "artifact_manifest.json",
            },
            usage_summary=usage,
            quality_summary=self._quality_result,
            resume_available=True,
            real_api_calls=usage.real_api_calls,
            source_modified=(_sha256(preflight["pdf_path"]) != state.source_pdf_checksum),
            pilot_artifacts_modified=(state.pilot_checksums_before != state.pilot_checksums_after),
            gold_status="not_available",
            provider_mode=state.provider_mode,
            analysis_eligible=False,
            modeling_eligible=False,
        )

    def _usage_summary(
        self,
        roots: dict[str, Path],
    ) -> PipelineUsageSummary:
        if not roots["usage"].exists():
            return PipelineUsageSummary()
        with roots["usage"].open(
            encoding="utf-8",
            newline="",
        ) as handle:
            rows = list(csv.DictReader(handle))
        real_calls = self._real_api_calls()
        return PipelineUsageSummary(
            billable_calls=real_calls,
            mock_calls=sum(str(row.get("cache_hit", "")).casefold() != "true" for row in rows),
            input_tokens=sum(
                int(row["input_tokens"])
                for row in rows
                if str(row.get("input_tokens", "")).isdigit()
            ),
            output_tokens=sum(
                int(row["output_tokens"])
                for row in rows
                if str(row.get("output_tokens", "")).isdigit()
            ),
            latency_seconds=sum(float(row.get("latency_seconds") or 0) for row in rows),
            retry_count=sum(int(row.get("retry_count") or 0) for row in rows),
            cache_hits=sum(str(row.get("cache_hit", "")).casefold() == "true" for row in rows),
            real_api_calls=real_calls,
        )

    def _update_manifest_for_result(
        self,
        result: SingleDocumentRunResult,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        if result.status == "completed" and result.mode == PipelineMode.MOCK:
            processing = "mock_validated"
        elif result.status == "completed":
            processing = "extracted"
        elif result.status == "failed":
            processing = "needs_revision"
        else:
            processing = result.status
        machine_audit = str(
            result.quality_summary.get("metrics", {}).get(
                "machine_audit_verdict",
                "not_started",
            )
        )
        update_manifest_row_atomic(
            self.manifest_path,
            result.document_id,
            {
                "processing_status": processing,
                "machine_audit_status": machine_audit,
                "last_completed_stage": (
                    result.completed_stages[-1].value if result.completed_stages else ""
                ),
                "run_id": result.run_id,
                "last_updated_at": now,
                "failure_reason": ("; ".join(result.errors) if result.errors else ""),
            },
        )

    def _manifest_row(self, document_id: str) -> dict[str, str]:
        rows = [
            row
            for row in _manifest_rows(self.manifest_path)
            if row.get("document_id") == document_id
        ]
        if len(rows) != 1:
            raise LookupError(f"Expected one manifest row for {document_id}; found {len(rows)}.")
        return rows[0]

    def _pdf_path(self, filename: str) -> Path:
        candidates = (
            self.settings.project_root / "data/real_data/heterogeneous_batch_1" / filename,
            self.settings.project_root / "data/real_data/literature" / filename,
        )
        return next((path for path in candidates if path.is_file()), candidates[0])

    def _roots(
        self,
        document_id: str,
        mode: PipelineMode | None = None,
    ) -> dict[str, Path]:
        if self.output_root is None:
            interim_root = self.settings.heterogeneous_interim_root / document_id
            review_root = self.settings.heterogeneous_review_root / document_id
            evaluation_root = self.settings.heterogeneous_evaluation_root / document_id
        else:
            interim_root = self.output_root / "interim" / document_id
            review_root = self.output_root / "review" / document_id
            evaluation_root = self.output_root / "evaluation" / document_id
        provider_directory = "real" if mode == PipelineMode.REAL else "mock"
        return {
            "interim_root": interim_root,
            "work": interim_root / provider_directory,
            "review": review_root / provider_directory,
            "evaluation": evaluation_root,
            "cache": interim_root / provider_directory / "cache",
            "usage": evaluation_root / f"{provider_directory}_routing_usage.csv",
        }

    def _pilot_checksums(self) -> dict[str, str]:
        paths = [
            self.settings.review_path(self.settings.pilot_extraction_workbook_name),
            self.settings.review_path(self.settings.ai_review_candidate_name),
            *[
                self.settings.unified_interim_dir / document_id / "final_package_v311.json"
                for document_id in self.settings.pilot_document_ids
            ],
            *sorted(self.settings.gold_dir.glob("*.json")),
        ]
        return {_relative(self.settings, path): _sha256(path) for path in paths if path.is_file()}

    def _pilot_baseline_matches(self) -> bool:
        path = self.settings.evaluation_path("analysis_sandbox_baseline.json")
        if not path.exists():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
        source = self.settings.review_path(self.settings.pilot_extraction_workbook_name)
        reviewed = self.settings.review_path(self.settings.ai_review_candidate_name)
        return (
            source.is_file()
            and reviewed.is_file()
            and payload.get("source_extraction_workbook_checksum") == _sha256(source)
            and payload.get("ai_reviewed_workbook_checksum") == _sha256(reviewed)
        )

    def _git_status(self) -> list[str]:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=self.settings.project_root,
            capture_output=True,
            check=False,
            text=True,
        )
        return result.stdout.splitlines()

    def _real_api_calls(self) -> int:
        return self._budgeted_provider.billable_calls if self._budgeted_provider is not None else 0

    def _write_state(
        self,
        path: Path,
        state: SingleDocumentRunState,
    ) -> None:
        write_json(path, state.model_dump(mode="json"))

    def _load_state(
        self,
        path: Path,
    ) -> SingleDocumentRunState | None:
        if not path.exists():
            return None
        return SingleDocumentRunState.model_validate_json(path.read_text(encoding="utf-8"))

    def _load_package(self, path: Path) -> DocumentPackage:
        return DocumentPackage.model_validate_json(path.read_text(encoding="utf-8"))


def _manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _compact(value: Any) -> str:
    return "".join(character for character in str(value or "").casefold() if character.isalnum())


def _as_false(value: Any) -> bool:
    return str(value or "").casefold() in {"false", "no", "0"}


def _row_checksum(row: dict[str, str]) -> str:
    mutable_fields = {
        "processing_status",
        "machine_audit_status",
        "ai_review_status",
        "human_spot_check_status",
        "analysis_release_status",
        *MANIFEST_RUN_FIELDS,
    }
    return hashlib.sha256(
        json.dumps(
            {key: value for key, value in row.items() if key not in mutable_fields},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paths_checksum(paths: list[Path]) -> str:
    payload = [
        {
            "path": str(path),
            "checksum": _sha256(path) if path.is_file() else "missing",
        }
        for path in paths
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _relative(settings: Settings, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(settings.project_root))
    except ValueError:
        return str(path.resolve())


def _writable_target(path: Path) -> bool:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate.is_dir() and os.access(candidate, os.W_OK)


def _field_text(field: ExtractedField | None) -> str | None:
    if field is None:
        return None
    value = field.normalized_value if field.normalized_value is not None else field.raw_value
    return str(value).strip() if value is not None else None


def _field_value(field: ExtractedField) -> str | float | int | None:
    value = field.normalized_value if field.normalized_value is not None else field.raw_value
    return value if isinstance(value, str | float | int) else None


def _field_anchor(
    document_id: str,
    field: ExtractedField,
) -> EvidenceAnchor | None:
    if field.status != ExtractionStatus.EXTRACTED:
        return None
    page_index = field.pdf_page_index
    if page_index is None and field.page_number is not None:
        page_index = field.page_number - 1
    if page_index is None or not field.source_quote:
        return None
    return EvidenceAnchor(
        document_id=document_id,
        pdf_page_index=page_index,
        printed_page_label=field.printed_page_label,
        source_quote=field.source_quote,
        table_id=field.table_id,
        evidence_method=field.extraction_method,
    )
