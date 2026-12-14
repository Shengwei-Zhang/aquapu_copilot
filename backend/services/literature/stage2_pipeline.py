"""One-document Stage 2 profiling, mapping, chunking, and classification."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    LITERATURE_V2_LOCATOR_VERSION,
    LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    ArtifactExecutionProvenance,
    BlockType,
    CandidateContextPack,
    ChunkCategory,
    ChunkClassification,
    ChunkClassificationBatch,
    ContextPackScope,
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentRelationship,
    DocumentType,
    ParsedDocumentArtifact,
    ParseOptions,
    ParseStatus,
    ProfileFieldResolution,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
    SourceBlock,
    SourceFormat,
    SourceTable,
    SourceTableCell,
    Stage2ArtifactMetadata,
    Stage2DocumentProfile,
    Stage2Report,
    Stage2UsageReport,
    StructureAwareChunk,
    TableCandidateType,
    TablePurpose,
    TableSemanticClassification,
    TableSemanticClassificationBatch,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import ContextWindowExceeded, RoutedExecutor
from backend.llm.routing.models import (
    ProviderProvenance,
    RiskLevel,
    RoutedExecutionResult,
    TaskComplexity,
    TaskContext,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.artifacts import (
    read_v2_parsed_artifact,
    write_json,
)
from backend.services.literature.corpus_manifest import (
    is_excluded_gold_hash,
    load_literature_v2_config,
    read_manifest,
)
from backend.services.literature.explicit_table_semantics import (
    EXPLICIT_SAMPLE_GRID_REASON,
    classify_explicit_sample_table,
    secondary_block_ids,
)
from backend.services.literature.file_integrity import (
    FileIntegrityReport,
    FileIntegrityStatus,
    preflight_source_file,
)
from backend.services.literature.parsers import parser_for_source
from backend.services.literature.parsers.base import (
    sha256_file,
    source_document_from_entry,
)
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_chunking import (
    build_structure_aware_chunks,
    estimate_tokens,
    evidence_id_for_source,
)
from backend.services.literature.stage2_section_map_recovery import (
    SECTION_MAP_RECOVERY_POLICY_VERSION,
    ProviderBlockedError,
    SectionMapRecoveryExhausted,
    run_section_map_batch_with_recovery,
)

Stage2Mode = Literal["dry-run", "mock-local", "real"]
Stage2ResponseT = TypeVar("Stage2ResponseT", bound=BaseModel)

PROFILE_PROMPT_VERSION = "literature-document-profile-v1"
SECTION_MAP_PROMPT_VERSION = "literature-section-map-v1.1"
CHUNK_CLASSIFICATION_PROMPT_VERSION = "literature-chunk-classification-v2"
TABLE_SEMANTICS_PROMPT_VERSION = "literature-table-semantics-v1"
TABLE_SEMANTICS_CONTEXT_PLANNING_LIMIT = 35_000
TABLE_SEMANTICS_PAYLOAD_PLANNING_LIMIT = 25_000
STAGE2_PROMPT_VERSIONS = {
    "document_profile": PROFILE_PROMPT_VERSION,
    "section_map": SECTION_MAP_PROMPT_VERSION,
    "section_map_recovery": SECTION_MAP_RECOVERY_POLICY_VERSION,
    "chunk_classification": CHUNK_CLASSIFICATION_PROMPT_VERSION,
    "table_semantics": TABLE_SEMANTICS_PROMPT_VERSION,
    "explicit_sample_grid": EXPLICIT_SAMPLE_GRID_REASON,
}
_PROMPT_FILES = {
    "document_profile": "document_profile_v1.txt",
    "section_map": "section_map_v1.txt",
    "chunk_classification": "chunk_classification_v2.txt",
    "table_semantics": "table_semantics_v1.txt",
}
_STAGE_ORDER = {"preflight": 0, "profile": 1, "classification": 2}


class Stage2BlockedError(ValueError):
    """A source or safety gate refused Stage 2 before provider execution."""


@dataclass(frozen=True)
class Stage2RunResult:
    report: Stage2Report
    usage: Stage2UsageReport
    output_dir: Path
    artifact_paths: dict[str, Path]
    resumed: bool = False

    def json_payload(self, project_root: Path) -> dict[str, Any]:
        return {
            "document_id": self.report.document_id,
            "status": self.report.status,
            "preflight_status": self.report.preflight_status,
            "provider_calls": self.usage.provider_calls,
            "real_provider_calls": self.usage.real_provider_calls,
            "cache_hits": self.usage.cache_hits,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "failures": self.usage.failures,
            "routes": self.usage.routes,
            "resumed": self.resumed,
            "output_dir": _display_path(self.output_dir, project_root),
            "artifacts": {
                key: _display_path(path, project_root) for key, path in self.artifact_paths.items()
            },
            "database_writes": 0,
        }


class Stage2PipelineService:
    """Process one document and stop before scientific fact extraction."""

    def __init__(
        self,
        settings: Settings,
        *,
        executor: RoutedExecutor | None = None,
        on_progress: Callable[[float, str, int, int, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.config = load_literature_v2_config(settings.literature_v2_config)
        self._injected_executor = executor
        self._budgeted_provider: BudgetedRoutedProvider | None = None
        self._usage: Stage2UsageReport | None = None
        self._provider_runs: list[ProviderProvenance] = []
        self._on_progress = on_progress
        self._state_lock = threading.RLock()

    def _report_progress(
        self,
        percent: float,
        phase: str,
        completed: int,
        total: int,
        unit: str,
    ) -> None:
        if self._on_progress is not None:
            self._on_progress(percent, phase, completed, total, unit)

    def _provider_concurrency(
        self,
        *,
        mode: Stage2Mode,
        executor: RoutedExecutor | None,
    ) -> int:
        if mode != "real" or executor is None:
            return 1
        return max(
            1,
            min(
                self.settings.deepseek_max_concurrency,
                self.settings.deepseek_pro_max_concurrency,
            ),
        )

    def run(
        self,
        *,
        manifest_path: Path,
        document_id: str,
        mode: Stage2Mode,
        stop_after: Literal["profile", "classification"],
        resume: bool = True,
        allow_real_api: bool = False,
        budget: RealAPIBudget | None = None,
    ) -> Stage2RunResult:
        entry, source_path = self._source_entry(manifest_path, document_id)
        output_dir = self._output_dir(document_id, mode)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"stage2-{uuid.uuid4().hex[:16]}"
        with RunLock(output_dir / "run.lock", run_id):
            return self._run_locked(
                entry=entry,
                source_path=source_path,
                output_dir=output_dir,
                document_id=document_id,
                mode=mode,
                stop_after=stop_after,
                resume=resume,
                allow_real_api=allow_real_api,
                budget=budget,
            )

    def _run_locked(
        self,
        *,
        entry: CorpusManifestEntry,
        source_path: Path,
        output_dir: Path,
        document_id: str,
        mode: Stage2Mode,
        stop_after: Literal["profile", "classification"],
        resume: bool,
        allow_real_api: bool,
        budget: RealAPIBudget | None,
    ) -> Stage2RunResult:
        preflight = self._preflight(entry, source_path)
        provenance = {
            "dry-run": ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
            "mock-local": ArtifactExecutionProvenance.MOCK_LOCAL,
            "real": ArtifactExecutionProvenance.DEEPSEEK,
        }[mode]
        metadata = Stage2ArtifactMetadata(
            document_id=document_id,
            source_hash=entry.sha256,
            prompt_versions=STAGE2_PROMPT_VERSIONS,
            routing_policy_version=load_routing_policy(self.settings).version,
            provider_provenance=provenance,
        )
        self._usage = Stage2UsageReport(**metadata.model_dump())
        self._runtime_warnings: list[str] = []
        fingerprint = self._fingerprint(entry, metadata)
        checkpoint_path = output_dir / "stage2_checkpoint.json"
        checkpoint = self._load_checkpoint(checkpoint_path)
        fingerprint_ok = bool(checkpoint and checkpoint.get("fingerprint") == fingerprint)
        routing_drift_ok = bool(
            resume
            and checkpoint
            and not fingerprint_ok
            and self._checkpoint_resume_compatible_routing_drift(
                checkpoint=checkpoint,
                entry=entry,
                metadata=metadata,
                output_dir=output_dir,
            )
        )
        if (
            resume
            and checkpoint
            and checkpoint.get("status") != "failed"
            and checkpoint.get("completed_stage") != "interrupted"
            and (fingerprint_ok or routing_drift_ok)
            and self._checkpoint_outputs_valid(checkpoint, output_dir)
            and _STAGE_ORDER.get(str(checkpoint.get("completed_stage")), -1)
            >= _STAGE_ORDER[stop_after]
        ):
            resumed = self._load_completed_result(output_dir, stop_after)
            if resumed is not None:
                if routing_drift_ok:
                    # Refresh fingerprint so later resumes stay zero-billable.
                    self._write_checkpoint(
                        checkpoint_path,
                        fingerprint,
                        str(checkpoint.get("completed_stage") or stop_after),
                        {
                            key: output_dir / str(meta.get("path"))
                            for key, meta in (checkpoint.get("artifacts") or {}).items()
                            if isinstance(meta, dict) and meta.get("path")
                        },
                    )
                return resumed

        if preflight.status not in {
            FileIntegrityStatus.VALID,
            FileIntegrityStatus.RECOVERABLE,
        }:
            return self._blocked_result(
                output_dir=output_dir,
                metadata=metadata,
                preflight=preflight,
                error=f"Stage 2 blocked by preflight: {preflight.status.value}",
            )
        if mode == "real":
            self._require_real_safety(allow_real_api=allow_real_api, budget=budget)
        if mode == "dry-run":
            report = Stage2Report(
                **metadata.model_dump(),
                status="planned",
                preflight_status=preflight.status.value,
                warnings=["Dry-run performed no semantic provider execution."],
            )
            return self._write_reports(output_dir, report, self._usage, {})

        try:
            artifact = self._load_or_parse(entry)
        except Exception as exc:
            return self._failed_result(output_dir, metadata, preflight, exc)
        self._report_progress(3.0, "Native-text parsing", 1, 1, "document")
        if artifact.summary.status in {ParseStatus.PARTIAL, ParseStatus.EMPTY}:
            preflight.status = FileIntegrityStatus.RECOVERABLE
        executor = self._executor(mode=mode, budget=budget)
        profile_path = output_dir / "document_profile.json"
        profile_written = False
        try:
            profile = self._profile_document(artifact, entry, executor, mode)
            self._report_progress(12.0, "Document profile", 1, 1, "profile")
            # Persist the independently validated profile before section mapping.
            # A long thesis can exhaust its cumulative provider budget part-way
            # through section-map batches; retaining this artifact makes that
            # interruption explicitly resumable instead of looking like lost work.
            _write_versioned_json(
                profile_path,
                profile.model_dump(mode="json"),
                self._metadata_with_provider_runs(metadata),
                prompt_version=PROFILE_PROMPT_VERSION,
            )
            profile_written = True
            section_map = self._map_sections(artifact, executor, mode)
        except Exception as exc:
            retained_artifacts = (
                {"document_profile": profile_path} if profile_written else {}
            )
            self._write_interrupted_checkpoint(
                checkpoint_path,
                fingerprint,
                retained_artifacts,
            )
            return self._failed_result(
                output_dir,
                metadata,
                preflight,
                exc,
                retained_artifacts,
            )
        if stop_after == "profile":
            for stale_name in (
                "table_semantics.jsonl",
                "chunks.jsonl",
                "chunk_classification.jsonl",
                "candidate_context_packs.jsonl",
            ):
                (output_dir / stale_name).unlink(missing_ok=True)
        metadata = self._metadata_with_provider_runs(metadata)
        artifact_paths = {
            "document_profile": output_dir / "document_profile.json",
            "section_map": output_dir / "section_map.jsonl",
        }
        _write_versioned_json(
            artifact_paths["document_profile"],
            profile.model_dump(mode="json"),
            metadata,
            prompt_version=PROFILE_PROMPT_VERSION,
        )
        _write_versioned_jsonl(
            artifact_paths["section_map"],
            [section.model_dump(mode="json") for section in section_map.sections],
            metadata,
            prompt_version=SECTION_MAP_PROMPT_VERSION,
        )
        self._write_checkpoint(checkpoint_path, fingerprint, "profile", artifact_paths)
        if stop_after == "profile":
            report = Stage2Report(
                **metadata.model_dump(),
                status="profiled",
                preflight_status=preflight.status.value,
                profile_fields_resolved=_resolved_profile_fields(profile),
                section_count=len(section_map.sections),
            )
            return self._write_reports(
                output_dir,
                report,
                self._require_usage(),
                artifact_paths,
            )

        try:
            table_semantics = self._classify_tables(artifact, executor, mode)
            secondary_blocks = secondary_block_ids(section_map.sections)
            table_semantics = [
                _unresolved_table_semantics(
                    table, "Table occurs in secondary or excluded source context."
                )
                if item.reason == EXPLICIT_SAMPLE_GRID_REASON and table.block_id in secondary_blocks
                else item
                for table, item in zip(artifact.tables, table_semantics, strict=True)
            ]
            self._report_progress(
                76.0,
                "Table semantics",
                len(table_semantics),
                len(artifact.tables),
                "tables",
            )
            chunks = build_structure_aware_chunks(
                artifact,
                section_map.sections,
                self.config.stage2_chunking,
                table_semantics,
            )
            self._report_progress(79.0, "Chunk assembly", len(chunks), len(chunks), "chunks")
            # The grid's sample axis and property columns already establish these
            # chunks' tasks. A second classification can lose the physical evidence.
            explicit_ids = {
                semantic.table_id
                for semantic in table_semantics
                if semantic.reason == EXPLICIT_SAMPLE_GRID_REASON
            }
            remaining_chunks = []
            grid_classifications = []
            for chunk in chunks:
                if (
                    len(chunk.source_table_ids) != 1
                    or chunk.source_table_ids[0] not in explicit_ids
                ):
                    remaining_chunks.append(chunk)
                    continue
                category = (
                    ChunkCategory.FORMULATION
                    if SectionRole.FORMULATION in chunk.section_roles
                    else ChunkCategory.MEASUREMENT
                )
                grid_classifications.append(
                    ChunkClassification(
                        chunk_id=chunk.chunk_id,
                        relevant=True,
                        categories=[ChunkCategory.TABLE, ChunkCategory.SAMPLE_DEFINITION, category],
                        confidence=1.0,
                        reason=EXPLICIT_SAMPLE_GRID_REASON,
                        requires_table_context=True,
                        evidence_ids=chunk.evidence_ids,
                    )
                )
            classifications_by_id = {
                item.chunk_id: item
                for item in [
                    *self._classify_chunks(remaining_chunks, executor, mode), *grid_classifications
                ]
            }
            classifications = [classifications_by_id[chunk.chunk_id] for chunk in chunks]
            packs = build_candidate_context_packs(
                chunks,
                classifications,
                max_tokens=self.config.stage2_chunking.max_context_pack_tokens,
            )
            self._report_progress(98.0, "Context-pack assembly", len(packs), len(packs), "packs")
        except Exception as exc:
            return self._failed_result(
                output_dir,
                metadata,
                preflight,
                exc,
                artifact_paths,
            )
        artifact_paths.update(
            {
                "table_semantics": output_dir / "table_semantics.jsonl",
                "chunks": output_dir / "chunks.jsonl",
                "chunk_classification": output_dir / "chunk_classification.jsonl",
                "candidate_context_packs": output_dir / "candidate_context_packs.jsonl",
            }
        )
        metadata = self._metadata_with_provider_runs(metadata)
        _write_versioned_jsonl(
            artifact_paths["table_semantics"],
            [
                _table_semantic_artifact_row(item, table)
                for item, table in zip(
                    table_semantics,
                    artifact.tables,
                    strict=True,
                )
            ],
            metadata,
            prompt_version=TABLE_SEMANTICS_PROMPT_VERSION,
        )
        _write_versioned_jsonl(
            artifact_paths["chunks"],
            [chunk.model_dump(mode="json") for chunk in chunks],
            metadata,
        )
        _write_versioned_jsonl(
            artifact_paths["chunk_classification"],
            [result.model_dump(mode="json") for result in classifications],
            metadata,
            prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
        )
        _write_versioned_jsonl(
            artifact_paths["candidate_context_packs"],
            [pack.model_dump(mode="json") for pack in packs],
            metadata,
        )
        self._write_checkpoint(
            checkpoint_path,
            fingerprint,
            "classification",
            artifact_paths,
        )
        report = Stage2Report(
            **metadata.model_dump(),
            status="classified",
            preflight_status=preflight.status.value,
            profile_fields_resolved=_resolved_profile_fields(profile),
            section_count=len(section_map.sections),
            chunk_count=len(chunks),
            classified_chunk_count=len(classifications),
            candidate_context_pack_count=len(packs),
            warnings=list(getattr(self, "_runtime_warnings", [])),
        )
        return self._write_reports(
            output_dir,
            report,
            self._require_usage(),
            artifact_paths,
        )

    def load_report(self, document_id: str, mode: Stage2Mode) -> Stage2RunResult:
        output_dir = self._output_dir(document_id, mode)
        report = Stage2Report.model_validate_json(
            (output_dir / "stage2_report.json").read_text(encoding="utf-8")
        )
        usage = Stage2UsageReport.model_validate_json(
            (output_dir / "usage_report.json").read_text(encoding="utf-8")
        )
        paths = {
            path.stem: path
            for path in output_dir.iterdir()
            if path.name
            in {
                "document_profile.json",
                "section_map.jsonl",
                "table_semantics.jsonl",
                "chunks.jsonl",
                "chunk_classification.jsonl",
                "candidate_context_packs.jsonl",
                "usage_report.json",
                "stage2_report.json",
            }
        }
        return Stage2RunResult(report, usage, output_dir, paths, resumed=True)

    def _source_entry(
        self,
        manifest_path: Path,
        document_id: str,
    ) -> tuple[CorpusManifestEntry, Path]:
        entries = read_manifest(manifest_path)
        matches = [entry for entry in entries if entry.document_id == document_id]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one corpus manifest row for {document_id}; found {len(matches)}"
            )
        entry = matches[0]
        if entry.document_id in self.config.gold_compatibility.excluded_document_ids:
            raise Stage2BlockedError("Frozen Gold document is excluded from Stage 2")
        root = self.settings.literature_v2_corpus_root.resolve()
        source_path = (root / entry.relative_path).resolve()
        if not source_path.is_relative_to(root) or not source_path.is_file():
            raise FileNotFoundError(source_path)
        actual_hash = sha256_file(source_path)
        if actual_hash != entry.sha256:
            raise Stage2BlockedError("Source hash does not match corpus manifest")
        if is_excluded_gold_hash(actual_hash, self.config):
            raise Stage2BlockedError("Source bytes match frozen Gold content")
        return entry, source_path

    def _preflight(
        self,
        entry: CorpusManifestEntry,
        source_path: Path,
    ) -> FileIntegrityReport:
        if entry.source_format in {SourceFormat.PDF, SourceFormat.DOCX}:
            return preflight_source_file(source_path, entry.source_format)
        if entry.source_format in {SourceFormat.TXT, SourceFormat.MARKDOWN}:
            try:
                source_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return FileIntegrityReport(
                    path=source_path.as_posix(),
                    source_format=entry.source_format,
                    status=FileIntegrityStatus.UNSUPPORTED,
                    checks={"utf8_readable": False},
                    issues=["Text source is not valid UTF-8"],
                )
            return FileIntegrityReport(
                path=source_path.as_posix(),
                source_format=entry.source_format,
                status=FileIntegrityStatus.VALID,
                checks={"utf8_readable": True},
            )
        return FileIntegrityReport(
            path=source_path.as_posix(),
            source_format=entry.source_format,
            status=FileIntegrityStatus.UNSUPPORTED,
            issues=["Unsupported Stage 2 source format"],
        )

    def _load_or_parse(self, entry: CorpusManifestEntry) -> ParsedDocumentArtifact:
        artifact_dir = self.settings.literature_v2_parsed_root / entry.document_id
        source = source_document_from_entry(entry)
        parser = parser_for_source(
            source,
            corpus_root=self.settings.literature_v2_corpus_root,
            quality_config=self.config.page_quality,
        )
        if (artifact_dir / "artifact_manifest.json").is_file():
            existing = read_v2_parsed_artifact(artifact_dir)
            if existing.parser_version == parser.parser_version:
                return existing
        return parser.parse(
            source,
            options=ParseOptions(
                enable_ocr=False,
                preserve_native_text=True,
                preserve_ocr_text=True,
            ),
        )

    def _executor(
        self,
        *,
        mode: Stage2Mode,
        budget: RealAPIBudget | None,
    ) -> RoutedExecutor | None:
        if self._injected_executor is not None:
            return self._injected_executor
        if mode == "mock-local":
            return None
        assert mode == "real" and budget is not None
        routed_settings = self.settings.model_copy(
            update={
                "llm_provider": "deepseek",
                "deepseek_routing_cache_dir": (self._output_dir("shared", mode).parent / "cache"),
                "deepseek_routing_usage_path": (
                    self._output_dir("shared", mode).parent / "routing_usage.csv"
                ),
                "deepseek_allow_model_fallback": False,
            }
        )
        provider = BudgetedRoutedProvider(
            DeepSeekClient(routed_settings, MockLLMClient()),
            budget,
        )
        self._budgeted_provider = provider
        return create_routed_executor(routed_settings, provider=provider)

    def _profile_document(
        self,
        artifact: ParsedDocumentArtifact,
        entry: CorpusManifestEntry,
        executor: RoutedExecutor | None,
        mode: Stage2Mode,
    ) -> Stage2DocumentProfile:
        if executor is None:
            return _mock_profile(artifact, entry)
        soft_target = (
            executor.policy.profile(TaskType.LITERATURE_DOCUMENT_PROFILE).soft_input_target_tokens
            or 12000
        )
        context = _profile_context(artifact, soft_target)
        response_model = _bound_profile_response_model(entry.document_type)
        response = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
                document_id=entry.document_id,
                document_type=entry.document_type.value,
                language=entry.language.value,
                input_token_estimate=estimate_tokens(context),
                page_count=len(artifact.pages),
                table_count=len(artifact.tables),
                has_ambiguous_fields=(
                    entry.document_type == DocumentType.UNKNOWN
                    or entry.language == DocumentLanguage.UNKNOWN
                    or entry.language == DocumentLanguage.MIXED
                    or entry.document_type
                    in {
                        DocumentType.PATENT,
                        DocumentType.MASTER_THESIS,
                        DocumentType.DOCTORAL_THESIS,
                    }
                ),
            ),
            prompt_name="document_profile",
            user_payload={
                "document_id": entry.document_id,
                "source_hash": entry.sha256,
                "deterministic_candidates": {
                    "document_type": entry.document_type.value,
                    "language": entry.language.value,
                    "filename": entry.original_file_name,
                },
                "source_context": context,
            },
            response_model=response_model,
            prompt_version=PROFILE_PROMPT_VERSION,
            mode=mode,
        )
        profile = _parsed(response, Stage2DocumentProfile)
        if _contains_generic_thesis_alias(response.content):
            self._runtime_warnings.append(
                "Profile document_type exact alias 'thesis' was narrowed to the "
                f"frozen manifest type '{entry.document_type.value}' under "
                "profile-document-type-alias-v1; raw provider content is unchanged."
            )
        profile, warnings = _close_profile_evidence(profile, artifact)
        self._runtime_warnings.extend(warnings)
        _validate_profile_evidence(profile, artifact)
        return profile

    def _map_sections(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: Stage2Mode,
    ) -> SectionMapResponse:
        if executor is None:
            return _mock_section_map(artifact)
        sections: list[SectionMapEntry] = []
        recovery_audit: list[dict[str, Any]] = []
        soft_target = (
            executor.policy.profile(TaskType.LITERATURE_SECTION_MAP).soft_input_target_tokens
            or 12000
        )
        # Patents/theses escalate to Pro thinking; smaller batches leave completion
        # budget for JSON content after long reasoning.
        if _structurally_ambiguous(artifact):
            # Thesis/patent Pro-high reasoning needs more JSON headroom per batch.
            soft_target = min(soft_target, 3000)
        profile = executor.policy.profile(TaskType.LITERATURE_SECTION_MAP)
        model_name = executor.policy.pro_model
        model_context = executor.policy.model_config_for(model_name).context_window
        document_id = artifact.source_document.document_id
        progress_path = self._output_dir(document_id, mode) / "section_map_batch_progress.json"
        progress = self._load_section_map_batch_progress(progress_path)
        batches = list(_block_context_batches(artifact, soft_target))
        completed_batch_count = 0
        total_batch_count = len(batches)
        self._report_progress(
            12.0,
            "Section mapping",
            completed_batch_count,
            total_batch_count,
            "batches",
        )
        batch_results: dict[int, list[SectionMapEntry]] = {}
        pending: list[tuple[int, list[SourceBlock], str]] = []
        completed = progress.get("completed_batches") or {}
        for batch_index, (blocks, _) in enumerate(batches):
            batch_key = hashlib.sha256(
                ",".join(block.block_id for block in blocks).encode("utf-8")
            ).hexdigest()[:16]
            if batch_key in completed:
                saved = completed[batch_key].get("sections") or []
                batch_results[batch_index] = [
                    SectionMapEntry.model_validate(row) for row in saved
                ]
                completed_batch_count += 1
            else:
                pending.append((batch_index, list(blocks), batch_key))

        if completed_batch_count:
            self._report_progress(
                12.0 + (48.0 * completed_batch_count / max(1, total_batch_count)),
                "Section mapping · resumed checkpoints",
                completed_batch_count,
                total_batch_count,
                "batches",
            )

        def persist_section_batch(
            result: tuple[int, list[SourceBlock], str, list[SectionMapEntry], list[dict[str, Any]]],
        ) -> None:
            nonlocal completed_batch_count
            batch_index, blocks, batch_key, batch_sections, batch_audit = result
            batch_results[batch_index] = batch_sections
            recovery_audit.extend(batch_audit)
            progress.setdefault("completed_batches", {})[batch_key] = {
                "block_ids": [block.block_id for block in blocks],
                "sections": [section.model_dump(mode="json") for section in batch_sections],
            }
            self._write_section_map_batch_progress(progress_path, progress)
            completed_batch_count += 1
            self._report_progress(
                12.0 + (48.0 * completed_batch_count / max(1, total_batch_count)),
                "Section mapping",
                completed_batch_count,
                total_batch_count,
                "batches",
            )

        max_workers = self._provider_concurrency(mode=mode, executor=executor)
        if max_workers <= 1 or len(pending) <= 1:
            for batch_index, blocks, batch_key in pending:
                persist_section_batch(
                    self._map_section_batch(
                        batch_index=batch_index,
                        blocks=blocks,
                        batch_key=batch_key,
                        artifact=artifact,
                        executor=executor,
                        mode=mode,
                        profile_max_output=profile.max_output_tokens,
                        model_context=model_context,
                    )
                )
        else:
            failures: list[tuple[int, BaseException]] = []
            with ThreadPoolExecutor(
                max_workers=min(max_workers, len(pending)),
                thread_name_prefix="stage2-section",
            ) as pool:
                futures: dict[
                    Future[
                        tuple[
                            int,
                            list[SourceBlock],
                            str,
                            list[SectionMapEntry],
                            list[dict[str, Any]],
                        ]
                    ],
                    int,
                ] = {
                    pool.submit(
                        self._map_section_batch,
                        batch_index=batch_index,
                        blocks=blocks,
                        batch_key=batch_key,
                        artifact=artifact,
                        executor=executor,
                        mode=mode,
                        profile_max_output=profile.max_output_tokens,
                        model_context=model_context,
                    ): batch_index
                    for batch_index, blocks, batch_key in pending
                }
                for future in as_completed(futures):
                    try:
                        persist_section_batch(future.result())
                    except BaseException as exc:  # noqa: BLE001
                        recovery_audit.extend(getattr(exc, "recovery_audit", []))
                        failures.append((futures[future], exc))
            if failures:
                self._write_section_map_recovery_audit(document_id, mode, recovery_audit)
                failures.sort(key=lambda item: item[0])
                raise failures[0][1]

        sections = [
            section
            for batch_index in range(total_batch_count)
            for section in batch_results[batch_index]
        ]
        self._write_section_map_recovery_audit(document_id, mode, recovery_audit)
        section_map = SectionMapResponse(
            document_id=document_id,
            sections=[
                section.model_copy(
                    update={
                        "section_id": (
                            "SEC-"
                            + hashlib.sha256("|".join(section.source_block_ids).encode())
                            .hexdigest()[:16]
                            .upper()
                        )
                    }
                )
                for section in sections
            ],
        )
        _validate_section_map(section_map, artifact)
        return section_map

    def _map_section_batch(
        self,
        *,
        batch_index: int,
        blocks: list[SourceBlock],
        batch_key: str,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor,
        mode: Stage2Mode,
        profile_max_output: int,
        model_context: int,
    ) -> tuple[
        int,
        list[SourceBlock],
        str,
        list[SectionMapEntry],
        list[dict[str, Any]],
    ]:
        """Map one independent source-block batch without mutating checkpoints."""

        document_id = artifact.source_document.document_id
        remaining = list(blocks)
        batch_sections: list[SectionMapEntry] = []
        all_audit: list[dict[str, Any]] = []
        try:
            for completeness_attempt in range(3):
                batch_audit: list[dict[str, Any]] = []

                def execute_batch(
                    *,
                    context: TaskContext,
                    user_payload: dict[str, Any],
                ) -> RoutedExecutionResult[Any]:
                    return self._execute(
                        executor,
                        context=context,
                        prompt_name="section_map",
                        user_payload=user_payload,
                        response_model=SectionMapResponse,
                        prompt_version=SECTION_MAP_PROMPT_VERSION,
                        mode=mode,
                    )

                def build_context(
                    batch: list[SourceBlock],
                    metadata: dict[str, Any],
                    *,
                    _attempt: int = completeness_attempt,
                ) -> TaskContext:
                    context_text = "\n\n".join(_block_context_line(block) for block in batch)
                    return TaskContext(
                        task_type=TaskType.LITERATURE_SECTION_MAP,
                        document_id=document_id,
                        document_type=artifact.source_document.document_type.value,
                        language=artifact.source_document.language.value,
                        input_token_estimate=estimate_tokens(context_text),
                        page_count=len({block.page_index for block in batch}),
                        table_count=len(artifact.tables),
                        has_ambiguous_fields=_structurally_ambiguous(artifact),
                        has_validation_failures=_attempt > 0
                        or metadata.get("recovery_branch") not in {None, "normal"},
                        metadata=dict(metadata),
                    )

                def build_payload(
                    batch: list[SourceBlock],
                    metadata: dict[str, Any],
                    *,
                    _attempt: int = completeness_attempt,
                ) -> dict[str, Any]:
                    context_text = "\n\n".join(_block_context_line(block) for block in batch)
                    payload: dict[str, Any] = {
                        "document_id": document_id,
                        "blocks": context_text,
                        "recovery_branch": metadata.get("recovery_branch", "normal"),
                    }
                    if _attempt > 0:
                        payload["required_block_ids"] = [block.block_id for block in batch]
                        payload["repair_attempt"] = _attempt
                    return payload

                try:
                    partial_map = run_section_map_batch_with_recovery(
                        document_id=document_id,
                        blocks=remaining,
                        artifact=artifact,
                        execute=execute_batch,
                        parse=lambda result: _normalize_section_evidence(
                            _parsed(result, SectionMapResponse)
                        ),
                        validate_partial=_validate_partial_section_map,
                        build_context=build_context,
                        build_payload=build_payload,
                        base_max_output=profile_max_output,
                        model_context_window=model_context,
                        audit=batch_audit,
                    )
                finally:
                    all_audit.extend(batch_audit)
                batch_sections.extend(partial_map.sections)
                missing = _validate_partial_section_map(partial_map, remaining, artifact)
                if not missing:
                    break
                remaining = [block for block in remaining if block.block_id in missing]
            else:
                raise ValueError("Section-map repair did not cover all supplied blocks")
            batch_map = SectionMapResponse(document_id=document_id, sections=batch_sections)
            _validate_section_subset(batch_map, blocks, artifact)
            return batch_index, blocks, batch_key, batch_sections, all_audit
        except (ProviderBlockedError, SectionMapRecoveryExhausted, ValueError) as exc:
            setattr(exc, "recovery_audit", all_audit)  # noqa: B010
            raise

    def _load_section_map_batch_progress(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {
                "version": "stage2-section-map-batch-progress-v1",
                "completed_batches": {},
            }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload.setdefault("version", "stage2-section-map-batch-progress-v1")
        payload.setdefault("completed_batches", {})
        return payload

    def _write_section_map_batch_progress(self, path: Path, progress: dict[str, Any]) -> None:
        write_json(path, progress)

    def _write_section_map_recovery_audit(
        self,
        document_id: str,
        mode: Stage2Mode,
        audit: list[dict[str, Any]],
    ) -> None:
        if not audit:
            return
        path = self._output_dir(document_id, mode) / "section_map_recovery_audit.json"
        write_json(
            path,
            {
                "document_id": document_id,
                "recovery_policy_version": SECTION_MAP_RECOVERY_POLICY_VERSION,
                "prompt_version": SECTION_MAP_PROMPT_VERSION,
                "attempts": audit,
            },
        )

    def _classify_tables(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: Stage2Mode,
    ) -> list[TableSemanticClassification]:
        results = []
        remaining = []
        for table in artifact.tables:
            explicit = classify_explicit_sample_table(table)
            if explicit is None:
                remaining.append(table)
            else:
                results.append(explicit)
        completed_tables = len(results)
        total_tables = len(artifact.tables)
        self._report_progress(60.0, "Table semantics", 0, total_tables, "tables")
        maximum = self.config.stage2_chunking.table_semantics_batch_max
        simple_tables = [
            table
            for table in remaining
            if table.cells
            and table.header_row_count <= 1
            and not table.review_issues
            and not table.is_cross_page_continuation
        ]
        complex_tables = [table for table in remaining if table not in simple_tables]
        for ambiguous, tables in (
            (False, simple_tables),
            (True, complex_tables),
        ):
            for batch in _table_semantics_batches(
                tables,
                # Complex/native-layout tables carry substantially more cell
                # metadata in the serialized payload than the compact context
                # estimator sees.  Keep them one-per-request so the canonical
                # provider payload stays below the 45k planning ceiling.
                maximum=1 if ambiguous else maximum,
                # Leave deterministic headroom for the system prompt, response
                # schema, routing wrapper, and JSON serialization so the full
                # provider request remains below the 45k planning ceiling.
                max_context_tokens=min(
                    self.config.stage2_chunking.max_context_pack_tokens,
                    TABLE_SEMANTICS_CONTEXT_PLANNING_LIMIT,
                ),
            ):
                if (
                    len(batch) == 1
                    and estimate_tokens(
                        json.dumps(
                            _table_semantics_payload(batch[0]),
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
                    > TABLE_SEMANTICS_PAYLOAD_PLANNING_LIMIT
                ):
                    results.append(
                        _unresolved_table_semantics(
                            batch[0],
                            "Full table payload plus the frozen response contract would "
                            "exceed the 45k serialized-request planning ceiling; all "
                            "physical cells remain available for targeted review.",
                        )
                    )
                    completed_tables += len(batch)
                    self._report_progress(
                        60.0 + 16.0 * completed_tables / max(1, total_tables),
                        "Table semantics",
                        completed_tables,
                        total_tables,
                        "tables",
                    )
                    continue
                if len(batch) == 1 and estimate_tokens(_table_context_text(batch[0])) > (
                    self.config.stage2_chunking.max_context_pack_tokens
                ):
                    results.append(
                        _unresolved_table_semantics(
                            batch[0],
                            "Table context exceeds the bounded semantic-request limit; "
                            "physical cells remain available for targeted review.",
                        )
                    )
                    completed_tables += len(batch)
                    self._report_progress(
                        60.0 + 16.0 * completed_tables / max(1, total_tables),
                        "Table semantics",
                        completed_tables,
                        total_tables,
                        "tables",
                    )
                    continue
                results.extend(
                    self._classify_table_batch(
                        artifact,
                        batch,
                        executor,
                        mode,
                        ambiguous=ambiguous,
                    )
                )
                completed_tables += len(batch)
                self._report_progress(
                    60.0 + 16.0 * completed_tables / max(1, total_tables),
                    "Table semantics",
                    completed_tables,
                    total_tables,
                    "tables",
                )
        by_id = {result.table_id: result for result in results}
        return [by_id[table.table_id] for table in artifact.tables]

    def _classify_table_batch(
        self,
        artifact: ParsedDocumentArtifact,
        batch: list[SourceTable],
        executor: RoutedExecutor | None,
        mode: Stage2Mode,
        *,
        ambiguous: bool,
    ) -> list[TableSemanticClassification]:
        if executor is None:
            response = TableSemanticClassificationBatch(
                results=[_mock_table_semantics(table) for table in batch]
            )
        else:
            routed = self._execute(
                executor,
                context=TaskContext(
                    task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                    complexity=(TaskComplexity.COMPLEX if ambiguous else TaskComplexity.SIMPLE),
                    document_id=artifact.source_document.document_id,
                    document_type=artifact.source_document.document_type.value,
                    language=artifact.source_document.language.value,
                    input_token_estimate=sum(
                        estimate_tokens(_table_context_text(table)) for table in batch
                    ),
                    table_count=len(batch),
                    has_ambiguous_fields=ambiguous,
                    risk_level=(RiskLevel.MEDIUM if ambiguous else RiskLevel.LOW),
                ),
                prompt_name="table_semantics",
                user_payload={
                    "document_id": artifact.source_document.document_id,
                    "tables": [_table_semantics_payload(table) for table in batch],
                },
                response_model=TableSemanticClassificationBatch,
                prompt_version=TABLE_SEMANTICS_PROMPT_VERSION,
                mode=mode,
            )
            response = _parsed(
                routed,
                TableSemanticClassificationBatch,
            )
        # A provider can return a schema-valid but incomplete table batch.  Missing
        # targets are a local uncertainty, not grounds to discard every independent
        # table in the document.  Complete only the missing targets with an explicit
        # review-required disposition; unknown IDs and duplicates remain corrupt.
        response = _complete_missing_table_semantics(batch, response)
        response = _quarantine_invalid_table_semantics(batch, response)
        _validate_table_semantics_batch(batch, response)
        for result in response.results:
            # The reason token certifies the local physical-grid check. A provider's
            # free-text rationale must never grant the same downstream authority.
            if result.reason == EXPLICIT_SAMPLE_GRID_REASON:
                result.reason = "Provider table classification."
        return response.results

    def _classify_chunks(
        self,
        chunks: list[StructureAwareChunk],
        executor: RoutedExecutor | None,
        mode: Stage2Mode,
    ) -> list[ChunkClassification]:
        results: list[ChunkClassification] = []
        model_chunks = [chunk for chunk in chunks if not _is_pure_reference_chunk(chunk)]
        for chunk in chunks:
            if _is_pure_reference_chunk(chunk):
                results.append(
                    ChunkClassification(
                        chunk_id=chunk.chunk_id,
                        relevant=False,
                        categories=[ChunkCategory.REFERENCE],
                        secondary_mention=True,
                        confidence=1.0,
                        reason="Section map identifies reference content.",
                        evidence_ids=chunk.evidence_ids,
                    )
                )
        completed_chunks = len(chunks) - len(model_chunks)
        total_chunks = len(chunks)
        self._report_progress(
            79.0 + 16.0 * completed_chunks / max(1, total_chunks),
            "Chunk classification",
            completed_chunks,
            total_chunks,
            "chunks",
        )
        batches = list(
            _classification_batches(
                model_chunks,
                maximum=self.config.stage2_chunking.classification_batch_max,
                max_context_tokens=self.config.stage2_chunking.max_context_pack_tokens,
            )
        )

        def classify_batch(
            batch_index: int,
            batch: list[StructureAwareChunk],
        ) -> tuple[int, list[StructureAwareChunk], list[ChunkClassification], list[str]]:
            if executor is None:
                response = ChunkClassificationBatch(
                    results=[_mock_chunk_classification(chunk) for chunk in batch]
                )
            else:
                response = self._classify_chunk_batch_with_split(
                    batch=batch,
                    executor=executor,
                    mode=mode,
                )
            response = _quarantine_invalid_chunk_classification_evidence(
                batch,
                response,
            )
            warnings = _validate_classification_batch(batch, response)
            response_by_id = {result.chunk_id: result for result in response.results}
            normalized = [
                _normalize_secondary_classification(
                    chunk,
                    response_by_id[chunk.chunk_id],
                )
                for chunk in batch
            ]
            return batch_index, batch, normalized, warnings

        classified: dict[int, list[ChunkClassification]] = {}

        def persist_classification(
            result: tuple[
                int,
                list[StructureAwareChunk],
                list[ChunkClassification],
                list[str],
            ],
        ) -> None:
            nonlocal completed_chunks
            batch_index, batch, normalized, warnings = result
            classified[batch_index] = normalized
            self._runtime_warnings.extend(warnings)
            completed_chunks += len(batch)
            self._report_progress(
                79.0 + 16.0 * completed_chunks / max(1, total_chunks),
                "Chunk classification",
                completed_chunks,
                total_chunks,
                "chunks",
            )

        max_workers = self._provider_concurrency(mode=mode, executor=executor)
        if max_workers <= 1 or len(batches) <= 1:
            for batch_index, batch in enumerate(batches):
                persist_classification(classify_batch(batch_index, batch))
        else:
            failures: list[tuple[int, BaseException]] = []
            with ThreadPoolExecutor(
                max_workers=min(max_workers, len(batches)),
                thread_name_prefix="stage2-chunk",
            ) as pool:
                futures: dict[
                    Future[
                        tuple[
                            int,
                            list[StructureAwareChunk],
                            list[ChunkClassification],
                            list[str],
                        ]
                    ],
                    int,
                ] = {
                    pool.submit(classify_batch, batch_index, batch): batch_index
                    for batch_index, batch in enumerate(batches)
                }
                for future in as_completed(futures):
                    try:
                        persist_classification(future.result())
                    except BaseException as exc:  # noqa: BLE001
                        failures.append((futures[future], exc))
            if failures:
                failures.sort(key=lambda item: item[0])
                raise failures[0][1]

        for batch_index in range(len(batches)):
            results.extend(classified[batch_index])
        by_chunk = {result.chunk_id: result for result in results}
        return [by_chunk[chunk.chunk_id] for chunk in chunks]

    def _classify_chunk_batch_with_split(
        self,
        *,
        batch: list[StructureAwareChunk],
        executor: RoutedExecutor,
        mode: Stage2Mode,
    ) -> ChunkClassificationBatch:
        """Classify a bounded payload, splitting on the executor's real token gate."""

        ambiguous = any(SectionRole.AMBIGUOUS in chunk.section_roles for chunk in batch)
        task_type = (
            TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS
            if ambiguous
            else TaskType.LITERATURE_CHUNK_CLASSIFICATION
        )
        user_payload = {"chunks": [_chunk_classification_payload(chunk) for chunk in batch]}
        try:
            routed = self._execute(
                executor,
                context=TaskContext(
                    task_type=task_type,
                    complexity=(TaskComplexity.COMPLEX if ambiguous else TaskComplexity.SIMPLE),
                    document_id=batch[0].document_id,
                    input_token_estimate=estimate_tokens(
                        json.dumps(user_payload, ensure_ascii=False)
                    ),
                    has_ambiguous_fields=ambiguous,
                    has_cross_table_context=any(chunk.source_table_ids for chunk in batch),
                    risk_level=RiskLevel.MEDIUM if ambiguous else RiskLevel.LOW,
                    metadata={"recovery_branch": "chunk_payload_bounded"},
                ),
                prompt_name="chunk_classification",
                user_payload=user_payload,
                response_model=ChunkClassificationBatch,
                prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
                mode=mode,
            )
        except ContextWindowExceeded:
            if len(batch) == 1:
                chunk = batch[0]
                with self._state_lock:
                    self._runtime_warnings.append(
                        "Chunk classification retained as explicit unresolved because "
                        f"the single complete chunk exceeds the routed context gate: "
                        f"{chunk.chunk_id}."
                    )
                return ChunkClassificationBatch(
                    results=[_unresolved_oversized_chunk_classification(chunk)]
                )
            midpoint = max(1, len(batch) // 2)
            left = self._classify_chunk_batch_with_split(
                batch=batch[:midpoint],
                executor=executor,
                mode=mode,
            )
            right = self._classify_chunk_batch_with_split(
                batch=batch[midpoint:],
                executor=executor,
                mode=mode,
            )
            return ChunkClassificationBatch(results=[*left.results, *right.results])
        return _parsed(routed, ChunkClassificationBatch)

    def _execute(
        self,
        executor: RoutedExecutor,
        *,
        context: TaskContext,
        prompt_name: str,
        user_payload: dict[str, Any],
        response_model: type[Stage2ResponseT],
        prompt_version: str,
        mode: Stage2Mode,
    ) -> RoutedExecutionResult[Stage2ResponseT]:
        prompt = _load_prompt(self.settings.project_root, prompt_name)
        try:
            result = executor.execute(
                context=context,
                messages=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False),
                    },
                ],
                response_model=response_model,
                prompt_version=prompt_version,
                schema_version=LITERATURE_V2_STAGE2_SCHEMA_VERSION,
                allow_model_fallback=False,
            )
        except Exception:
            with self._state_lock:
                self._require_usage().failures += 1
            raise
        with self._state_lock:
            usage = self._require_usage()
            usage.cache_hits += int(result.cache_hit)
            usage.provider_calls += int(not result.cache_hit)
            usage.real_provider_calls += int(mode == "real" and not result.cache_hit)
            usage.input_tokens += result.input_tokens or 0
            usage.output_tokens += result.output_tokens or 0
            usage.maximum_full_request_tokens = max(
                usage.maximum_full_request_tokens,
                result.full_request_token_estimate,
            )
            usage.soft_limit_exceeded_count += int(result.soft_limit_exceeded)
            self._provider_runs.extend(result.provider_provenance)
            usage.routes.append(
                f"{context.task_type.value}:{result.route_decision.model_tier.value}:"
                f"{result.route_decision.thinking_mode.value}"
            )
        return result

    def _metadata_with_provider_runs(
        self,
        metadata: Stage2ArtifactMetadata,
    ) -> Stage2ArtifactMetadata:
        return metadata.model_copy(update={"provider_runs": list(self._provider_runs)})

    def _require_real_safety(
        self,
        *,
        allow_real_api: bool,
        budget: RealAPIBudget | None,
    ) -> None:
        missing: list[str] = []
        if not allow_real_api:
            missing.append("--allow-real-api")
        if not self.settings.aquapu_allow_real_api:
            missing.append("AQUAPU_ALLOW_REAL_API=true")
        if not self.settings.deepseek_api_key:
            missing.append("DEEPSEEK_API_KEY")
        if budget is None:
            missing.append("explicit call/input/output limits")
        if missing:
            raise Stage2BlockedError(
                "Real DeepSeek Stage 2 refused; missing: " + ", ".join(missing)
            )

    def _blocked_result(
        self,
        *,
        output_dir: Path,
        metadata: Stage2ArtifactMetadata,
        preflight: FileIntegrityReport,
        error: str,
    ) -> Stage2RunResult:
        usage = self._require_usage()
        report = Stage2Report(
            **metadata.model_dump(),
            status="blocked",
            preflight_status=preflight.status.value,
            errors=[error, *preflight.issues],
        )
        return self._write_reports(output_dir, report, usage, {})

    def _failed_result(
        self,
        output_dir: Path,
        metadata: Stage2ArtifactMetadata,
        preflight: FileIntegrityReport,
        error: Exception,
        artifact_paths: dict[str, Path] | None = None,
    ) -> Stage2RunResult:
        usage = self._require_usage()
        metadata = self._metadata_with_provider_runs(metadata)
        usage.failures = max(1, usage.failures)
        report = Stage2Report(
            **metadata.model_dump(),
            status="failed",
            preflight_status=preflight.status.value,
            errors=[f"{type(error).__name__}: {error}"],
        )
        return self._write_reports(
            output_dir,
            report,
            usage,
            artifact_paths or {},
        )

    def _write_reports(
        self,
        output_dir: Path,
        report: Stage2Report,
        usage: Stage2UsageReport,
        artifact_paths: dict[str, Path],
    ) -> Stage2RunResult:
        usage = usage.model_copy(update={"provider_runs": list(self._provider_runs)})
        report = report.model_copy(update={"provider_runs": list(self._provider_runs)})
        if self._budgeted_provider is not None:
            budget_usage = self._budgeted_provider.snapshot()
            usage.provider_calls = budget_usage["billable_calls"]
            usage.real_provider_calls = budget_usage["billable_calls"]
            usage.input_tokens = budget_usage["input_tokens"]
            usage.output_tokens = budget_usage["output_tokens"]
        usage_path = output_dir / "usage_report.json"
        report_path = output_dir / "stage2_report.json"
        write_json(usage_path, usage.model_dump(mode="json"))
        write_json(report_path, report.model_dump(mode="json"))
        if report.status in {"profiled", "classified"}:
            validation = validate_stage2_artifact_set(output_dir)
            if not validation["valid"]:
                report = report.model_copy(
                    update={
                        "status": "failed",
                        "errors": [
                            *report.errors,
                            *[str(issue) for issue in validation["issues"]],
                        ],
                    }
                )
                write_json(report_path, report.model_dump(mode="json"))
        paths = {
            **artifact_paths,
            "usage_report": usage_path,
            "stage2_report": report_path,
        }
        return Stage2RunResult(report, usage, output_dir, paths)

    def _load_completed_result(
        self,
        output_dir: Path,
        stop_after: str,
    ) -> Stage2RunResult | None:
        required = {
            "profile": {"document_profile.json", "section_map.jsonl"},
            "classification": {
                "document_profile.json",
                "section_map.jsonl",
                "table_semantics.jsonl",
                "chunks.jsonl",
                "chunk_classification.jsonl",
                "candidate_context_packs.jsonl",
            },
        }[stop_after]
        if not all((output_dir / filename).is_file() for filename in required):
            return None
        if not (output_dir / "stage2_report.json").is_file():
            return None
        result = self.load_report(
            output_dir.name,
            "real" if output_dir.parent.name == "real" else "mock-local",
        )
        return Stage2RunResult(
            result.report.model_copy(update={"checkpoint_hits": result.report.checkpoint_hits + 1}),
            result.usage,
            result.output_dir,
            result.artifact_paths,
            resumed=True,
        )

    def _fingerprint(
        self,
        entry: CorpusManifestEntry,
        metadata: Stage2ArtifactMetadata,
    ) -> str:
        return hashlib.sha256(
            json.dumps(
                {
                    "source_hash": entry.sha256,
                    "schema_version": metadata.schema_version,
                    "prompt_versions": metadata.prompt_versions,
                    "routing_policy_version": metadata.routing_policy_version,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def _checkpoint_resume_compatible_routing_drift(
        self,
        *,
        checkpoint: dict[str, Any],
        entry: CorpusManifestEntry,
        metadata: Stage2ArtifactMetadata,
        output_dir: Path,
    ) -> bool:
        """Allow resume when only routing_policy_version changed (no re-bill)."""

        del checkpoint
        report_path = output_dir / "stage2_report.json"
        if not report_path.is_file():
            return False
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(report, dict):
            return False
        if str(report.get("source_hash") or "") != entry.sha256:
            return False
        if str(report.get("schema_version") or "") != metadata.schema_version:
            return False
        if report.get("prompt_versions") != metadata.prompt_versions:
            return False
        # Routing version may differ after policy bumps that do not invalidate
        # already-validated Stage 2 artifacts.
        return report.get("status") in {"classified", "profiled", "completed"}

    def _load_checkpoint(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def _write_checkpoint(
        self,
        path: Path,
        fingerprint: str,
        completed_stage: str,
        artifacts: dict[str, Path],
    ) -> None:
        write_json(
            path,
            {
                "fingerprint": fingerprint,
                "completed_stage": completed_stage,
                "status": "ok",
                "artifacts": {
                    key: {
                        "path": value.name,
                        "sha256": sha256_file(value),
                    }
                    for key, value in artifacts.items()
                },
            },
        )

    def _write_interrupted_checkpoint(
        self,
        path: Path,
        fingerprint: str,
        artifacts: dict[str, Path] | None = None,
    ) -> None:
        """Mark incomplete work so resume cannot treat it as a successful checkpoint."""

        retained = artifacts or {}
        write_json(
            path,
            {
                "fingerprint": fingerprint,
                "completed_stage": "interrupted",
                "status": "failed",
                "artifacts": {
                    key: {
                        "path": value.name,
                        "sha256": sha256_file(value),
                    }
                    for key, value in retained.items()
                    if value.is_file()
                },
            },
        )

    def _checkpoint_outputs_valid(
        self,
        checkpoint: dict[str, Any],
        output_dir: Path,
    ) -> bool:
        if checkpoint.get("status") in {"failed", "interrupted"}:
            return False
        if checkpoint.get("completed_stage") == "interrupted":
            return False
        artifacts = checkpoint.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            return False
        for value in artifacts.values():
            if not isinstance(value, dict):
                return False
            filename = value.get("path")
            expected_hash = value.get("sha256")
            if not isinstance(filename, str) or not isinstance(expected_hash, str):
                return False
            path = output_dir / filename
            if not path.is_file() or sha256_file(path) != expected_hash:
                return False
            # Partial/empty section maps must never validate as resume-ready.
            if filename == "section_map.jsonl":
                try:
                    rows = [
                        line
                        for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                except OSError:
                    return False
                if not rows:
                    return False
        return True

    def _output_dir(self, document_id: str, mode: Stage2Mode) -> Path:
        if mode == "dry-run":
            return self.settings.literature_v2_dry_run_reports_root / "stage2" / document_id
        provider = "real" if mode == "real" else "mock"
        return self.settings.literature_v2_stage2_root / provider / document_id

    def _require_usage(self) -> Stage2UsageReport:
        if self._usage is None:
            raise RuntimeError("Stage 2 usage was not initialized")
        return self._usage


def build_candidate_context_packs(
    chunks: list[StructureAwareChunk],
    classifications: list[ChunkClassification],
    *,
    max_tokens: int,
) -> list[CandidateContextPack]:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    classifications_by_id = {item.chunk_id: item for item in classifications}
    packs_by_identity: dict[str, CandidateContextPack] = {}
    for classification in classifications:
        if not classification.relevant and ChunkCategory.AMBIGUOUS not in classification.categories:
            continue
        scope = (
            ContextPackScope.SECONDARY
            if classification.secondary_mention
            else (
                ContextPackScope.REVIEW
                if ChunkCategory.AMBIGUOUS in classification.categories
                else ContextPackScope.PRIMARY
            )
        )
        chunk = by_id[classification.chunk_id]
        selected = [chunk]
        if classification.requires_previous_context and chunk.previous_chunk_id:
            selected.insert(0, by_id[chunk.previous_chunk_id])
        if classification.requires_next_context and chunk.next_chunk_id:
            selected.append(by_id[chunk.next_chunk_id])
        total = sum(item.token_estimate for item in selected)
        while total > max_tokens and len(selected) > 1:
            selected.pop()
            total = sum(item.token_estimate for item in selected)
        chunk_ids = list(dict.fromkeys(item.chunk_id for item in selected))
        categories = list(
            dict.fromkeys(
                category
                for chunk_id in chunk_ids
                for category in classifications_by_id.get(
                    chunk_id,
                    classification,
                ).categories
            )
        )
        evidence_ids = list(
            dict.fromkeys(evidence_id for item in selected for evidence_id in item.evidence_ids)
        )
        table_context_ids = list(
            dict.fromkeys(table_id for item in selected for table_id in item.source_table_ids)
        )
        canonical_payload = {
            "document_id": chunk.document_id,
            "chunk_ids": chunk_ids,
            "categories": sorted(category.value for category in categories),
            "table_context_ids": table_context_ids,
            "requires_previous_context": classification.requires_previous_context,
            "requires_next_context": classification.requires_next_context,
            "requires_table_context": classification.requires_table_context,
            "context_scope": scope.value,
            "schema_version": LITERATURE_V2_STAGE2_SCHEMA_VERSION,
        }
        canonical_identity = hashlib.sha256(
            json.dumps(
                canonical_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        pack = CandidateContextPack(
            context_pack_id=f"CTX-{canonical_identity[:20].upper()}",
            document_id=chunk.document_id,
            chunk_ids=chunk_ids,
            categories=categories,
            token_estimate=max(1, total),
            context_scope=scope,
            table_context_ids=table_context_ids,
            canonical_semantic_identity=canonical_identity,
            requires_previous_context=classification.requires_previous_context,
            requires_next_context=classification.requires_next_context,
            requires_table_context=classification.requires_table_context,
            evidence_ids=evidence_ids,
        )
        packs_by_identity.setdefault(canonical_identity, pack)
    return list(packs_by_identity.values())


def validate_stage2_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = {
        "document_profile.json",
        "section_map.jsonl",
        "usage_report.json",
        "stage2_report.json",
    }
    issues: list[str] = []
    report_path = output_dir / "stage2_report.json"
    if report_path.is_file():
        try:
            early_report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            early_report = None
        if isinstance(early_report, dict) and early_report.get("status") == "failed":
            reported_issues = [str(error) for error in (early_report.get("errors") or [])]
            budget_issues = [
                error for error in reported_issues if "ProviderBudgetExceeded" in error
            ]
            if budget_issues:
                return {
                    "valid": False,
                    "status": "budget_blocked",
                    "issues": budget_issues,
                }
            # Missing final artifacts are expected after a provider/schema/evidence
            # failure.  Preserve the primary Stage 2 error instead of replacing it
            # with a misleading secondary "missing artifacts" corruption message.
            if reported_issues:
                return {
                    "valid": False,
                    "status": "failed",
                    "issues": reported_issues,
                }
    missing = sorted(filename for filename in required if not (output_dir / filename).is_file())
    if missing:
        issues.append(f"Missing Stage 2 artifacts: {', '.join(missing)}")
        return {"valid": False, "status": "corrupt", "issues": issues}
    try:
        report = json.loads((output_dir / "stage2_report.json").read_text(encoding="utf-8"))
        if report.get("status") not in {"profiled", "classified"}:
            return {
                "valid": False,
                "status": "corrupt",
                "issues": [f"Stage 2 status is not complete: {report.get('status')}"],
            }
        if report.get("status") == "classified":
            final_required = {
                "table_semantics.jsonl",
                "chunks.jsonl",
                "chunk_classification.jsonl",
                "candidate_context_packs.jsonl",
            }
            missing_final = sorted(
                filename for filename in final_required if not (output_dir / filename).is_file()
            )
            if missing_final:
                return {
                    "valid": False,
                    "status": "corrupt",
                    "issues": ["Missing final Stage 2 artifacts: " + ", ".join(missing_final)],
                }
        profile = json.loads((output_dir / "document_profile.json").read_text(encoding="utf-8"))
        section_rows = _read_jsonl(output_dir / "section_map.jsonl")
        table_semantic_rows = (
            _read_jsonl(output_dir / "table_semantics.jsonl")
            if (output_dir / "table_semantics.jsonl").is_file()
            else []
        )
        chunk_rows = (
            _read_jsonl(output_dir / "chunks.jsonl")
            if (output_dir / "chunks.jsonl").is_file()
            else []
        )
        classification_rows = (
            _read_jsonl(output_dir / "chunk_classification.jsonl")
            if (output_dir / "chunk_classification.jsonl").is_file()
            else []
        )
        pack_rows = (
            _read_jsonl(output_dir / "candidate_context_packs.jsonl")
            if (output_dir / "candidate_context_packs.jsonl").is_file()
            else []
        )
        usage = json.loads((output_dir / "usage_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "valid": False,
            "status": "corrupt",
            "issues": [f"Unreadable Stage 2 artifact: {type(exc).__name__}: {exc}"],
        }
    records = [
        profile,
        *section_rows,
        *table_semantic_rows,
        *chunk_rows,
        *classification_rows,
        *pack_rows,
        usage,
        report,
    ]
    source_hash_values = [
        record.get("source_hash") for record in records if isinstance(record, dict)
    ]
    source_hashes = {
        value for value in source_hash_values if isinstance(value, str) and len(value) == 64
    }
    if (
        len(source_hashes) != 1
        or len(source_hash_values) != len(records)
        or any(value not in source_hashes for value in source_hash_values)
    ):
        issues.append("Stage 2 source_hash pins are missing or inconsistent")
    for record in records:
        if not isinstance(record, dict):
            issues.append("Stage 2 artifact record is not an object")
            continue
        for field in (
            "schema_version",
            "field_dictionary_version",
            "locator_version",
            "artifact_version",
            "routing_policy_version",
            "provider_provenance",
        ):
            if not record.get(field):
                issues.append(f"Stage 2 artifact record is missing {field}")
    chunk_ids = {str(row.get("chunk_id")) for row in chunk_rows}
    classified_ids = {str(row.get("chunk_id")) for row in classification_rows}
    if (
        chunk_ids != classified_ids
        or len(chunk_ids) != len(chunk_rows)
        or len(classified_ids) != len(classification_rows)
    ):
        issues.append("Chunk/classification IDs are incomplete or duplicated")
    for pack in pack_rows:
        if set(str(value) for value in pack.get("chunk_ids", [])) - chunk_ids:
            issues.append("Candidate context pack references an unknown chunk")
    pack_ids = [str(pack.get("context_pack_id")) for pack in pack_rows]
    if len(pack_ids) != len(set(pack_ids)):
        issues.append("Candidate context packs contain duplicate context_pack_id")
    payloads_by_id: dict[str, set[str]] = {}
    canonical_to_ids: dict[str, set[str]] = {}
    for pack in pack_rows:
        pack_id = str(pack.get("context_pack_id"))
        payload_hash = hashlib.sha256(
            json.dumps(pack, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        payloads_by_id.setdefault(pack_id, set()).add(payload_hash)
        expected_identity = _canonical_pack_identity_from_row(pack)
        declared_identity = str(pack.get("canonical_semantic_identity") or "")
        if expected_identity != declared_identity:
            issues.append("Candidate context pack canonical identity is invalid")
        expected_id = f"CTX-{expected_identity[:20].upper()}"
        if pack_id != expected_id:
            issues.append("Candidate context_pack_id does not match canonical identity")
        canonical_to_ids.setdefault(expected_identity, set()).add(pack_id)
    if any(len(payloads) > 1 for payloads in payloads_by_id.values()):
        issues.append("Same context_pack_id maps to different payloads")
    if any(len(ids) > 1 for ids in canonical_to_ids.values()):
        issues.append("Different context_pack_id values share one semantic identity")
    table_ids = [str(row.get("table_id")) for row in table_semantic_rows]
    if len(table_ids) != len(set(table_ids)):
        issues.append("Table semantic artifacts contain duplicate table_id")
    extraction_table_ids = {
        str(table_id) for row in chunk_rows for table_id in row.get("source_table_ids", [])
    }
    pack_table_ids = {
        str(table_id) for row in pack_rows for table_id in row.get("table_context_ids", [])
    }
    for table in table_semantic_rows:
        table_id = str(table.get("table_id"))
        candidate_type = table.get("candidate_type")
        if candidate_type in {"figure_axis", "layout_noise"} and (
            table_id in extraction_table_ids or table_id in pack_table_ids
        ):
            issues.append("Rejected table candidate entered extraction context")
        physical_cells = table.get("physical_cells", [])
        if (
            candidate_type == "data_table"
            and not physical_cells
            and not table.get("review_required")
        ):
            issues.append("Data table without physical cells is not marked for review")
        raw_cell_text = {
            str(cell.get("raw_text", "")) for cell in physical_cells if isinstance(cell, dict)
        }
        for cell in physical_cells:
            locator = cell.get("locator", {})
            if (
                locator.get("source_table_id") != table_id
                or locator.get("source_cell_ids") != [cell.get("cell_id")]
                or locator.get("table_row_index") != cell.get("row_index")
                or locator.get("table_column_index") != cell.get("column_index")
            ):
                issues.append("Table-cell evidence locator is inconsistent")
            if set(locator.get("table_header_path", [])) - raw_cell_text:
                issues.append("Table locator header path is not original text")
    for record in records:
        if (
            isinstance(record, dict)
            and record.get("provider_provenance") == "provider"
            and record.get("schema_version") == LITERATURE_V2_STAGE2_SCHEMA_VERSION
        ):
            issues.append("Formal Stage 2 provenance must name deepseek, not provider")
        for run in record.get("provider_runs", []) if isinstance(record, dict) else []:
            if run.get("provider") != "deepseek":
                issues.append("Provider run provenance is not DeepSeek")
            for field in (
                "route_scenario",
                "configured_model_alias",
                "resolved_model_name",
                "model_tier",
                "thinking_mode",
                "request_hash",
                "response_hash",
            ):
                if not run.get(field):
                    issues.append(f"Provider provenance is missing {field}")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


def _canonical_pack_identity_from_row(pack: dict[str, Any]) -> str:
    payload = {
        "document_id": pack.get("document_id"),
        "chunk_ids": list(dict.fromkeys(pack.get("chunk_ids", []))),
        "categories": sorted(pack.get("categories", [])),
        "table_context_ids": list(dict.fromkeys(pack.get("table_context_ids", []))),
        "requires_previous_context": bool(pack.get("requires_previous_context")),
        "requires_next_context": bool(pack.get("requires_next_context")),
        "requires_table_context": bool(pack.get("requires_table_context")),
        "context_scope": pack.get("context_scope"),
        "schema_version": pack.get("schema_version"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _table_context_text(table: SourceTable) -> str:
    return "\n".join(
        [
            table.caption or "",
            *[
                f"{cell.cell_id}|r{cell.row_index}|c{cell.column_index}|{cell.raw_text}"
                for cell in table.cells
            ],
        ]
    )


def _table_semantics_payload(table: SourceTable) -> dict[str, Any]:
    return {
        "table_id": table.table_id,
        "caption": table.caption,
        "source_page_id": table.source_page_id,
        "pdf_page_index": table.pdf_page_index,
        "candidate_origin": table.candidate_origin,
        "continuation_group_id": table.continuation_group_id,
        "is_cross_page_continuation": table.is_cross_page_continuation,
        "review_issues": table.review_issues,
        "caption_evidence_id": table.caption_evidence_id,
        "cells": [
            {
                "cell_id": cell.cell_id,
                "row_index": cell.row_index,
                "column_index": cell.column_index,
                "row_span": cell.row_span,
                "column_span": cell.column_span,
                "raw_text": cell.raw_text,
                "evidence_id": evidence_id_for_source(cell.cell_id),
            }
            for cell in table.cells
        ],
    }


def _table_semantic_artifact_row(
    semantic: TableSemanticClassification,
    table: SourceTable,
) -> dict[str, Any]:
    return {
        **semantic.model_dump(mode="json"),
        "caption": table.caption,
        "source_page_id": table.source_page_id,
        "pdf_page_index": table.pdf_page_index,
        "bbox": table.bbox,
        "caption_evidence_id": table.caption_evidence_id,
        "candidate_origin": table.candidate_origin,
        "continuation_group_id": table.continuation_group_id,
        "is_cross_page_continuation": table.is_cross_page_continuation,
        "physical_cells": [
            {
                "cell_id": cell.cell_id,
                "row_index": cell.row_index,
                "column_index": cell.column_index,
                "row_span": cell.row_span,
                "column_span": cell.column_span,
                "raw_text": cell.raw_text,
                "bbox": cell.bbox,
                "evidence_id": evidence_id_for_source(cell.cell_id),
                "locator": {
                    "locator_type": "table_cell",
                    "locator_version": LITERATURE_V2_LOCATOR_VERSION,
                    "source_page_id": table.source_page_id,
                    "pdf_page_index": table.pdf_page_index,
                    "source_block_id": table.block_id,
                    "source_table_id": table.table_id,
                    "source_cell_ids": [cell.cell_id],
                    "table_row_index": cell.row_index,
                    "table_column_index": cell.column_index,
                    "table_header_path": _table_header_path(table, cell),
                    "bbox": cell.bbox,
                    "source_checksum": cell.source_checksum,
                    "parse_method": table.extraction_method,
                },
            }
            for cell in table.cells
        ],
        "physical_cell_recovery_status": ("resolved" if table.cells else "unresolved"),
        "physical_review_issues": table.review_issues,
    }


def _table_header_path(
    table: SourceTable,
    target: SourceTableCell,
) -> list[str]:
    headers = [
        cell.raw_text.strip()
        for cell in table.cells
        if cell.column_index <= target.column_index < cell.column_index + cell.column_span
        and cell.row_index
        < min(
            target.row_index,
            max(1, table.header_row_count),
        )
        and cell.raw_text.strip()
    ]
    row_label = next(
        (
            cell.raw_text.strip()
            for cell in table.cells
            if cell.row_index == target.row_index
            and cell.column_index == 0
            and cell.raw_text.strip()
        ),
        "",
    )
    return list(dict.fromkeys([*headers, *([row_label] if row_label else [])]))


def _mock_table_semantics(table: SourceTable) -> TableSemanticClassification:
    text = _table_context_text(table).casefold()
    if any(
        marker in text for marker in ("binding energy", "temperature (", "intensity", "time (day)")
    ):
        candidate_type = TableCandidateType.FIGURE_AXIS
    elif (
        table.caption
        or table.candidate_origin == "caption_bounded_text_geometry"
        or (
            table.row_count >= 2
            and table.column_count >= 2
            and any(
                marker in text
                for marker in (
                    "sample",
                    "property",
                    "strength",
                    "composition",
                    "condition",
                )
            )
        )
    ):
        candidate_type = TableCandidateType.DATA_TABLE
    elif not table.cells:
        candidate_type = TableCandidateType.UNCERTAIN
    else:
        candidate_type = TableCandidateType.LAYOUT_NOISE
    purposes: list[TablePurpose] = []
    for markers, purpose in (
        (("composition", "formulation", "配方"), TablePurpose.FORMULATION),
        (("sample", "designation", "样品"), TablePurpose.SAMPLE_DEFINITION),
        (("procedure", "condition", "步骤"), TablePurpose.PROCEDURE),
        (("test", "astm"), TablePurpose.TEST_CONDITION),
        (
            ("strength", "modulus", "elongation", "measurement"),
            TablePurpose.MEASUREMENT,
        ),
    ):
        if any(marker in text for marker in markers):
            purposes.append(purpose)
    if not purposes:
        purposes = [TablePurpose.UNRELATED]
    evidence = [
        *([table.caption_evidence_id] if table.caption_evidence_id else []),
        *[evidence_id_for_source(cell.cell_id) for cell in table.cells],
    ]
    if not evidence:
        evidence = [evidence_id_for_source(table.table_id)]
    review_issues = list(table.review_issues)
    if not table.cells and not review_issues:
        review_issues.append("Physical cells are unresolved.")
    return TableSemanticClassification(
        table_id=table.table_id,
        candidate_type=candidate_type,
        purposes=list(dict.fromkeys(purposes)),
        header_cell_ids=[
            cell.cell_id for cell in table.cells if cell.row_index < max(1, table.header_row_count)
        ],
        sample_column_cell_ids=[
            cell.cell_id
            for cell in table.cells
            if cell.column_index == 0 and cell.row_index >= table.header_row_count
        ],
        review_required=(
            candidate_type == TableCandidateType.UNCERTAIN or bool(table.review_issues)
        ),
        review_issues=review_issues,
        confidence=0.8 if candidate_type != TableCandidateType.UNCERTAIN else 0.4,
        reason="Mock-local table semantics from deterministic synthetic signals.",
        evidence_ids=evidence,
    )


def _validate_table_semantics_batch(
    tables: list[SourceTable],
    response: TableSemanticClassificationBatch,
) -> None:
    expected = {table.table_id for table in tables}
    actual = [result.table_id for result in response.results]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Table semantic IDs must cover supplied tables exactly once")
    by_id = {table.table_id: table for table in tables}
    for result in response.results:
        table = by_id[result.table_id]
        cell_ids = {cell.cell_id for cell in table.cells}
        referenced_cells = {
            *result.header_cell_ids,
            *result.sample_column_cell_ids,
            *result.material_row_cell_ids,
            *[mapping.source_cell_id for mapping in result.header_mappings],
            *[
                parent
                for mapping in result.header_mappings
                for parent in mapping.parent_header_cell_ids
            ],
        }
        if referenced_cells - cell_ids:
            raise ValueError(f"Table {result.table_id} semantics reference unknown cells")
        known_evidence = {
            evidence_id_for_source(table.table_id),
            *([table.caption_evidence_id] if table.caption_evidence_id else []),
            *[evidence_id_for_source(cell.cell_id) for cell in table.cells],
        }
        if set(result.evidence_ids) - known_evidence:
            raise ValueError(f"Table {result.table_id} semantics cite unknown evidence")
        if not table.cells and (not result.review_required or not result.review_issues):
            raise ValueError(f"Table {result.table_id} without physical cells requires review")


def _complete_missing_table_semantics(
    tables: list[SourceTable],
    response: TableSemanticClassificationBatch,
) -> TableSemanticClassificationBatch:
    """Conservatively account for omitted table targets without inventing semantics."""

    expected = {table.table_id for table in tables}
    actual = [result.table_id for result in response.results]
    unknown = sorted(set(actual) - expected)
    if unknown:
        raise ValueError(f"Table semantics contain unknown IDs: {', '.join(unknown)}")
    if len(actual) != len(set(actual)):
        raise ValueError("Table semantics contain duplicate table IDs")
    by_id = {result.table_id: result for result in response.results}
    for table in tables:
        if table.table_id in by_id:
            continue
        unresolved = _unresolved_table_semantics(
            table,
            "Provider omitted this table from a schema-valid batch; "
            "semantic classification remains explicitly unresolved.",
        )
        by_id[table.table_id] = unresolved
    return TableSemanticClassificationBatch(results=[by_id[table.table_id] for table in tables])


def _quarantine_invalid_table_semantics(
    tables: list[SourceTable],
    response: TableSemanticClassificationBatch,
) -> TableSemanticClassificationBatch:
    """Keep independent tables moving when a result cites out-of-pack provenance."""

    by_id = {table.table_id: table for table in tables}
    normalized: list[TableSemanticClassification] = []
    for result in response.results:
        table = by_id.get(result.table_id)
        if table is None:
            normalized.append(result)
            continue
        try:
            _validate_table_semantics_batch(
                [table],
                TableSemanticClassificationBatch(results=[result]),
            )
        except ValueError as exc:
            message = str(exc)
            if "cite unknown evidence" not in message and "reference unknown cells" not in message:
                raise
            normalized.append(
                _unresolved_table_semantics(
                    table,
                    "Provider table semantics referenced provenance outside the frozen "
                    "table pack; the raw suggestion remains lineage only.",
                )
            )
        else:
            normalized.append(result)
    return TableSemanticClassificationBatch(results=normalized)


def _unresolved_table_semantics(
    table: SourceTable,
    reason: str,
) -> TableSemanticClassification:
    return _mock_table_semantics(table).model_copy(
        update={
            "candidate_type": TableCandidateType.UNCERTAIN,
            "purposes": [TablePurpose.UNRESOLVED],
            "review_required": True,
            "review_issues": [reason],
            "confidence": 0.0,
            "reason": "Explicit unresolved table-semantic disposition.",
        }
    )


def _table_semantics_batches(
    tables: list[SourceTable],
    *,
    maximum: int,
    max_context_tokens: int,
) -> list[list[SourceTable]]:
    """Pack independent tables by both target count and serialized context size."""

    batches: list[list[SourceTable]] = []
    current: list[SourceTable] = []
    current_tokens = 0
    for table in tables:
        tokens = estimate_tokens(_table_context_text(table))
        if current and (len(current) >= maximum or current_tokens + tokens > max_context_tokens):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(table)
        current_tokens += tokens
        if len(current) >= maximum or tokens > max_context_tokens:
            batches.append(current)
            current = []
            current_tokens = 0
    if current:
        batches.append(current)
    return batches


def _mock_profile(
    artifact: ParsedDocumentArtifact,
    entry: CorpusManifestEntry,
) -> Stage2DocumentProfile:
    evidence_ids = _all_evidence_ids(artifact)
    first_evidence = evidence_ids[:1]
    first_heading = next(
        (
            block.raw_text.strip()
            for block in artifact.blocks
            if block.block_type.value == "heading" and block.raw_text.strip()
        ),
        None,
    )

    def resolved(value: str | int | list[str] | None) -> ProfileFieldResolution:
        if value is None or value == "unknown":
            return ProfileFieldResolution(
                value=None,
                unresolved=True,
                reason="Synthetic mock has insufficient evidence.",
            )
        return ProfileFieldResolution(value=value, evidence_ids=first_evidence)

    likely = [
        block.block_id
        for block in artifact.blocks
        if _mock_role(block.raw_text, entry.document_type)
        in {
            SectionRole.SYNTHESIS_PROCEDURE,
            SectionRole.PATENT_EXAMPLE,
            SectionRole.PATENT_COMPARATIVE_EXAMPLE,
            SectionRole.THESIS_EXPERIMENTAL_CHAPTER,
        }
    ]
    return Stage2DocumentProfile(
        document_id=entry.document_id,
        source_hash=entry.sha256,
        document_type=resolved(entry.document_type.value),
        primary_language=resolved(entry.language.value),
        title=resolved(first_heading),
        authors_or_inventors=resolved(None),
        year=resolved(None),
        doi_or_patent_number=resolved(None),
        journal_institution_or_assignee=resolved(None),
        document_relationship=resolved(_mock_relationship(entry.document_type)),
        likely_experimental_regions=resolved(likely or None),
        ambiguous_section_titles=resolved([] if first_evidence else None),
    )


def _mock_section_map(artifact: ParsedDocumentArtifact) -> SectionMapResponse:
    sections: list[SectionMapEntry] = []
    inherited_role: SectionRole | None = None
    inheritable = {
        SectionRole.ABSTRACT,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY,
        SectionRole.INTRODUCTION_BACKGROUND,
        SectionRole.REFERENCE,
    }
    for block in artifact.blocks:
        if not block.raw_text.strip():
            continue
        inferred = _mock_role(
            block.raw_text,
            artifact.source_document.document_type,
        )
        if block.block_type == BlockType.HEADING:
            inherited_role = inferred
        role = (
            inherited_role
            if block.block_type != BlockType.HEADING and inherited_role in inheritable
            else inferred
        )
        sections.append(
            SectionMapEntry(
                section_id=f"SEC-{len(sections) + 1:04d}",
                role=role,
                title=(block.raw_text.strip() if block.block_type.value == "heading" else None),
                source_block_ids=[block.block_id],
                evidence_ids=[evidence_id_for_source(block.block_id)],
                confidence=0.75,
                reason="Explicit mock-local semantic fixture decision.",
            )
        )
    return SectionMapResponse(
        document_id=artifact.source_document.document_id,
        sections=sections,
    )


def _mock_relationship(document_type: DocumentType) -> str | None:
    if document_type == DocumentType.JOURNAL_ARTICLE:
        return DocumentRelationship.MAIN_ARTICLE.value
    if document_type == DocumentType.SUPPORTING_INFORMATION:
        return DocumentRelationship.SUPPORTING_INFORMATION.value
    if document_type == DocumentType.PATENT:
        return DocumentRelationship.PATENT.value
    if document_type in {
        DocumentType.MASTER_THESIS,
        DocumentType.DOCTORAL_THESIS,
    }:
        return DocumentRelationship.THESIS.value
    return None


def _mock_role(text: str, document_type: DocumentType) -> SectionRole:
    folded = text.casefold()
    if any(value in folded for value in ("references", "参考文献")):
        return SectionRole.REFERENCE
    if any(value in folded for value in ("abstract", "摘要")):
        return SectionRole.ABSTRACT
    if any(value in folded for value in ("conclusion", "结论")):
        return SectionRole.CONCLUSION_SECONDARY_SUMMARY
    if document_type == DocumentType.PATENT:
        if any(value in folded for value in ("权利要求", "claim")):
            return SectionRole.PATENT_CLAIMS
        if "对比例" in folded:
            return SectionRole.PATENT_COMPARATIVE_EXAMPLE
        if any(value in folded for value in ("实施例", "example")):
            return SectionRole.PATENT_EXAMPLE
        return SectionRole.PATENT_DESCRIPTION
    if any(value in folded for value in ("文献综述", "literature review")):
        return SectionRole.THESIS_LITERATURE_REVIEW
    if any(value in folded for value in ("实验章节", "experimental chapter")):
        return SectionRole.THESIS_EXPERIMENTAL_CHAPTER
    if any(value in folded for value in ("性能测试", "test method", "testing")):
        return SectionRole.TEST_METHOD
    if any(value in folded for value in ("实验部分", "experimental")):
        return SectionRole.SYNTHESIS_PROCEDURE
    if any(value in folded for value in ("synth", "制备", "反应")):
        return SectionRole.SYNTHESIS_PROCEDURE
    if any(value in folded for value in ("result", "结果", "peel", "强度")):
        return SectionRole.MEASUREMENT_RESULTS
    if any(value in folded for value in ("introduction", "引言", "背景")):
        return SectionRole.INTRODUCTION_BACKGROUND
    return SectionRole.AMBIGUOUS


def _mock_chunk_classification(
    chunk: StructureAwareChunk,
) -> ChunkClassification:
    roles = set(chunk.section_roles)
    categories: list[ChunkCategory] = []
    secondary = False
    relevant = True
    if SectionRole.PATENT_CLAIMS in roles:
        categories = [ChunkCategory.CLAIMS_ONLY]
        relevant = False
    elif roles & {
        SectionRole.ABSTRACT,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY,
    }:
        categories = [ChunkCategory.SECONDARY_SUMMARY]
        secondary = True
    elif roles & {
        SectionRole.THESIS_LITERATURE_REVIEW,
        SectionRole.INTRODUCTION_BACKGROUND,
        SectionRole.DISCUSSION,
    }:
        categories = [ChunkCategory.DISCUSSION_ONLY]
        secondary = True
        relevant = False
    else:
        if roles & {
            SectionRole.SAMPLE_DEFINITION,
            SectionRole.PATENT_EXAMPLE,
            SectionRole.PATENT_COMPARATIVE_EXAMPLE,
        }:
            categories.append(ChunkCategory.SAMPLE_DEFINITION)
        if SectionRole.FORMULATION in roles:
            categories.append(ChunkCategory.FORMULATION)
        if roles & {
            SectionRole.SYNTHESIS_PROCEDURE,
            SectionRole.DISPERSION_PROCEDURE,
            SectionRole.COATING_BONDING_PROCEDURE,
            SectionRole.CURING_CONDITIONING,
            SectionRole.THESIS_EXPERIMENTAL_CHAPTER,
        }:
            categories.append(ChunkCategory.PROCEDURE)
        if SectionRole.TEST_METHOD in roles:
            categories.append(ChunkCategory.TEST_METHOD)
        if SectionRole.MEASUREMENT_RESULTS in roles:
            categories.append(ChunkCategory.MEASUREMENT)
        if chunk.source_table_ids:
            categories.append(ChunkCategory.TABLE)
        if not categories:
            categories = [ChunkCategory.AMBIGUOUS]
    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=relevant,
        categories=list(dict.fromkeys(categories)),
        sample_names=[],
        requires_previous_context=chunk.relation_statement_preserved,
        requires_next_context=chunk.relation_statement_preserved,
        requires_table_context=bool(chunk.source_table_ids),
        secondary_mention=secondary,
        confidence=0.75 if ChunkCategory.AMBIGUOUS not in categories else 0.4,
        reason="Explicit mock-local classification for deterministic tests.",
        evidence_ids=chunk.evidence_ids,
    )


def _unresolved_oversized_chunk_classification(
    chunk: StructureAwareChunk,
) -> ChunkClassification:
    """Retain one indivisible oversized chunk without inventing a classification."""

    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=True,
        categories=[ChunkCategory.AMBIGUOUS],
        sample_names=[],
        requires_previous_context=False,
        requires_next_context=False,
        requires_table_context=bool(chunk.source_table_ids),
        secondary_mention=False,
        confidence=0.0,
        reason=(
            "Explicit unresolved: the complete indivisible chunk exceeds the model "
            "context gate; its text, locator, and evidence remain available for review."
        ),
        evidence_ids=chunk.evidence_ids,
    )


def _unresolved_out_of_pack_chunk_classification(
    chunk: StructureAwareChunk,
) -> ChunkClassification:
    """Isolate one provider result whose evidence escaped its frozen chunk pack."""

    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=True,
        categories=[ChunkCategory.AMBIGUOUS],
        sample_names=[],
        requires_previous_context=False,
        requires_next_context=False,
        requires_table_context=bool(chunk.source_table_ids),
        secondary_mention=False,
        confidence=0.0,
        reason=(
            "Explicit unresolved: the provider classification cited evidence outside "
            "this chunk's frozen evidence pack; the raw suggestion remains lineage only."
        ),
        evidence_ids=chunk.evidence_ids,
    )


def _is_pure_reference_chunk(chunk: StructureAwareChunk) -> bool:
    roles = set(chunk.section_roles)
    return bool(roles) and roles <= {
        SectionRole.REFERENCE,
        SectionRole.IRRELEVANT,
    }


def _normalize_secondary_classification(
    chunk: StructureAwareChunk,
    result: ChunkClassification,
) -> ChunkClassification:
    roles = set(chunk.section_roles)
    categories = list(result.categories)
    secondary = result.secondary_mention
    if roles & {
        SectionRole.ABSTRACT,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY,
    }:
        secondary = True
        if ChunkCategory.SECONDARY_SUMMARY not in categories:
            categories.append(ChunkCategory.SECONDARY_SUMMARY)
    primary_scope_markers = (
        "in this work",
        "in this study",
        "herein",
        "we prepared",
        "we synthesized",
        "本研究",
        "本文制备",
    )
    if (
        SectionRole.INTRODUCTION_BACKGROUND in roles
        and not roles
        & {
            SectionRole.MATERIALS,
            SectionRole.SAMPLE_DEFINITION,
            SectionRole.FORMULATION,
            SectionRole.SYNTHESIS_PROCEDURE,
            SectionRole.DISPERSION_PROCEDURE,
            SectionRole.COATING_BONDING_PROCEDURE,
            SectionRole.CURING_CONDITIONING,
            SectionRole.TEST_METHOD,
        }
        and not any(marker in chunk.text.casefold() for marker in primary_scope_markers)
    ):
        secondary = True
    return result.model_copy(
        update={
            "categories": list(dict.fromkeys(categories)),
            "secondary_mention": secondary,
        }
    )


def _validate_profile_evidence(
    profile: Stage2DocumentProfile,
    artifact: ParsedDocumentArtifact,
) -> None:
    known = set(_all_evidence_ids(artifact))
    for name in (
        "document_type",
        "primary_language",
        "title",
        "authors_or_inventors",
        "year",
        "doi_or_patent_number",
        "journal_institution_or_assignee",
        "document_relationship",
        "likely_experimental_regions",
        "ambiguous_section_titles",
    ):
        field = getattr(profile, name)
        unknown = set(field.evidence_ids) - known
        if unknown:
            raise ValueError(f"Profile field {name} references unknown evidence IDs")


def _close_profile_evidence(
    profile: Stage2DocumentProfile,
    artifact: ParsedDocumentArtifact,
) -> tuple[Stage2DocumentProfile, list[str]]:
    """Remove only out-of-pack citations when valid evidence remains.

    A profile field may cite several source snippets and contain one malformed or
    hallucinated evidence ID.  Rejecting the entire document loses the remaining
    pack-bound provenance, while accepting the unknown ID would weaken the evidence
    boundary.  This deterministic closure keeps the field only when at least one
    valid citation remains.  A resolved field whose entire evidence set is unknown
    still fails closed in :func:`_validate_profile_evidence`.
    """

    known = set(_all_evidence_ids(artifact))
    updates: dict[str, ProfileFieldResolution] = {}
    warnings: list[str] = []
    for name in (
        "document_type",
        "primary_language",
        "title",
        "authors_or_inventors",
        "year",
        "doi_or_patent_number",
        "journal_institution_or_assignee",
        "document_relationship",
        "likely_experimental_regions",
        "ambiguous_section_titles",
    ):
        field = getattr(profile, name)
        unknown = [evidence_id for evidence_id in field.evidence_ids if evidence_id not in known]
        if not unknown:
            continue
        retained = [evidence_id for evidence_id in field.evidence_ids if evidence_id in known]
        if field.value is not None and not retained:
            # Leave the original field intact so the strict validator emits the
            # canonical fail-closed error for an unsupported resolved value.
            continue
        payload = field.model_dump(mode="json")
        payload["evidence_ids"] = retained
        if field.value is None and not retained:
            payload["unresolved"] = True
        updates[name] = ProfileFieldResolution.model_validate(payload)
        warnings.append(
            f"Profile field {name} discarded {len(unknown)} out-of-pack evidence "
            f"ID(s) and retained {len(retained)} pack-bound citation(s) "
            "under profile-evidence-closure-v1."
        )
    if not updates:
        return profile, warnings
    return profile.model_copy(update=updates), warnings


def _validate_section_map(
    section_map: SectionMapResponse,
    artifact: ParsedDocumentArtifact,
) -> None:
    expected = {block.block_id for block in artifact.blocks if block.raw_text.strip()}
    found = [block_id for section in section_map.sections for block_id in section.source_block_ids]
    if set(found) != expected or len(found) != len(set(found)):
        raise ValueError("Section map must cover every source block exactly once")
    known_evidence = set(_all_evidence_ids(artifact))
    if any(set(section.evidence_ids) - known_evidence for section in section_map.sections):
        raise ValueError("Section map references unknown evidence IDs")


def _validate_section_subset(
    section_map: SectionMapResponse,
    blocks: list[SourceBlock],
    artifact: ParsedDocumentArtifact,
) -> None:
    expected = {block.block_id for block in blocks}
    found = [block_id for section in section_map.sections for block_id in section.source_block_ids]
    if set(found) != expected or len(found) != len(set(found)):
        raise ValueError("Section-map batch must cover supplied blocks exactly once")
    known_evidence = set(_all_evidence_ids(artifact))
    if any(set(section.evidence_ids) - known_evidence for section in section_map.sections):
        raise ValueError("Section-map batch references unknown evidence IDs")


def _dedupe_section_block_assignments(
    section_map: SectionMapResponse,
) -> SectionMapResponse:
    """Keep first assignment of each block_id; drop empties. Models often overlap sections."""

    seen: set[str] = set()
    cleaned: list[SectionMapEntry] = []
    for section in section_map.sections:
        unique_ids: list[str] = []
        for block_id in section.source_block_ids:
            if block_id in seen:
                continue
            seen.add(block_id)
            unique_ids.append(block_id)
        if not unique_ids:
            continue
        cleaned.append(
            section.model_copy(
                update={
                    "source_block_ids": unique_ids,
                    "evidence_ids": [evidence_id_for_source(block_id) for block_id in unique_ids],
                }
            )
        )
    return section_map.model_copy(update={"sections": cleaned})


def _normalize_section_evidence(
    section_map: SectionMapResponse,
) -> SectionMapResponse:
    deduped = _dedupe_section_block_assignments(section_map)
    return deduped.model_copy(
        update={
            "sections": [
                section.model_copy(
                    update={
                        "evidence_ids": [
                            evidence_id_for_source(block_id)
                            for block_id in section.source_block_ids
                        ]
                    }
                )
                for section in deduped.sections
            ]
        }
    )


def _validate_partial_section_map(
    section_map: SectionMapResponse,
    blocks: list[SourceBlock],
    artifact: ParsedDocumentArtifact,
) -> set[str]:
    expected = {block.block_id for block in blocks}
    found = [block_id for section in section_map.sections for block_id in section.source_block_ids]
    if len(found) != len(set(found)):
        raise ValueError("Section-map batch contains duplicate block IDs")
    unknown = set(found) - expected
    if unknown:
        raise ValueError(f"Section-map batch returned unknown block IDs: {sorted(unknown)}")
    known_evidence = set(_all_evidence_ids(artifact))
    if any(set(section.evidence_ids) - known_evidence for section in section_map.sections):
        raise ValueError("Section-map batch references unknown evidence IDs")
    return expected - set(found)


def _validate_classification_batch(
    batch: list[StructureAwareChunk],
    response: ChunkClassificationBatch,
) -> list[str]:
    expected = {chunk.chunk_id for chunk in batch}
    actual = [result.chunk_id for result in response.results]
    if set(actual) != expected or len(actual) != len(expected):
        missing = sorted(expected - set(actual))
        unknown = sorted(set(actual) - expected)
        raise ValueError(f"Chunk classification IDs mismatch; missing={missing}; unknown={unknown}")
    evidence_by_chunk = {chunk.chunk_id: set(chunk.evidence_ids) for chunk in batch}
    text_by_chunk = {chunk.chunk_id: chunk.text.casefold() for chunk in batch}
    warnings: list[str] = []
    for result in response.results:
        if set(result.evidence_ids) - evidence_by_chunk[result.chunk_id]:
            raise ValueError(f"Chunk {result.chunk_id} classification cites unknown evidence")
        kept_names: list[str] = []
        dropped_names: list[str] = []
        for sample_name in result.sample_names:
            if sample_name.casefold() in text_by_chunk[result.chunk_id]:
                kept_names.append(sample_name)
            else:
                dropped_names.append(sample_name)
        if dropped_names:
            result.sample_names = kept_names
            warnings.append(
                f"Chunk {result.chunk_id} dropped invented sample names: "
                + ", ".join(dropped_names)
            )
    return warnings


def _quarantine_invalid_chunk_classification_evidence(
    batch: list[StructureAwareChunk],
    response: ChunkClassificationBatch,
) -> ChunkClassificationBatch:
    """Conservatively isolate only results that cite out-of-pack evidence.

    Target coverage and duplicate/unknown target validation remain fail closed in
    ``_validate_classification_batch``.  This compatibility path never borrows
    evidence from a neighbouring chunk: the affected record becomes an explicit
    ambiguous disposition bound only to the original chunk evidence.
    """

    by_id = {chunk.chunk_id: chunk for chunk in batch}
    normalized: list[ChunkClassification] = []
    for result in response.results:
        chunk = by_id.get(result.chunk_id)
        if chunk is None:
            normalized.append(result)
            continue
        if set(result.evidence_ids) - set(chunk.evidence_ids):
            normalized.append(_unresolved_out_of_pack_chunk_classification(chunk))
        else:
            normalized.append(result)
    return ChunkClassificationBatch(results=normalized)


def validate_chunk_classification_batch(
    chunks: list[StructureAwareChunk],
    response: ChunkClassificationBatch,
) -> list[str]:
    """Public fail-closed validation for one routed chunk batch.

    Invented sample names are dropped with warnings instead of failing the batch,
    because Stage 2 must not promote unsupported names but should still finish
    classification and context-pack construction.
    """

    return _validate_classification_batch(chunks, response)


def _chunk_classification_payload(chunk: StructureAwareChunk) -> dict[str, Any]:
    """Keep cell evidence/provenance without duplicating full locator objects."""

    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "section_roles": [role.value for role in chunk.section_roles],
        "evidence_ids": chunk.evidence_ids,
        "table_cells": [
            {
                "source_table_id": item.source_table_id,
                "source_cell_id": item.source_cell_id,
                "row_index": item.row_index,
                "column_index": item.column_index,
                "header_path": item.header_path,
                "evidence_id": item.evidence_id,
            }
            for item in chunk.table_cells
        ],
    }


def _classification_batches(
    chunks: list[StructureAwareChunk],
    *,
    maximum: int,
    max_context_tokens: int,
) -> list[list[StructureAwareChunk]]:
    batches: list[list[StructureAwareChunk]] = []
    current: list[StructureAwareChunk] = []
    tokens = 0
    for chunk in chunks:
        if chunk.token_estimate > max_context_tokens:
            raise ValueError(f"Chunk {chunk.chunk_id} exceeds bounded classification context")
        if current and (
            len(current) >= maximum or tokens + chunk.token_estimate > max_context_tokens
        ):
            batches.append(current)
            current = []
            tokens = 0
        current.append(chunk)
        tokens += chunk.token_estimate
    if current:
        batches.append(current)
    return batches


def _profile_context(
    artifact: ParsedDocumentArtifact,
    max_tokens: int,
) -> str:
    headings = [
        block
        for block in artifact.blocks
        if block.block_type.value == "heading" and block.raw_text.strip()
    ]
    ordered = [
        *headings,
        *[block for block in artifact.blocks if block not in headings],
    ]
    lines: list[str] = []
    tokens = 0
    for block in ordered:
        line = _block_context_line(block)
        estimate = estimate_tokens(line)
        if lines and tokens + estimate > max_tokens:
            continue
        lines.append(line)
        tokens += estimate
    return "\n\n".join(lines)


def _block_context_batches(
    artifact: ParsedDocumentArtifact,
    max_tokens: int,
) -> list[tuple[list[SourceBlock], str]]:
    batches: list[tuple[list[SourceBlock], str]] = []
    blocks: list[SourceBlock] = []
    lines: list[str] = []
    tokens = 0
    for block in artifact.blocks:
        if not block.raw_text.strip():
            continue
        line = _block_context_line(block)
        estimate = estimate_tokens(line)
        if blocks and tokens + estimate > max_tokens:
            batches.append((blocks, "\n\n".join(lines)))
            blocks = []
            lines = []
            tokens = 0
        blocks.append(block)
        lines.append(line)
        tokens += estimate
    if blocks:
        batches.append((blocks, "\n\n".join(lines)))
    return batches


def _block_context_line(block: SourceBlock) -> str:
    return (
        f"[evidence_id={evidence_id_for_source(block.block_id)} "
        f"block_id={block.block_id} page_index={block.page_index} "
        f"block_type={block.block_type.value}]\n{block.raw_text}"
    )


def _all_evidence_ids(artifact: ParsedDocumentArtifact) -> list[str]:
    return [
        *[evidence_id_for_source(block.block_id) for block in artifact.blocks],
        *[
            evidence_id_for_source(cell.cell_id)
            for table in artifact.tables
            for cell in table.cells
        ],
    ]


def _structurally_ambiguous(artifact: ParsedDocumentArtifact) -> bool:
    source = artifact.source_document
    return source.language in {
        DocumentLanguage.MIXED,
        DocumentLanguage.UNKNOWN,
    } or source.document_type in {
        DocumentType.PATENT,
        DocumentType.MASTER_THESIS,
        DocumentType.DOCTORAL_THESIS,
        DocumentType.UNKNOWN,
    }


@lru_cache(maxsize=len(DocumentType))
def _bound_profile_response_model(
    frozen_document_type: DocumentType,
) -> type[Stage2DocumentProfile]:
    """Bind an exact generic thesis response to the frozen manifest subtype.

    The provider-facing JSON schema remains byte-for-byte identical to
    ``Stage2DocumentProfile``.  Only the exact value ``"thesis"`` is accepted as a
    compatibility alias, and only when the request already froze a master or
    doctoral thesis subtype.  The original provider response remains in raw capture;
    this adapter only affects the validated parsed representation.
    """

    class BoundStage2DocumentProfile(Stage2DocumentProfile):
        model_config = ConfigDict(title="Stage2DocumentProfile")

        @model_validator(mode="before")
        @classmethod
        def bind_generic_thesis_alias(cls, value: object) -> object:
            if frozen_document_type not in {
                DocumentType.MASTER_THESIS,
                DocumentType.DOCTORAL_THESIS,
            }:
                return value
            if not isinstance(value, dict):
                return value
            document_type = value.get("document_type")
            if not isinstance(document_type, dict) or document_type.get("value") != "thesis":
                return value
            normalized = dict(value)
            normalized["document_type"] = {
                **document_type,
                "value": frozen_document_type.value,
            }
            return normalized

    return BoundStage2DocumentProfile


def _contains_generic_thesis_alias(content: str | None) -> bool:
    """Detect only the exact compatibility alias in the preserved response text."""

    if not content:
        return False
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    document_type = payload.get("document_type")
    return isinstance(document_type, dict) and document_type.get("value") == "thesis"


def _parsed(
    result: RoutedExecutionResult[Stage2ResponseT],
    expected: type[Stage2ResponseT],
) -> Stage2ResponseT:
    if result.parsed_result is None:
        raise RuntimeError(
            f"DeepSeek route did not return parsed output: {result.validation_status}"
        )
    if not isinstance(result.parsed_result, expected):
        return expected.model_validate(result.parsed_result)
    return result.parsed_result


def _load_prompt(project_root: Path, name: str) -> str:
    relative = Path("backend/prompts/literature_v2") / _PROMPT_FILES[name]
    path = project_root / relative
    if not path.is_file():
        path = Path(__file__).resolve().parents[3] / relative
    prompt = path.read_text(encoding="utf-8")
    expected_version = STAGE2_PROMPT_VERSIONS[name]
    if f"PROMPT_VERSION: {expected_version}" not in prompt:
        raise ValueError(f"Prompt {path} does not declare {expected_version}")
    return prompt


def _write_versioned_json(
    path: Path,
    payload: dict[str, Any],
    metadata: Stage2ArtifactMetadata,
    *,
    prompt_version: str | None = None,
) -> None:
    write_json(
        path,
        {
            **payload,
            **_artifact_pins(metadata, prompt_version),
        },
    )


def _write_versioned_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
    metadata: Stage2ArtifactMetadata,
    *,
    prompt_version: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    pins = _artifact_pins(metadata, prompt_version)
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({**row, **pins}, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _artifact_pins(
    metadata: Stage2ArtifactMetadata,
    prompt_version: str | None,
) -> dict[str, Any]:
    return {
        "source_hash": metadata.source_hash,
        "schema_version": metadata.schema_version,
        "field_dictionary_version": metadata.field_dictionary_version,
        "locator_version": metadata.locator_version,
        "artifact_version": metadata.artifact_version,
        "prompt_version": prompt_version,
        "routing_policy_version": metadata.routing_policy_version,
        "provider_provenance": metadata.provider_provenance.value,
        "provider_runs": [item.model_dump(mode="json") for item in metadata.provider_runs],
    }


def _resolved_profile_fields(profile: Stage2DocumentProfile) -> int:
    return sum(
        getattr(profile, name).value is not None
        for name in (
            "document_type",
            "primary_language",
            "title",
            "authors_or_inventors",
            "year",
            "doi_or_patent_number",
            "journal_institution_or_assignee",
            "document_relationship",
            "likely_experimental_regions",
            "ambiguous_section_titles",
        )
    )


def _display_path(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    root = project_root.resolve()
    return (
        resolved.relative_to(root).as_posix()
        if resolved.is_relative_to(root)
        else resolved.as_posix()
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path} contains a non-object JSONL row")
        rows.append(value)
    return rows
