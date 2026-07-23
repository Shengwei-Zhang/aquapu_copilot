"""One-document Stage 2 profiling, mapping, chunking, and classification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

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
from backend.llm.routing.executor import RoutedExecutor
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
from backend.services.literature.stage2_chunking import (
    build_structure_aware_chunks,
    estimate_tokens,
    evidence_id_for_source,
)

Stage2Mode = Literal["dry-run", "mock-local", "real"]
Stage2ResponseT = TypeVar("Stage2ResponseT", bound=BaseModel)

PROFILE_PROMPT_VERSION = "literature-document-profile-v1"
SECTION_MAP_PROMPT_VERSION = "literature-section-map-v1"
CHUNK_CLASSIFICATION_PROMPT_VERSION = "literature-chunk-classification-v2"
TABLE_SEMANTICS_PROMPT_VERSION = "literature-table-semantics-v1"
STAGE2_PROMPT_VERSIONS = {
    "document_profile": PROFILE_PROMPT_VERSION,
    "section_map": SECTION_MAP_PROMPT_VERSION,
    "chunk_classification": CHUNK_CLASSIFICATION_PROMPT_VERSION,
    "table_semantics": TABLE_SEMANTICS_PROMPT_VERSION,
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
    ) -> None:
        self.settings = settings
        self.config = load_literature_v2_config(settings.literature_v2_config)
        self._injected_executor = executor
        self._budgeted_provider: BudgetedRoutedProvider | None = None
        self._usage: Stage2UsageReport | None = None
        self._provider_runs: list[ProviderProvenance] = []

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
        if (
            resume
            and checkpoint
            and checkpoint.get("fingerprint") == fingerprint
            and self._checkpoint_outputs_valid(checkpoint, output_dir)
            and _STAGE_ORDER.get(str(checkpoint.get("completed_stage")), -1)
            >= _STAGE_ORDER[stop_after]
        ):
            resumed = self._load_completed_result(output_dir, stop_after)
            if resumed is not None:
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
        if artifact.summary.status in {ParseStatus.PARTIAL, ParseStatus.EMPTY}:
            preflight.status = FileIntegrityStatus.RECOVERABLE
        executor = self._executor(mode=mode, budget=budget)
        try:
            profile = self._profile_document(artifact, entry, executor, mode)
            section_map = self._map_sections(artifact, executor, mode)
        except Exception as exc:
            return self._failed_result(output_dir, metadata, preflight, exc)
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
            chunks = build_structure_aware_chunks(
                artifact,
                section_map.sections,
                self.config.stage2_chunking,
                table_semantics,
            )
            classifications = self._classify_chunks(chunks, executor, mode)
            packs = build_candidate_context_packs(
                chunks,
                classifications,
                max_tokens=self.config.stage2_chunking.max_context_pack_tokens,
            )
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
            response_model=Stage2DocumentProfile,
            prompt_version=PROFILE_PROMPT_VERSION,
            mode=mode,
        )
        profile = _parsed(response, Stage2DocumentProfile)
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
        soft_target = (
            executor.policy.profile(TaskType.LITERATURE_SECTION_MAP).soft_input_target_tokens
            or 12000
        )
        for blocks, _ in _block_context_batches(artifact, soft_target):
            remaining = blocks
            batch_sections: list[SectionMapEntry] = []
            for attempt in range(3):
                context = "\n\n".join(_block_context_line(block) for block in remaining)
                response = self._execute(
                    executor,
                    context=TaskContext(
                        task_type=TaskType.LITERATURE_SECTION_MAP,
                        document_id=artifact.source_document.document_id,
                        document_type=artifact.source_document.document_type.value,
                        language=artifact.source_document.language.value,
                        input_token_estimate=estimate_tokens(context),
                        page_count=len({block.page_index for block in remaining}),
                        table_count=len(artifact.tables),
                        has_ambiguous_fields=_structurally_ambiguous(artifact),
                        has_validation_failures=attempt > 0,
                    ),
                    prompt_name="section_map",
                    user_payload=(
                        {
                            "document_id": artifact.source_document.document_id,
                            "blocks": context,
                        }
                        if attempt == 0
                        else {
                            "document_id": artifact.source_document.document_id,
                            "required_block_ids": [block.block_id for block in remaining],
                            "repair_attempt": attempt,
                            "blocks": context,
                        }
                    ),
                    response_model=SectionMapResponse,
                    prompt_version=SECTION_MAP_PROMPT_VERSION,
                    mode=mode,
                )
                partial_map = _normalize_section_evidence(_parsed(response, SectionMapResponse))
                missing = _validate_partial_section_map(
                    partial_map,
                    remaining,
                    artifact,
                )
                batch_sections.extend(partial_map.sections)
                if not missing:
                    break
                remaining = [block for block in remaining if block.block_id in missing]
            else:
                raise ValueError("Section-map repair did not cover all supplied blocks")
            batch_map = SectionMapResponse(
                document_id=artifact.source_document.document_id,
                sections=batch_sections,
            )
            _validate_section_subset(batch_map, blocks, artifact)
            sections.extend(batch_sections)
        section_map = SectionMapResponse(
            document_id=artifact.source_document.document_id,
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

    def _classify_tables(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: Stage2Mode,
    ) -> list[TableSemanticClassification]:
        results: list[TableSemanticClassification] = []
        maximum = self.config.stage2_chunking.table_semantics_batch_max
        simple_tables = [
            table
            for table in artifact.tables
            if table.cells
            and table.header_row_count <= 1
            and not table.review_issues
            and not table.is_cross_page_continuation
        ]
        complex_tables = [table for table in artifact.tables if table not in simple_tables]
        for ambiguous, tables in (
            (False, simple_tables),
            (True, complex_tables),
        ):
            for offset in range(0, len(tables), maximum):
                results.extend(
                    self._classify_table_batch(
                        artifact,
                        tables[offset : offset + maximum],
                        executor,
                        mode,
                        ambiguous=ambiguous,
                    )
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
        _validate_table_semantics_batch(batch, response)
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
        for batch in _classification_batches(
            model_chunks,
            maximum=self.config.stage2_chunking.classification_batch_max,
            max_context_tokens=self.config.stage2_chunking.max_context_pack_tokens,
        ):
            if executor is None:
                response = ChunkClassificationBatch(
                    results=[_mock_chunk_classification(chunk) for chunk in batch]
                )
            else:
                ambiguous = any(SectionRole.AMBIGUOUS in chunk.section_roles for chunk in batch)
                task_type = (
                    TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS
                    if ambiguous
                    else TaskType.LITERATURE_CHUNK_CLASSIFICATION
                )
                routed = self._execute(
                    executor,
                    context=TaskContext(
                        task_type=task_type,
                        complexity=(TaskComplexity.COMPLEX if ambiguous else TaskComplexity.SIMPLE),
                        document_id=batch[0].document_id,
                        input_token_estimate=sum(chunk.token_estimate for chunk in batch),
                        has_ambiguous_fields=ambiguous,
                        has_cross_table_context=any(chunk.source_table_ids for chunk in batch),
                        risk_level=RiskLevel.MEDIUM if ambiguous else RiskLevel.LOW,
                    ),
                    prompt_name="chunk_classification",
                    user_payload={
                        "chunks": [
                            {
                                "chunk_id": chunk.chunk_id,
                                "text": chunk.text,
                                "section_roles": [role.value for role in chunk.section_roles],
                                "evidence_ids": chunk.evidence_ids,
                                "table_cells": [
                                    item.model_dump(mode="json") for item in chunk.table_cells
                                ],
                            }
                            for chunk in batch
                        ]
                    },
                    response_model=ChunkClassificationBatch,
                    prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
                    mode=mode,
                )
                response = _parsed(routed, ChunkClassificationBatch)
            self._runtime_warnings.extend(_validate_classification_batch(batch, response))
            response_by_id = {result.chunk_id: result for result in response.results}
            results.extend(
                _normalize_secondary_classification(
                    chunk,
                    response_by_id[chunk.chunk_id],
                )
                for chunk in batch
            )
        by_chunk = {result.chunk_id: result for result in results}
        return [by_chunk[chunk.chunk_id] for chunk in chunks]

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
            self._require_usage().failures += 1
            raise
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
                "artifacts": {
                    key: {
                        "path": value.name,
                        "sha256": sha256_file(value),
                    }
                    for key, value in artifacts.items()
                },
            },
        )

    def _checkpoint_outputs_valid(
        self,
        checkpoint: dict[str, Any],
        output_dir: Path,
    ) -> bool:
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
        if cell.column_index == target.column_index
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


def _normalize_section_evidence(
    section_map: SectionMapResponse,
) -> SectionMapResponse:
    return section_map.model_copy(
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
                for section in section_map.sections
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
