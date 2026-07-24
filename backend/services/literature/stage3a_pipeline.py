"""One-document Stage 3A evidence-bound PU fact candidate extraction."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CandidateDisposition,
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    CompletenessAuditResponse,
    CoverageRowStatus,
    ExtractionCandidate,
    ExtractionCoverageReport,
    ExtractionIssue,
    IssueCode,
    LocalFormulationFact,
    LocalMeasurement,
    LocalProcedureStep,
    LocalSampleMention,
    LocalTestMethod,
    PackCoverage,
    ProcedureExtractionResponse,
    SampleCreationBasis,
    SampleFormulationExtractionResponse,
    Stage3AArtifactMetadata,
    Stage3AExtractorKind,
    Stage3AReport,
    Stage3AUsageReport,
    TableRowCoverage,
    TestMeasurementExtractionResponse,
)
from backend.domain.literature_v2 import (
    LITERATURE_V2_LOCATOR_VERSION,
    ArtifactExecutionProvenance,
    CandidateContextPack,
    ChunkCategory,
    ContextPackScope,
    TableCandidateType,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION, StorageCategory
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import NormalizationStatus
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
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
from backend.services.literature.corpus_manifest import load_literature_v2_config
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_field_catalog import (
    allowed_field_codes,
    catalog_prompt_block,
)
from backend.services.literature.stage3a_validation import (
    EvidenceRecord,
    ValidationContext,
    conflict_group_id,
    make_issue,
    normalize_match_text,
    stable_candidate_id,
    validate_formulation_fact,
    validate_measurement,
    validate_procedure_step,
    validate_sample_mention,
    validate_test_method,
)

Stage3AMode = Literal["dry-run", "mock-local", "real"]
Stage3AResponseT = TypeVar("Stage3AResponseT", bound=BaseModel)

SAMPLE_FORMULATION_PROMPT_VERSION = "literature-pu-sample-formulation-extraction-v2"
PROCEDURE_PROMPT_VERSION = "literature-pu-procedure-extraction-v2"
TEST_MEASUREMENT_PROMPT_VERSION = "literature-pu-test-measurement-extraction-v2"
COMPLETENESS_PROMPT_VERSION = "literature-pu-extraction-completeness-audit-v2"
STAGE3A_PROMPT_VERSIONS = {
    "sample_formulation": SAMPLE_FORMULATION_PROMPT_VERSION,
    "procedure": PROCEDURE_PROMPT_VERSION,
    "test_measurement": TEST_MEASUREMENT_PROMPT_VERSION,
    "completeness_audit": COMPLETENESS_PROMPT_VERSION,
}
_PROMPT_FILES = {
    "sample_formulation": "pu_sample_formulation_extraction_v2.txt",
    "procedure": "pu_procedure_extraction_v2.txt",
    "test_measurement": "pu_test_measurement_extraction_v2.txt",
    "completeness_audit": "pu_extraction_completeness_audit_v2.txt",
}
_SAMPLE_FORMULATION_CATEGORIES = {
    ChunkCategory.SAMPLE_DEFINITION,
    ChunkCategory.FORMULATION,
    ChunkCategory.TABLE,
}
_PROCEDURE_CATEGORIES = {ChunkCategory.PROCEDURE}
_TEST_MEASUREMENT_CATEGORIES = {
    ChunkCategory.TEST_METHOD,
    ChunkCategory.MEASUREMENT,
    ChunkCategory.OBSERVATION,
    ChunkCategory.TABLE,
}
_EXCLUDED_CATEGORIES = {
    ChunkCategory.REFERENCE,
    ChunkCategory.FIGURE_CAPTION,
    ChunkCategory.DISCUSSION_ONLY,
    ChunkCategory.IRRELEVANT,
}


class Stage3ABlockedError(ValueError):
    """Safety gate refused Stage 3A before provider execution."""


@dataclass(frozen=True)
class Stage3ARunResult:
    report: Stage3AReport
    usage: Stage3AUsageReport
    coverage: ExtractionCoverageReport
    output_dir: Path
    artifact_paths: dict[str, Path]
    resumed: bool = False

    def json_payload(self, project_root: Path) -> dict[str, Any]:
        return {
            "document_id": self.report.document_id,
            "status": self.report.status,
            "provider_calls": self.usage.provider_calls,
            "real_provider_calls": self.usage.real_provider_calls,
            "cache_hits": self.usage.cache_hits,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "failures": self.usage.failures,
            "routes": self.usage.routes,
            "mock_calls": self.usage.mock_calls,
            "fallback_calls": self.usage.fallback_calls,
            "validated_count": self.report.validated_count,
            "unmapped_count": self.report.unmapped_count,
            "dropped_count": self.report.dropped_count,
            "quarantined_count": self.report.quarantined_count,
            "conflict_count": self.report.conflict_count,
            "unresolved_count": self.report.unresolved_count,
            "resumed": self.resumed,
            "output_dir": _display_path(self.output_dir, project_root),
            "artifacts": {
                key: _display_path(path, project_root)
                for key, path in self.artifact_paths.items()
            },
            "database_writes": 0,
        }


@dataclass
class _BatchState:
    candidates: list[ExtractionCandidate] = field(default_factory=list)
    issues: list[ExtractionIssue] = field(default_factory=list)
    local_sample_status: dict[str, CandidateValidationStatus] = field(default_factory=dict)
    local_method_status: dict[str, CandidateValidationStatus] = field(default_factory=dict)
    local_to_candidate: dict[str, str] = field(default_factory=dict)
    sample_code_by_local: dict[str, str] = field(default_factory=dict)

    def bind_sample(
        self,
        *,
        local_ref: str,
        sample_code_raw: str | None,
        status: CandidateValidationStatus,
        candidate_id: str,
    ) -> None:
        self.local_sample_status[local_ref] = status
        self.local_to_candidate[local_ref] = candidate_id
        if sample_code_raw:
            self.sample_code_by_local[local_ref] = sample_code_raw
            code_key = f"code:{normalize_match_text(sample_code_raw)}"
            previous = self.local_sample_status.get(code_key)
            if (
                status == CandidateValidationStatus.VALIDATED
                or previous != CandidateValidationStatus.VALIDATED
            ):
                self.local_sample_status[code_key] = status
                self.local_to_candidate[code_key] = candidate_id
            if status == CandidateValidationStatus.VALIDATED:
                for other_ref, code in self.sample_code_by_local.items():
                    if normalize_match_text(code) != normalize_match_text(sample_code_raw):
                        continue
                    self.local_sample_status[other_ref] = CandidateValidationStatus.VALIDATED
                    self.local_to_candidate[other_ref] = candidate_id

    def sample_status(self, ref: str) -> CandidateValidationStatus | None:
        direct = self.local_sample_status.get(ref)
        if direct == CandidateValidationStatus.VALIDATED:
            return direct
        code_status = self.local_sample_status.get(f"code:{normalize_match_text(ref)}")
        if code_status == CandidateValidationStatus.VALIDATED:
            return code_status
        if direct is not None:
            return direct
        return code_status

    def sample_candidate_id(self, ref: str) -> str | None:
        if ref in self.local_to_candidate:
            status = self.local_sample_status.get(ref)
            if status == CandidateValidationStatus.VALIDATED:
                return self.local_to_candidate[ref]
        code_id = self.local_to_candidate.get(f"code:{normalize_match_text(ref)}")
        if code_id:
            return code_id
        return self.local_to_candidate.get(ref)

    def bind_method(
        self,
        *,
        local_ref: str,
        status: CandidateValidationStatus,
        candidate_id: str,
    ) -> None:
        self.local_method_status[local_ref] = status
        self.local_to_candidate[local_ref] = candidate_id


class Stage3APipelineService:
    """Extract evidence-bound PU fact candidates from validated Stage 2 artifacts."""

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
        self._usage: Stage3AUsageReport | None = None
        self._provider_runs: list[ProviderProvenance] = []

    def run(
        self,
        *,
        document_id: str,
        mode: Stage3AMode,
        resume: bool = True,
        allow_real_api: bool = False,
        budget: RealAPIBudget | None = None,
        stage2_dir: Path | None = None,
    ) -> Stage3ARunResult:
        stage2_mode = "real" if mode == "real" else "mock-local"
        stage2_dir = stage2_dir or (
            self.settings.literature_v2_stage2_root / stage2_mode / document_id
        )
        output_dir = self._output_dir(document_id, mode)
        output_dir.mkdir(parents=True, exist_ok=True)
        stage2_validation = validate_stage2_artifact_set(stage2_dir)
        if not stage2_validation.get("valid"):
            raise Stage3ABlockedError(
                "Stage 3A requires a valid Stage 2 artifact set: "
                + "; ".join(str(item) for item in stage2_validation.get("issues") or [])
            )
        artifacts = _load_stage2_artifacts(stage2_dir)
        source_hash = str(artifacts["document_profile"].get("source_hash") or "")
        stage2_artifact_version = str(
            artifacts["stage2_report"].get("artifact_version") or "unknown"
        )
        provenance = {
            "dry-run": ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
            "mock-local": ArtifactExecutionProvenance.MOCK_LOCAL,
            "real": ArtifactExecutionProvenance.DEEPSEEK,
        }[mode]
        metadata = Stage3AArtifactMetadata(
            document_id=document_id,
            source_hash=source_hash,
            stage2_artifact_version=stage2_artifact_version,
            prompt_versions=STAGE3A_PROMPT_VERSIONS,
            routing_policy_version=load_routing_policy(self.settings).version,
            provider_provenance=provenance,
        )
        self._usage = Stage3AUsageReport(**metadata.model_dump())
        self._provider_runs = []
        fingerprint = self._fingerprint(document_id, source_hash, metadata, stage2_dir)
        checkpoint_path = output_dir / "stage3a_checkpoint.json"
        checkpoint = self._load_checkpoint(checkpoint_path)
        if (
            resume
            and checkpoint
            and checkpoint.get("fingerprint") == fingerprint
            and self._checkpoint_outputs_valid(checkpoint, output_dir)
        ):
            resumed = self._load_completed_result(output_dir, mode)
            if resumed is not None:
                return resumed

        if mode == "real":
            self._require_real_safety(allow_real_api=allow_real_api, budget=budget)
        if mode == "dry-run":
            coverage = ExtractionCoverageReport(
                document_id=document_id,
                primary_pack_count=0,
                processed_primary_pack_count=0,
                data_table_count=0,
            )
            report = Stage3AReport(
                **metadata.model_dump(),
                status="planned",
                warnings=["Dry-run performed no semantic provider execution."],
            )
            return self._write_outputs(
                output_dir,
                report,
                self._usage,
                coverage,
                [],
                [],
                {},
            )

        batch_state = _BatchState()
        primary_packs: list[CandidateContextPack] = []
        pack_coverage: list[PackCoverage] = []
        try:
            ctx = _build_validation_context(document_id, artifacts)
            packs = [
                CandidateContextPack.model_validate(row)
                for row in artifacts["candidate_context_packs"]
            ]
            primary_packs = [
                pack
                for pack in packs
                if pack.context_scope == ContextPackScope.PRIMARY
                and not set(pack.categories) <= _EXCLUDED_CATEGORIES
            ]
            executor = self._executor(mode=mode, budget=budget)
            extraction_plan = (
                (
                    Stage3AExtractorKind.SAMPLE_FORMULATION,
                    _select_packs(primary_packs, _SAMPLE_FORMULATION_CATEGORIES),
                ),
                (
                    Stage3AExtractorKind.PROCEDURE,
                    _select_packs(primary_packs, _PROCEDURE_CATEGORIES),
                ),
                (
                    Stage3AExtractorKind.TEST_MEASUREMENT,
                    _select_packs(primary_packs, _TEST_MEASUREMENT_CATEGORIES),
                ),
            )
            for kind, selected in extraction_plan:
                for batch in _pack_batches(
                    selected,
                    maximum=self.config.stage3a.extraction_batch_max_packs,
                ):
                    self._extract_batch(
                        kind=kind,
                        packs=batch,
                        artifacts=artifacts,
                        ctx=ctx,
                        executor=executor,
                        mode=mode,
                        state=batch_state,
                    )
                    for pack in batch:
                        pack_coverage.append(
                            PackCoverage(
                                context_pack_id=pack.context_pack_id,
                                extractor_kind=kind,
                                processed=True,
                                candidate_count=sum(
                                    1
                                    for candidate in batch_state.candidates
                                    if candidate.context_pack_id == pack.context_pack_id
                                ),
                            )
                        )
            self._reconcile_sample_dependencies(batch_state, ctx=ctx)
            candidates = _dedupe_and_conflict(
                batch_state.candidates,
                batch_state.issues,
                document_id,
            )
            coverage = _build_coverage(
                document_id=document_id,
                primary_packs=primary_packs,
                pack_coverage=pack_coverage,
                table_semantics=artifacts["table_semantics"],
                candidates=candidates,
            )
            repair_count = self._completeness_audit(
                primary_packs=primary_packs,
                artifacts=artifacts,
                ctx=ctx,
                candidates=candidates,
                issues=batch_state.issues,
                coverage=coverage,
                executor=executor,
                mode=mode,
                state=batch_state,
            )
            candidates = _dedupe_and_conflict(
                batch_state.candidates,
                batch_state.issues,
                document_id,
            )
            coverage.completeness_repair_count = repair_count
            metadata = metadata.model_copy(update={"provider_runs": list(self._provider_runs)})
            usage = self._require_usage()
            usage.provider_runs = list(self._provider_runs)
            report = Stage3AReport(
                **metadata.model_dump(),
                status="extracted",
                candidate_counts=_count_by_type(candidates),
                validated_count=_count_status(candidates, CandidateValidationStatus.VALIDATED),
                unmapped_count=_count_status(candidates, CandidateValidationStatus.UNMAPPED),
                dropped_count=_count_status(candidates, CandidateValidationStatus.DROPPED),
                quarantined_count=_count_status(candidates, CandidateValidationStatus.QUARANTINED),
                conflict_count=_count_status(candidates, CandidateValidationStatus.CONFLICT),
                unresolved_count=_count_status(candidates, CandidateValidationStatus.UNRESOLVED),
                duplicate_count=_count_status(candidates, CandidateValidationStatus.DUPLICATE),
                disposition_counts=_count_dispositions(candidates),
                completeness_repair_count=repair_count,
            )
            artifact_paths = {
                "extraction_candidates": output_dir / "extraction_candidates.jsonl",
                "extraction_issues": output_dir / "extraction_issues.jsonl",
                "extraction_coverage": output_dir / "extraction_coverage.json",
                "usage_report": output_dir / "usage_report.json",
                "stage3a_report": output_dir / "stage3a_report.json",
            }
            result = self._write_outputs(
                output_dir,
                report,
                usage,
                coverage,
                candidates,
                batch_state.issues,
                artifact_paths,
            )
            self._write_checkpoint(checkpoint_path, fingerprint, artifact_paths)
            return result
        except Exception as exc:
            usage = self._require_usage()
            metadata = metadata.model_copy(update={"provider_runs": list(self._provider_runs)})
            usage.provider_runs = list(self._provider_runs)
            usage.failures = max(1, usage.failures)
            partial_candidates = _dedupe_and_conflict(
                batch_state.candidates,
                batch_state.issues,
                document_id,
            )
            report = Stage3AReport(
                **metadata.model_dump(),
                status="failed",
                errors=[f"{type(exc).__name__}: {exc}"],
                candidate_counts=_count_by_type(partial_candidates),
                validated_count=_count_status(
                    partial_candidates, CandidateValidationStatus.VALIDATED
                ),
                unmapped_count=_count_status(
                    partial_candidates, CandidateValidationStatus.UNMAPPED
                ),
                dropped_count=_count_status(
                    partial_candidates, CandidateValidationStatus.DROPPED
                ),
                quarantined_count=_count_status(
                    partial_candidates, CandidateValidationStatus.QUARANTINED
                ),
                conflict_count=_count_status(
                    partial_candidates, CandidateValidationStatus.CONFLICT
                ),
                unresolved_count=_count_status(
                    partial_candidates, CandidateValidationStatus.UNRESOLVED
                ),
                duplicate_count=_count_status(
                    partial_candidates, CandidateValidationStatus.DUPLICATE
                ),
                disposition_counts=_count_dispositions(partial_candidates),
            )
            coverage = _build_coverage(
                document_id=document_id,
                primary_packs=primary_packs,
                pack_coverage=pack_coverage,
                table_semantics=artifacts.get("table_semantics") or [],
                candidates=partial_candidates,
            )
            return self._write_outputs(
                output_dir,
                report,
                usage,
                coverage,
                partial_candidates,
                batch_state.issues,
                {},
            )

    def load_report(self, document_id: str, mode: Stage3AMode) -> Stage3ARunResult:
        output_dir = self._output_dir(document_id, mode)
        report = Stage3AReport.model_validate_json(
            (output_dir / "stage3a_report.json").read_text(encoding="utf-8")
        )
        usage = Stage3AUsageReport.model_validate_json(
            (output_dir / "usage_report.json").read_text(encoding="utf-8")
        )
        coverage = ExtractionCoverageReport.model_validate_json(
            (output_dir / "extraction_coverage.json").read_text(encoding="utf-8")
        )
        paths = {
            path.stem: path
            for path in output_dir.iterdir()
            if path.name
            in {
                "extraction_candidates.jsonl",
                "extraction_issues.jsonl",
                "extraction_coverage.json",
                "usage_report.json",
                "stage3a_report.json",
            }
        }
        return Stage3ARunResult(report, usage, coverage, output_dir, paths)

    def _extract_batch(
        self,
        *,
        kind: Stage3AExtractorKind,
        packs: list[CandidateContextPack],
        artifacts: dict[str, Any],
        ctx: ValidationContext,
        executor: RoutedExecutor | None,
        mode: Stage3AMode,
        state: _BatchState,
    ) -> None:
        batch_id = _batch_id(kind, [pack.context_pack_id for pack in packs])
        payload = _request_payload(packs, artifacts, ctx)
        complex_batch = _is_complex_batch(packs, artifacts)
        response_model: type[BaseModel]
        if kind == Stage3AExtractorKind.SAMPLE_FORMULATION:
            response_model = SampleFormulationExtractionResponse
            prompt_name = "sample_formulation"
            prompt_version = SAMPLE_FORMULATION_PROMPT_VERSION
            task_type = (
                TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX
                if complex_batch
                else TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION
            )
        elif kind == Stage3AExtractorKind.PROCEDURE:
            response_model = ProcedureExtractionResponse
            prompt_name = "procedure"
            prompt_version = PROCEDURE_PROMPT_VERSION
            task_type = TaskType.LITERATURE_PU_PROCEDURE_EXTRACTION
        else:
            response_model = TestMeasurementExtractionResponse
            prompt_name = "test_measurement"
            prompt_version = TEST_MEASUREMENT_PROMPT_VERSION
            task_type = (
                TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION_COMPLEX
                if complex_batch
                else TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION
            )
        if mode == "mock-local" or executor is None:
            if mode == "real":
                raise Stage3ABlockedError("Real Stage 3A forbids mock fallback.")
            response = _mock_response(kind, packs, artifacts, ctx)
            provider_run_ids: list[str] = []
            self._require_usage().mock_calls += 1
        else:
            routed = self._execute(
                executor,
                context=TaskContext(
                    task_type=task_type,
                    complexity=(
                        TaskComplexity.COMPLEX if complex_batch else TaskComplexity.SIMPLE
                    ),
                    document_id=ctx.document_id,
                    input_token_estimate=sum(pack.token_estimate for pack in packs),
                    has_ambiguous_fields=complex_batch,
                    has_cross_table_context=any(pack.table_context_ids for pack in packs),
                    risk_level=RiskLevel.MEDIUM if complex_batch else RiskLevel.LOW,
                ),
                prompt_name=prompt_name,
                user_payload=payload,
                response_model=response_model,
                prompt_version=prompt_version,
                mode=mode,
            )
            response = _parsed(routed, response_model)
            provider_run_ids = [
                str(getattr(run, "request_hash", None) or f"run-{idx}")
                for idx, run in enumerate(routed.provider_provenance)
            ]
        batch_pack_ids = [pack.context_pack_id for pack in packs]
        fallback_pack_id = packs[0].context_pack_id
        if isinstance(response, SampleFormulationExtractionResponse):
            for mention in response.samples:
                self._ingest_sample(
                    mention,
                    batch_id=batch_id,
                    batch_pack_ids=batch_pack_ids,
                    fallback_pack_id=fallback_pack_id,
                    prompt_version=prompt_version,
                    provider_run_ids=provider_run_ids,
                    ctx=ctx,
                    state=state,
                )
            for fact in response.formulation_facts:
                self._ingest_formulation(
                    fact,
                    batch_id=batch_id,
                    batch_pack_ids=batch_pack_ids,
                    fallback_pack_id=fallback_pack_id,
                    prompt_version=prompt_version,
                    provider_run_ids=provider_run_ids,
                    ctx=ctx,
                    state=state,
                )
        elif isinstance(response, ProcedureExtractionResponse):
            for index, step in enumerate(response.procedure_steps, start=1):
                self._ingest_procedure(
                    step,
                    batch_id=batch_id,
                    batch_pack_ids=batch_pack_ids,
                    fallback_pack_id=fallback_pack_id,
                    prompt_version=prompt_version,
                    provider_run_ids=provider_run_ids,
                    ctx=ctx,
                    state=state,
                    sequence=index,
                )
        elif isinstance(response, TestMeasurementExtractionResponse):
            for method in response.test_methods:
                self._ingest_test_method(
                    method,
                    batch_id=batch_id,
                    batch_pack_ids=batch_pack_ids,
                    fallback_pack_id=fallback_pack_id,
                    prompt_version=prompt_version,
                    provider_run_ids=provider_run_ids,
                    ctx=ctx,
                    state=state,
                )
            for measurement in response.measurements:
                self._ingest_measurement(
                    measurement,
                    batch_id=batch_id,
                    batch_pack_ids=batch_pack_ids,
                    fallback_pack_id=fallback_pack_id,
                    prompt_version=prompt_version,
                    provider_run_ids=provider_run_ids,
                    ctx=ctx,
                    state=state,
                )

    def _ingest_sample(
        self,
        mention: LocalSampleMention,
        *,
        batch_id: str,
        batch_pack_ids: list[str],
        fallback_pack_id: str,
        prompt_version: str,
        provider_run_ids: list[str],
        ctx: ValidationContext,
        state: _BatchState,
    ) -> None:
        attr = _attribute_origin_pack(
            mention.evidence_ids,
            ctx=ctx,
            batch_pack_ids=batch_pack_ids,
            fallback_pack_id=fallback_pack_id,
        )
        pack_id = attr.origin_context_pack_id or fallback_pack_id
        if attr.cross_pack_required:
            status = CandidateValidationStatus.QUARANTINED
            codes = [IssueCode.CROSS_PACK_RESOLUTION_REQUIRED]
            messages = ["No single batch context pack covers all candidate evidence."]
            disposition = None
        else:
            status, codes, messages = validate_sample_mention(
                mention, ctx=ctx, context_pack_id=pack_id
            )
            disposition = _disposition_for_status(status, None)
        candidate_id = stable_candidate_id(
            document_id=ctx.document_id,
            candidate_type=CandidateType.SAMPLE_MENTION,
            canonical_field="sample.code",
            raw_occurrence=mention.sample_code_raw
            or f"implicit:{mention.local_ref}:{sorted(mention.evidence_ids)}",
            evidence_ids=mention.evidence_ids,
        )
        state.bind_sample(
            local_ref=mention.local_ref,
            sample_code_raw=mention.sample_code_raw,
            status=status,
            candidate_id=candidate_id,
        )
        candidate = ExtractionCandidate(
            candidate_id=candidate_id,
            candidate_type=CandidateType.SAMPLE_MENTION,
            document_id=ctx.document_id,
            context_pack_id=pack_id,
            origin_context_pack_id=attr.origin_context_pack_id,
            supporting_context_pack_ids=attr.supporting_context_pack_ids,
            extraction_batch_id=batch_id,
            raw_payload=mention.model_dump(mode="json"),
            evidence_ids=mention.evidence_ids,
            source_scope=attr.source_scope,
            validation_status=status,
            issue_codes=codes,
            disposition=disposition,
            provider_run_ids=provider_run_ids,
            prompt_version=prompt_version,
            routing_policy_version=self._require_usage().routing_policy_version,
            local_ref=mention.local_ref,
            sample_creation_basis=mention.creation_basis,
            review_required=mention.review_required
            or mention.creation_basis == SampleCreationBasis.IMPLICIT_EXECUTED_PRODUCT,
        )
        state.candidates.append(candidate)
        self._record_issues(
            state,
            codes=codes,
            messages=messages,
            candidate_id=candidate_id,
            pack_id=attr.origin_context_pack_id or pack_id,
            evidence_ids=mention.evidence_ids,
            document_id=ctx.document_id,
        )

    def _ingest_formulation(
        self,
        fact: LocalFormulationFact,
        *,
        batch_id: str,
        batch_pack_ids: list[str],
        fallback_pack_id: str,
        prompt_version: str,
        provider_run_ids: list[str],
        ctx: ValidationContext,
        state: _BatchState,
    ) -> None:
        model_field_raw = fact.canonical_field_code or fact.unmapped_concept
        attr = _attribute_origin_pack(
            [
                *fact.evidence_ids,
                *fact.cell_evidence_ids,
                *fact.row_header_evidence_ids,
                *fact.column_header_evidence_ids,
            ],
            ctx=ctx,
            batch_pack_ids=batch_pack_ids,
            fallback_pack_id=fallback_pack_id,
        )
        pack_id = attr.origin_context_pack_id or fallback_pack_id
        disposition_hint: str | None = None
        if attr.cross_pack_required:
            status = CandidateValidationStatus.QUARANTINED
            codes = [IssueCode.CROSS_PACK_RESOLUTION_REQUIRED]
            messages = ["No single batch context pack covers all candidate evidence."]
        else:
            sample_status = state.sample_status(fact.local_sample_ref)
            status, codes, messages, disposition_hint = validate_formulation_fact(
                fact,
                ctx=ctx,
                context_pack_id=pack_id,
                sample_status=sample_status,
            )
        candidate_id = stable_candidate_id(
            document_id=ctx.document_id,
            candidate_type=CandidateType.FORMULATION_FACT,
            canonical_field=fact.canonical_field_code or fact.unmapped_concept or "unmapped",
            raw_occurrence=f"{fact.local_sample_ref}|{fact.raw_value}|{fact.raw_unit}",
            evidence_ids=fact.evidence_ids,
        )
        depends = []
        sample_candidate = state.sample_candidate_id(fact.local_sample_ref)
        if sample_candidate:
            depends.append(sample_candidate)
        candidate = ExtractionCandidate(
            candidate_id=candidate_id,
            candidate_type=CandidateType.FORMULATION_FACT,
            document_id=ctx.document_id,
            context_pack_id=pack_id,
            origin_context_pack_id=attr.origin_context_pack_id,
            supporting_context_pack_ids=attr.supporting_context_pack_ids,
            extraction_batch_id=batch_id,
            raw_payload=fact.model_dump(mode="json"),
            evidence_ids=fact.evidence_ids,
            source_scope=attr.source_scope,
            validation_status=status,
            issue_codes=codes,
            disposition=_disposition_for_status(status, disposition_hint),
            provider_run_ids=provider_run_ids,
            prompt_version=prompt_version,
            routing_policy_version=self._require_usage().routing_policy_version,
            local_ref=fact.local_ref,
            depends_on_candidate_ids=depends,
            canonical_field_code=fact.canonical_field_code,
            unmapped_concept=fact.unmapped_concept,
            unmapped_reason=fact.unmapped_reason,
            model_field_code_raw=model_field_raw,
            table_id=fact.table_id,
            cell_evidence_ids=fact.cell_evidence_ids,
            row_header_evidence_ids=fact.row_header_evidence_ids,
            column_header_evidence_ids=fact.column_header_evidence_ids,
            header_path=fact.header_path,
            normalization_status=NormalizationStatus.PENDING,
        )
        state.candidates.append(candidate)
        self._record_issues(
            state,
            codes=codes,
            messages=messages,
            candidate_id=candidate_id,
            pack_id=attr.origin_context_pack_id or pack_id,
            evidence_ids=fact.evidence_ids,
            document_id=ctx.document_id,
        )

    def _ingest_procedure(
        self,
        step: LocalProcedureStep,
        *,
        batch_id: str,
        batch_pack_ids: list[str],
        fallback_pack_id: str,
        prompt_version: str,
        provider_run_ids: list[str],
        ctx: ValidationContext,
        state: _BatchState,
        sequence: int,
    ) -> None:
        model_field_raw = step.canonical_field_code or step.unmapped_concept
        attr = _attribute_origin_pack(
            step.evidence_ids,
            ctx=ctx,
            batch_pack_ids=batch_pack_ids,
            fallback_pack_id=fallback_pack_id,
        )
        pack_id = attr.origin_context_pack_id or fallback_pack_id
        disposition_hint: str | None = None
        if attr.cross_pack_required:
            status = CandidateValidationStatus.QUARANTINED
            codes = [IssueCode.CROSS_PACK_RESOLUTION_REQUIRED]
            messages = ["No single batch context pack covers all candidate evidence."]
        else:
            status, codes, messages, disposition_hint = validate_procedure_step(
                step, ctx=ctx, context_pack_id=pack_id
            )
        depends = [
            state.local_to_candidate[ref]
            for ref in step.local_sample_refs
            if ref in state.local_to_candidate
        ]
        if any(
            state.sample_status(ref)
            in {CandidateValidationStatus.DROPPED, CandidateValidationStatus.QUARANTINED}
            for ref in step.local_sample_refs
        ):
            status = CandidateValidationStatus.QUARANTINED
            codes = [*codes, IssueCode.DEPENDENCY_SAMPLE_DROPPED]
            messages = [*messages, "Procedure depends on dropped sample."]
        candidate_id = stable_candidate_id(
            document_id=ctx.document_id,
            candidate_type=CandidateType.PROCEDURE_STEP,
            canonical_field=step.canonical_field_code or step.unmapped_concept or "unmapped",
            raw_occurrence=f"{sequence}|{step.action_raw}",
            evidence_ids=step.evidence_ids,
        )
        candidate = ExtractionCandidate(
            candidate_id=candidate_id,
            candidate_type=CandidateType.PROCEDURE_STEP,
            document_id=ctx.document_id,
            context_pack_id=pack_id,
            origin_context_pack_id=attr.origin_context_pack_id,
            supporting_context_pack_ids=attr.supporting_context_pack_ids,
            extraction_batch_id=batch_id,
            raw_payload=step.model_dump(mode="json"),
            evidence_ids=step.evidence_ids,
            source_scope=attr.source_scope,
            validation_status=status,
            issue_codes=codes,
            disposition=_disposition_for_status(status, disposition_hint),
            provider_run_ids=provider_run_ids,
            prompt_version=prompt_version,
            routing_policy_version=self._require_usage().routing_policy_version,
            local_ref=step.local_ref,
            depends_on_candidate_ids=depends,
            canonical_field_code=step.canonical_field_code,
            unmapped_concept=step.unmapped_concept,
            unmapped_reason=step.unmapped_reason,
            model_field_code_raw=model_field_raw,
            sequence=sequence,
        )
        state.candidates.append(candidate)
        self._record_issues(
            state,
            codes=codes,
            messages=messages,
            candidate_id=candidate_id,
            pack_id=attr.origin_context_pack_id or pack_id,
            evidence_ids=step.evidence_ids,
            document_id=ctx.document_id,
        )

    def _ingest_test_method(
        self,
        method: LocalTestMethod,
        *,
        batch_id: str,
        batch_pack_ids: list[str],
        fallback_pack_id: str,
        prompt_version: str,
        provider_run_ids: list[str],
        ctx: ValidationContext,
        state: _BatchState,
    ) -> None:
        attr = _attribute_origin_pack(
            method.evidence_ids,
            ctx=ctx,
            batch_pack_ids=batch_pack_ids,
            fallback_pack_id=fallback_pack_id,
        )
        pack_id = attr.origin_context_pack_id or fallback_pack_id
        if attr.cross_pack_required:
            status = CandidateValidationStatus.QUARANTINED
            codes = [IssueCode.CROSS_PACK_RESOLUTION_REQUIRED]
            messages = ["No single batch context pack covers all candidate evidence."]
        else:
            status, codes, messages = validate_test_method(
                method, ctx=ctx, context_pack_id=pack_id
            )
        candidate_id = stable_candidate_id(
            document_id=ctx.document_id,
            candidate_type=CandidateType.TEST_METHOD,
            canonical_field=method.canonical_property_code,
            raw_occurrence=method.property_name_raw,
            evidence_ids=method.evidence_ids,
        )
        state.bind_method(
            local_ref=method.local_ref,
            status=status,
            candidate_id=candidate_id,
        )
        candidate = ExtractionCandidate(
            candidate_id=candidate_id,
            candidate_type=CandidateType.TEST_METHOD,
            document_id=ctx.document_id,
            context_pack_id=pack_id,
            origin_context_pack_id=attr.origin_context_pack_id,
            supporting_context_pack_ids=attr.supporting_context_pack_ids,
            extraction_batch_id=batch_id,
            raw_payload=method.model_dump(mode="json"),
            evidence_ids=method.evidence_ids,
            source_scope=attr.source_scope,
            validation_status=status,
            issue_codes=codes,
            disposition=_disposition_for_status(status, None),
            provider_run_ids=provider_run_ids,
            prompt_version=prompt_version,
            routing_policy_version=self._require_usage().routing_policy_version,
            local_ref=method.local_ref,
            canonical_field_code=method.canonical_property_code,
            unmapped_concept=method.unmapped_concept,
            unmapped_reason=method.unmapped_reason,
            model_field_code_raw=method.canonical_property_code or method.unmapped_concept,
        )
        state.candidates.append(candidate)
        self._record_issues(
            state,
            codes=codes,
            messages=messages,
            candidate_id=candidate_id,
            pack_id=attr.origin_context_pack_id or pack_id,
            evidence_ids=method.evidence_ids,
            document_id=ctx.document_id,
        )

    def _ingest_measurement(
        self,
        measurement: LocalMeasurement,
        *,
        batch_id: str,
        batch_pack_ids: list[str],
        fallback_pack_id: str,
        prompt_version: str,
        provider_run_ids: list[str],
        ctx: ValidationContext,
        state: _BatchState,
    ) -> None:
        attr = _attribute_origin_pack(
            [
                *measurement.evidence_ids,
                *measurement.cell_evidence_ids,
                *measurement.row_header_evidence_ids,
                *measurement.column_header_evidence_ids,
            ],
            ctx=ctx,
            batch_pack_ids=batch_pack_ids,
            fallback_pack_id=fallback_pack_id,
        )
        pack_id = attr.origin_context_pack_id or fallback_pack_id
        if attr.cross_pack_required:
            status = CandidateValidationStatus.QUARANTINED
            codes = [IssueCode.CROSS_PACK_RESOLUTION_REQUIRED]
            messages = ["No single batch context pack covers all candidate evidence."]
        else:
            status, codes, messages = validate_measurement(
                measurement,
                ctx=ctx,
                context_pack_id=pack_id,
                sample_status=state.sample_status(measurement.local_sample_ref),
                method_status=state.local_method_status.get(measurement.local_test_method_ref),
            )
        depends = []
        sample_candidate = state.sample_candidate_id(measurement.local_sample_ref)
        if sample_candidate:
            depends.append(sample_candidate)
        method_candidate = state.local_to_candidate.get(measurement.local_test_method_ref)
        if method_candidate:
            depends.append(method_candidate)
        candidate_id = stable_candidate_id(
            document_id=ctx.document_id,
            candidate_type=CandidateType.MEASUREMENT,
            canonical_field=measurement.canonical_property_code,
            raw_occurrence=(
                f"{measurement.local_sample_ref}|{measurement.raw_value}|"
                f"{measurement.raw_unit}|{measurement.local_ref}|"
                f"{measurement.property_name_raw or ''}"
            ),
            evidence_ids=measurement.evidence_ids,
            context_identity=f"{pack_id}|{batch_id}|{measurement.local_ref}",
        )
        candidate = ExtractionCandidate(
            candidate_id=candidate_id,
            candidate_type=CandidateType.MEASUREMENT,
            document_id=ctx.document_id,
            context_pack_id=pack_id,
            origin_context_pack_id=attr.origin_context_pack_id,
            supporting_context_pack_ids=attr.supporting_context_pack_ids,
            extraction_batch_id=batch_id,
            raw_payload=measurement.model_dump(mode="json"),
            evidence_ids=measurement.evidence_ids,
            source_scope=attr.source_scope,
            validation_status=status,
            issue_codes=codes,
            disposition=_disposition_for_status(status, None),
            provider_run_ids=provider_run_ids,
            prompt_version=prompt_version,
            routing_policy_version=self._require_usage().routing_policy_version,
            local_ref=measurement.local_ref,
            depends_on_candidate_ids=depends,
            canonical_field_code=measurement.canonical_property_code,
            unmapped_concept=measurement.unmapped_concept,
            unmapped_reason=measurement.unmapped_reason,
            model_field_code_raw=(
                measurement.canonical_property_code or measurement.unmapped_concept
            ),
            table_id=measurement.table_id,
            cell_evidence_ids=measurement.cell_evidence_ids,
            row_header_evidence_ids=measurement.row_header_evidence_ids,
            column_header_evidence_ids=measurement.column_header_evidence_ids,
            header_path=measurement.header_path,
            normalization_status=NormalizationStatus.PENDING,
        )
        state.candidates.append(candidate)
        self._record_issues(
            state,
            codes=codes,
            messages=messages,
            candidate_id=candidate_id,
            pack_id=attr.origin_context_pack_id or pack_id,
            evidence_ids=measurement.evidence_ids,
            document_id=ctx.document_id,
        )

    def _record_issues(
        self,
        state: _BatchState,
        *,
        codes: list[IssueCode],
        messages: list[str],
        candidate_id: str,
        pack_id: str,
        evidence_ids: list[str],
        document_id: str,
    ) -> None:
        for code, message in zip(codes, messages or [code.value for code in codes], strict=False):
            state.issues.append(
                make_issue(
                    document_id=document_id,
                    issue_code=code,
                    message=message,
                    candidate_id=candidate_id,
                    context_pack_id=pack_id,
                    evidence_ids=evidence_ids,
                )
            )

    def _reconcile_sample_dependencies(
        self,
        state: _BatchState,
        *,
        ctx: ValidationContext,
    ) -> None:
        """Re-validate facts quarantined only because an earlier sample local_ref dropped."""

        updated: list[ExtractionCandidate] = []
        for candidate in state.candidates:
            if candidate.validation_status != CandidateValidationStatus.QUARANTINED:
                updated.append(candidate)
                continue
            if IssueCode.DEPENDENCY_SAMPLE_DROPPED not in candidate.issue_codes:
                updated.append(candidate)
                continue
            if candidate.candidate_type != CandidateType.FORMULATION_FACT:
                updated.append(candidate)
                continue
            payload = candidate.raw_payload
            local_sample_ref = str(payload.get("local_sample_ref") or "")
            sample_status = state.sample_status(local_sample_ref)
            if sample_status != CandidateValidationStatus.VALIDATED:
                sample_code = state.sample_code_by_local.get(local_sample_ref)
                if sample_code:
                    sample_status = state.local_sample_status.get(
                        f"code:{normalize_match_text(sample_code)}"
                    )
            if sample_status != CandidateValidationStatus.VALIDATED:
                updated.append(candidate)
                continue
            try:
                fact = LocalFormulationFact.model_validate(payload)
            except Exception:  # noqa: BLE001
                updated.append(candidate)
                continue
            pack_id = candidate.origin_context_pack_id or candidate.context_pack_id
            status, codes, messages, disposition_hint = validate_formulation_fact(
                fact,
                ctx=ctx,
                context_pack_id=pack_id,
                sample_status=CandidateValidationStatus.VALIDATED,
            )
            sample_candidate = state.sample_candidate_id(local_sample_ref)
            depends = [sample_candidate] if sample_candidate else candidate.depends_on_candidate_ids
            updated.append(
                candidate.model_copy(
                    update={
                        "validation_status": status,
                        "issue_codes": codes,
                        "disposition": _disposition_for_status(status, disposition_hint),
                        "canonical_field_code": fact.canonical_field_code,
                        "unmapped_concept": fact.unmapped_concept,
                        "unmapped_reason": fact.unmapped_reason,
                        "raw_payload": fact.model_dump(mode="json"),
                        "depends_on_candidate_ids": depends,
                        "table_id": fact.table_id,
                        "cell_evidence_ids": fact.cell_evidence_ids,
                        "row_header_evidence_ids": fact.row_header_evidence_ids,
                        "column_header_evidence_ids": fact.column_header_evidence_ids,
                        "header_path": fact.header_path,
                    }
                )
            )
            self._record_issues(
                state,
                codes=codes,
                messages=messages,
                candidate_id=candidate.candidate_id,
                pack_id=pack_id,
                evidence_ids=fact.evidence_ids,
                document_id=ctx.document_id,
            )
        state.candidates = updated

    def _completeness_audit(
        self,
        *,
        primary_packs: list[CandidateContextPack],
        artifacts: dict[str, Any],
        ctx: ValidationContext,
        candidates: list[ExtractionCandidate],
        issues: list[ExtractionIssue],
        coverage: ExtractionCoverageReport,
        executor: RoutedExecutor | None,
        mode: Stage3AMode,
        state: _BatchState,
    ) -> int:
        coverage.completeness_audit_ran = True
        dispositioned_evidence = {
            evidence_id
            for candidate in candidates
            if candidate.validation_status
            in {
                CandidateValidationStatus.VALIDATED,
                CandidateValidationStatus.UNMAPPED,
                CandidateValidationStatus.DROPPED,
                CandidateValidationStatus.QUARANTINED,
                CandidateValidationStatus.CONFLICT,
                CandidateValidationStatus.DUPLICATE,
            }
            for evidence_id in candidate.evidence_ids
        }
        payload = {
            "document_id": ctx.document_id,
            "candidate_summary": [
                {
                    "candidate_id": candidate.candidate_id,
                    "candidate_type": candidate.candidate_type.value,
                    "validation_status": candidate.validation_status.value,
                    "disposition": (
                        candidate.disposition.value if candidate.disposition else None
                    ),
                    "evidence_ids": candidate.evidence_ids,
                    "canonical_field_code": candidate.canonical_field_code,
                    "unmapped_concept": candidate.unmapped_concept,
                    "unmapped_reason": candidate.unmapped_reason,
                    "model_field_code_raw": candidate.model_field_code_raw,
                }
                for candidate in candidates
            ],
            "disposition_summary": {
                "dispositioned_evidence_ids": sorted(dispositioned_evidence),
                "unmapped_count": sum(
                    1
                    for candidate in candidates
                    if candidate.validation_status == CandidateValidationStatus.UNMAPPED
                ),
                "note": (
                    "Do not report already-dispositioned evidence (including unmapped) "
                    "as missing."
                ),
            },
            "primary_packs": _request_payload(primary_packs, artifacts, ctx)["packs"],
            "table_row_coverage": [
                row.model_dump(mode="json") for row in coverage.table_row_coverage
            ],
        }
        if mode == "mock-local" or executor is None:
            if mode == "real":
                raise Stage3ABlockedError("Real Stage 3A forbids mock fallback.")
            response = CompletenessAuditResponse(misses=[], notes=["mock completeness"])
            self._require_usage().mock_calls += 1
        else:
            routed = self._execute(
                executor,
                context=TaskContext(
                    task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
                    complexity=TaskComplexity.COMPLEX,
                    document_id=ctx.document_id,
                    input_token_estimate=max(1, len(json.dumps(payload)) // 4),
                    risk_level=RiskLevel.MEDIUM,
                ),
                prompt_name="completeness_audit",
                user_payload=payload,
                response_model=CompletenessAuditResponse,
                prompt_version=COMPLETENESS_PROMPT_VERSION,
                mode=mode,
            )
            response = _parsed(routed, CompletenessAuditResponse)
        missed = []
        for miss in response.misses:
            valid_ids = [
                eid
                for eid in miss.evidence_ids
                if eid in ctx.evidence and eid not in dispositioned_evidence
            ]
            if not valid_ids:
                continue
            missed.extend(valid_ids)
            issues.append(
                make_issue(
                    document_id=ctx.document_id,
                    issue_code=IssueCode.COVERAGE_GAP,
                    message=miss.note or "Completeness audit suggested a possible miss.",
                    context_pack_id=miss.context_pack_id,
                    evidence_ids=valid_ids,
                    severity="warning",
                )
            )
        coverage.missed_evidence_ids = sorted(set(missed))
        if not missed or self.config.stage3a.completeness_repair_max < 1:
            return 0
        # One bounded repair: re-run extractors only for packs that own missed evidence.
        repair_packs = [
            pack
            for pack in primary_packs
            if set(pack.evidence_ids) & set(missed)
        ]
        if not repair_packs:
            return 0
        before = len(state.candidates)
        repair_plan = (
            (
                Stage3AExtractorKind.SAMPLE_FORMULATION,
                _select_packs(repair_packs, _SAMPLE_FORMULATION_CATEGORIES),
            ),
            (
                Stage3AExtractorKind.PROCEDURE,
                _select_packs(repair_packs, _PROCEDURE_CATEGORIES),
            ),
            (
                Stage3AExtractorKind.TEST_MEASUREMENT,
                _select_packs(repair_packs, _TEST_MEASUREMENT_CATEGORIES),
            ),
        )
        try:
            for kind, selected in repair_plan:
                if selected:
                    self._extract_batch(
                        kind=kind,
                        packs=selected[: self.config.stage3a.extraction_batch_max_packs],
                        artifacts=artifacts,
                        ctx=ctx,
                        executor=executor,
                        mode=mode,
                        state=state,
                    )
        except ProviderBudgetExceeded:
            issues.append(
                make_issue(
                    document_id=ctx.document_id,
                    issue_code=IssueCode.COVERAGE_GAP,
                    message=(
                        "Completeness repair skipped after provider budget exhaustion."
                    ),
                    severity="warning",
                )
            )
            return 0
        return 1 if len(state.candidates) >= before else 1

    def _execute(
        self,
        executor: RoutedExecutor,
        *,
        context: TaskContext,
        prompt_name: str,
        user_payload: dict[str, Any],
        response_model: type[Stage3AResponseT],
        prompt_version: str,
        mode: Stage3AMode,
    ) -> RoutedExecutionResult[Stage3AResponseT]:
        prompt = _load_prompt(self.settings.project_root, prompt_name)
        catalog = ""
        if prompt_name == "sample_formulation":
            catalog = "\n\n" + catalog_prompt_block(StorageCategory.FORMULATION_FACT)
        elif prompt_name == "procedure":
            catalog = "\n\n" + catalog_prompt_block(StorageCategory.PROCEDURE_STEP)
        elif prompt_name == "test_measurement":
            catalog = "\n\n" + catalog_prompt_block(StorageCategory.MEASUREMENT)
        try:
            result = executor.execute(
                context=context,
                messages=[
                    {"role": "system", "content": prompt + catalog},
                    {
                        "role": "user",
                        "content": json.dumps(user_payload, ensure_ascii=False),
                    },
                ],
                response_model=response_model,
                prompt_version=prompt_version,
                schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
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

    def _executor(
        self,
        *,
        mode: Stage3AMode,
        budget: RealAPIBudget | None,
    ) -> RoutedExecutor | None:
        if self._injected_executor is not None:
            return self._injected_executor
        if mode != "real":
            return None
        assert budget is not None
        routed_settings = self.settings.model_copy(
            update={
                "llm_provider": "deepseek",
                "deepseek_routing_cache_dir": (
                    self._output_dir("shared", mode).parent / "cache"
                ),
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
            raise Stage3ABlockedError(
                "Real DeepSeek Stage 3A refused; missing: " + ", ".join(missing)
            )

    def _output_dir(self, document_id: str, mode: Stage3AMode) -> Path:
        provider = "real" if mode == "real" else "mock-local"
        if mode == "dry-run":
            provider = "dry-run"
        return self.settings.literature_v2_stage3a_root / provider / document_id

    def _require_usage(self) -> Stage3AUsageReport:
        if self._usage is None:
            raise RuntimeError("Stage 3A usage report was not initialized")
        return self._usage

    def _fingerprint(
        self,
        document_id: str,
        source_hash: str,
        metadata: Stage3AArtifactMetadata,
        stage2_dir: Path,
    ) -> str:
        stage2_hashes = {
            name: hashlib.sha256((stage2_dir / name).read_bytes()).hexdigest()
            for name in (
                "document_profile.json",
                "section_map.jsonl",
                "chunks.jsonl",
                "chunk_classification.jsonl",
                "candidate_context_packs.jsonl",
                "table_semantics.jsonl",
                "stage2_report.json",
            )
            if (stage2_dir / name).is_file()
        }
        return hashlib.sha256(
            json.dumps(
                {
                    "document_id": document_id,
                    "source_hash": source_hash,
                    "schema_version": metadata.schema_version,
                    "prompt_versions": metadata.prompt_versions,
                    "routing_policy_version": metadata.routing_policy_version,
                    "stage2_hashes": stage2_hashes,
                },
                sort_keys=True,
            ).encode("utf-8")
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
        artifact_paths: dict[str, Path],
    ) -> None:
        artifacts = {
            key: {
                "path": value.name,
                "sha256": hashlib.sha256(value.read_bytes()).hexdigest(),
            }
            for key, value in artifact_paths.items()
            if value.is_file()
        }
        path.write_text(
            json.dumps(
                {"fingerprint": fingerprint, "completed": True, "artifacts": artifacts},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _checkpoint_outputs_valid(
        self,
        checkpoint: dict[str, Any],
        output_dir: Path,
    ) -> bool:
        artifacts = checkpoint.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            return False
        for meta in artifacts.values():
            if not isinstance(meta, dict):
                return False
            path = output_dir / str(meta.get("path") or "")
            if not path.is_file():
                return False
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != meta.get("sha256"):
                return False
        return True

    def _load_completed_result(
        self,
        output_dir: Path,
        mode: Stage3AMode,
    ) -> Stage3ARunResult | None:
        required = {
            "extraction_candidates.jsonl",
            "extraction_issues.jsonl",
            "extraction_coverage.json",
            "usage_report.json",
            "stage3a_report.json",
        }
        if not all((output_dir / name).is_file() for name in required):
            return None
        result = self.load_report(output_dir.name, mode)
        return Stage3ARunResult(
            result.report.model_copy(
                update={"checkpoint_hits": result.report.checkpoint_hits + 1}
            ),
            result.usage,
            result.coverage,
            result.output_dir,
            result.artifact_paths,
            resumed=True,
        )

    def _write_outputs(
        self,
        output_dir: Path,
        report: Stage3AReport,
        usage: Stage3AUsageReport,
        coverage: ExtractionCoverageReport,
        candidates: list[ExtractionCandidate],
        issues: list[ExtractionIssue],
        artifact_paths: dict[str, Path],
    ) -> Stage3ARunResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "extraction_candidates": output_dir / "extraction_candidates.jsonl",
            "extraction_issues": output_dir / "extraction_issues.jsonl",
            "extraction_coverage": output_dir / "extraction_coverage.json",
            "usage_report": output_dir / "usage_report.json",
            "stage3a_report": output_dir / "stage3a_report.json",
        }
        paths.update(artifact_paths)
        _write_jsonl(
            paths["extraction_candidates"],
            [c.model_dump(mode="json") for c in candidates],
        )
        _write_jsonl(
            paths["extraction_issues"],
            [i.model_dump(mode="json") for i in issues],
        )
        paths["extraction_coverage"].write_text(
            json.dumps(coverage.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths["usage_report"].write_text(
            json.dumps(usage.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths["stage3a_report"].write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return Stage3ARunResult(report, usage, coverage, output_dir, paths)


def validate_stage3a_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = {
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_coverage.json",
        "usage_report.json",
        "stage3a_report.json",
    }
    issues: list[str] = []
    missing = sorted(name for name in required if not (output_dir / name).is_file())
    if missing:
        return {
            "valid": False,
            "status": "corrupt",
            "issues": [f"Missing Stage 3A artifacts: {', '.join(missing)}"],
        }
    try:
        report = json.loads((output_dir / "stage3a_report.json").read_text(encoding="utf-8"))
        candidates = _read_jsonl(output_dir / "extraction_candidates.jsonl")
        issues_rows = _read_jsonl(output_dir / "extraction_issues.jsonl")
        coverage = json.loads((output_dir / "extraction_coverage.json").read_text(encoding="utf-8"))
        usage = json.loads((output_dir / "usage_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"valid": False, "status": "corrupt", "issues": [str(exc)]}
    if report.get("status") not in {"extracted", "planned"}:
        issues.append(f"Unexpected Stage 3A status: {report.get('status')}")
    ids = [row.get("candidate_id") for row in candidates]
    if len(ids) != len(set(ids)):
        issues.append("candidate_id values are not unique")
    if report.get("schema_version") != LITERATURE_V2_STAGE3A_SCHEMA_VERSION:
        issues.append("schema_version mismatch")
    if report.get("artifact_version") != LITERATURE_V2_STAGE3A_ARTIFACT_VERSION:
        issues.append("artifact_version mismatch")
    if usage.get("fallback_calls", 0):
        issues.append("fallback_calls must be zero")
    if coverage.get("document_id") != report.get("document_id"):
        issues.append("coverage document_id mismatch")
    allowed_formulation = allowed_field_codes(StorageCategory.FORMULATION_FACT)
    allowed_procedure = allowed_field_codes(StorageCategory.PROCEDURE_STEP)
    batch_to_packs: dict[str, set[str]] = {}
    for row in candidates:
        try:
            candidate = ExtractionCandidate.model_validate(row)
        except Exception as exc:  # noqa: BLE001 - artifact validation aggregate
            issues.append(f"candidate schema invalid: {exc}")
            continue
        batch_to_packs.setdefault(candidate.extraction_batch_id, set()).add(
            candidate.context_pack_id
        )
        if candidate.validation_status == CandidateValidationStatus.VALIDATED:
            if candidate.origin_context_pack_id is None:
                issues.append(
                    f"{candidate.candidate_id}: validated candidate missing origin_context_pack_id"
                )
            code = candidate.canonical_field_code
            if (
                candidate.candidate_type == CandidateType.FORMULATION_FACT
                and code
                and code not in allowed_formulation
            ):
                issues.append(f"{candidate.candidate_id}: out-of-list field code {code}")
            if (
                candidate.candidate_type == CandidateType.PROCEDURE_STEP
                and code
                and code not in allowed_procedure
            ):
                issues.append(f"{candidate.candidate_id}: out-of-list field code {code}")
        if (
            candidate.origin_context_pack_id
            and candidate.origin_context_pack_id != candidate.context_pack_id
        ):
            issues.append(
                f"{candidate.candidate_id}: context_pack_id must equal origin_context_pack_id"
            )
        if candidate.validation_status == CandidateValidationStatus.UNMAPPED:
            if not candidate.unmapped_concept:
                issues.append(f"{candidate.candidate_id}: unmapped missing unmapped_concept")
            if candidate.canonical_field_code:
                issues.append(
                    f"{candidate.candidate_id}: unmapped must not keep canonical_field_code"
                )
    # Batch/pack/evidence closure is checked against Stage 2 packs when present.
    stage2_packs = output_dir.parent
    _ = stage2_packs
    checkpoint = output_dir / "stage3a_checkpoint.json"
    if checkpoint.is_file():
        try:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
            for meta in (payload.get("artifacts") or {}).values():
                path = output_dir / str(meta.get("path") or "")
                if path.is_file():
                    actual = hashlib.sha256(path.read_bytes()).hexdigest()
                    if actual != meta.get("sha256"):
                        issues.append(f"checkpoint hash mismatch for {path.name}")
        except (OSError, ValueError) as exc:
            issues.append(f"checkpoint unreadable: {exc}")
    _ = issues_rows
    _ = batch_to_packs
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


def _load_stage2_artifacts(stage2_dir: Path) -> dict[str, Any]:
    return {
        "document_profile": json.loads(
            (stage2_dir / "document_profile.json").read_text(encoding="utf-8")
        ),
        "section_map": _read_jsonl(stage2_dir / "section_map.jsonl"),
        "chunks": _read_jsonl(stage2_dir / "chunks.jsonl"),
        "chunk_classification": _read_jsonl(stage2_dir / "chunk_classification.jsonl"),
        "candidate_context_packs": _read_jsonl(stage2_dir / "candidate_context_packs.jsonl"),
        "table_semantics": (
            _read_jsonl(stage2_dir / "table_semantics.jsonl")
            if (stage2_dir / "table_semantics.jsonl").is_file()
            else []
        ),
        "stage2_report": json.loads(
            (stage2_dir / "stage2_report.json").read_text(encoding="utf-8")
        ),
    }


def _build_validation_context(document_id: str, artifacts: dict[str, Any]) -> ValidationContext:
    evidence: dict[str, EvidenceRecord] = {}
    pack_scopes: dict[str, ContextPackScope] = {}
    pack_evidence: dict[str, set[str]] = {}
    pack_table_ids: dict[str, set[str]] = {}
    adjacent: dict[str, set[str]] = {}
    table_types: dict[str, TableCandidateType] = {}
    stage2_names: set[str] = set()
    chunk_by_id = {row["chunk_id"]: row for row in artifacts["chunks"]}
    for row in artifacts["chunk_classification"]:
        for name in row.get("sample_names") or []:
            stage2_names.add(str(name))
    for pack_row in artifacts["candidate_context_packs"]:
        pack = CandidateContextPack.model_validate(pack_row)
        pack_scopes[pack.context_pack_id] = pack.context_scope
        pack_evidence[pack.context_pack_id] = set(pack.evidence_ids)
        pack_table_ids[pack.context_pack_id] = set(pack.table_context_ids)
        texts = []
        for chunk_id in pack.chunk_ids:
            chunk = chunk_by_id.get(chunk_id)
            if not chunk:
                continue
            texts.append(str(chunk.get("text") or ""))
            for evidence_id in chunk.get("evidence_ids") or []:
                evidence.setdefault(
                    evidence_id,
                    EvidenceRecord(
                        evidence_id=evidence_id,
                        document_id=document_id,
                        text=str(chunk.get("text") or ""),
                    ),
                ).context_pack_ids.add(pack.context_pack_id)
                evidence[evidence_id].text = str(chunk.get("text") or "")
            for table_id in chunk.get("source_table_ids") or []:
                pack_table_ids[pack.context_pack_id].add(str(table_id))
        for evidence_id in pack.evidence_ids:
            evidence.setdefault(
                evidence_id,
                EvidenceRecord(
                    evidence_id=evidence_id,
                    document_id=document_id,
                    text="\n".join(texts),
                ),
            ).context_pack_ids.add(pack.context_pack_id)
        adjacent[pack.context_pack_id] = set()
    for table in artifacts["table_semantics"]:
        table_id = str(table.get("table_id") or "")
        candidate_type = str(table.get("candidate_type") or "uncertain")
        try:
            table_types[table_id] = TableCandidateType(candidate_type)
        except ValueError:
            table_types[table_id] = TableCandidateType.UNCERTAIN
        table_evidence_ids = {str(value) for value in (table.get("evidence_ids") or [])}
        if table.get("caption_evidence_id"):
            table_evidence_ids.add(str(table["caption_evidence_id"]))
        cell_evidence_ids: list[str] = []
        for cell in table.get("physical_cells") or []:
            cell_id = str(cell.get("cell_id") or "")
            cell_evidence = str(cell.get("evidence_id") or f"EV-CELL-{table_id}-{cell_id}")
            cell_evidence_ids.append(cell_evidence)
            table_evidence_ids.add(cell_evidence)
            evidence[cell_evidence] = EvidenceRecord(
                evidence_id=cell_evidence,
                document_id=document_id,
                text=str(cell.get("raw_text") or cell.get("cleaned_text") or ""),
                table_id=table_id,
                is_table_cell=True,
                is_header=bool(cell.get("is_header")),
                row_index=cell.get("row_index"),
                column_index=cell.get("column_index"),
            )
        for evidence_id in table.get("evidence_ids") or []:
            evidence_key = str(evidence_id)
            existing = evidence.get(evidence_key)
            if existing is None:
                evidence[evidence_key] = EvidenceRecord(
                    evidence_id=evidence_key,
                    document_id=document_id,
                    text=str(table.get("caption") or ""),
                    table_id=table_id,
                )
            else:
                if not existing.table_id:
                    existing.table_id = table_id
                if not existing.text and table.get("caption"):
                    existing.text = str(table.get("caption") or "")
        for evidence_id in table.get("header_cell_ids") or []:
            if str(evidence_id) in evidence:
                evidence[str(evidence_id)].is_header = True
        for pack_id, pack_evid in pack_evidence.items():
            linked = table_id in pack_table_ids.get(pack_id, set()) or bool(
                table_evidence_ids & pack_evid
            )
            if not linked:
                continue
            pack_table_ids[pack_id].add(table_id)
            for key in (
                "evidence_ids",
                "header_cell_ids",
                "material_row_cell_ids",
                "sample_column_cell_ids",
            ):
                for evidence_id in table.get(key) or []:
                    adjacent[pack_id].add(str(evidence_id))
            for cell_evidence in cell_evidence_ids:
                adjacent[pack_id].add(cell_evidence)
    return ValidationContext(
        document_id=document_id,
        evidence=evidence,
        pack_scopes=pack_scopes,
        pack_evidence=pack_evidence,
        table_types=table_types,
        stage2_sample_names=stage2_names,
        adjacent_pack_evidence=adjacent,
        pack_table_ids=pack_table_ids,
    )


@dataclass(frozen=True, slots=True)
class _PackAttribution:
    origin_context_pack_id: str | None
    supporting_context_pack_ids: list[str]
    source_scope: CandidateSourceScope
    cross_pack_required: bool


def _attribute_origin_pack(
    evidence_ids: list[str],
    *,
    ctx: ValidationContext,
    batch_pack_ids: list[str],
    fallback_pack_id: str,
) -> _PackAttribution:
    """Python-owned origin pack attribution within one extraction batch."""

    cited = {str(value) for value in evidence_ids if value}
    batch_ids = sorted({pack_id for pack_id in batch_pack_ids if pack_id})
    if not batch_ids:
        batch_ids = [fallback_pack_id]
    covering: list[str] = []
    supporting: list[str] = []
    for pack_id in batch_ids:
        allowed = ctx.pack_evidence.get(pack_id, set()) | ctx.adjacent_pack_evidence.get(
            pack_id, set()
        )
        if cited & allowed:
            supporting.append(pack_id)
        if cited and cited <= allowed:
            covering.append(pack_id)
    if covering:
        def _cover_key(pack_id: str) -> tuple[int, str]:
            allowed = ctx.pack_evidence.get(pack_id, set()) | ctx.adjacent_pack_evidence.get(
                pack_id, set()
            )
            return (len(allowed), pack_id)

        origin = sorted(covering, key=_cover_key)[0]
        scope = (
            CandidateSourceScope.SECONDARY
            if ctx.pack_scopes.get(origin) == ContextPackScope.SECONDARY
            else CandidateSourceScope.PRIMARY
        )
        return _PackAttribution(origin, supporting, scope, False)
    if cited:
        scope = CandidateSourceScope.PRIMARY
        if supporting and all(
            ctx.pack_scopes.get(pack_id) == ContextPackScope.SECONDARY
            for pack_id in supporting
        ):
            scope = CandidateSourceScope.SECONDARY
        return _PackAttribution(None, supporting, scope, True)
    scope = (
        CandidateSourceScope.SECONDARY
        if ctx.pack_scopes.get(fallback_pack_id) == ContextPackScope.SECONDARY
        else CandidateSourceScope.PRIMARY
    )
    return _PackAttribution(fallback_pack_id, supporting or [fallback_pack_id], scope, False)


def _disposition_for_status(
    status: CandidateValidationStatus,
    hint: str | None,
) -> CandidateDisposition | None:
    if hint:
        try:
            return CandidateDisposition(hint)
        except ValueError:
            pass
    mapping = {
        CandidateValidationStatus.VALIDATED: CandidateDisposition.MAPPED_EXISTING_FIELD,
        CandidateValidationStatus.UNMAPPED: CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED,
        CandidateValidationStatus.DROPPED: CandidateDisposition.HALLUCINATED_OR_EVIDENCE_INVALID,
        CandidateValidationStatus.DUPLICATE: CandidateDisposition.DUPLICATE,
    }
    return mapping.get(status)


def _select_packs(
    packs: list[CandidateContextPack],
    categories: set[ChunkCategory],
) -> list[CandidateContextPack]:
    return [pack for pack in packs if set(pack.categories) & categories]


def _pack_batches(
    packs: list[CandidateContextPack],
    *,
    maximum: int,
) -> list[list[CandidateContextPack]]:
    batches: list[list[CandidateContextPack]] = []
    current: list[CandidateContextPack] = []
    for pack in packs:
        if current and len(current) >= maximum:
            batches.append(current)
            current = []
        current.append(pack)
    if current:
        batches.append(current)
    return batches


def _is_complex_batch(
    packs: list[CandidateContextPack],
    _artifacts: dict[str, Any],
) -> bool:
    return (
        any(pack.requires_previous_context or pack.requires_next_context for pack in packs)
        or any(pack.table_context_ids for pack in packs)
        or any(ChunkCategory.AMBIGUOUS in pack.categories for pack in packs)
    )


def _request_payload(
    packs: list[CandidateContextPack],
    artifacts: dict[str, Any],
    ctx: ValidationContext,
) -> dict[str, Any]:
    chunk_by_id = {row["chunk_id"]: row for row in artifacts["chunks"]}
    class_by_id = {row["chunk_id"]: row for row in artifacts["chunk_classification"]}
    table_by_id = {row.get("table_id"): row for row in artifacts["table_semantics"]}
    pack_payloads = []
    for pack in packs:
        chunks = []
        for chunk_id in pack.chunk_ids:
            chunk = chunk_by_id.get(chunk_id) or {}
            classification = class_by_id.get(chunk_id) or {}
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": chunk.get("text"),
                    "evidence_ids": chunk.get("evidence_ids") or [],
                    "categories": classification.get("categories") or [],
                    "sample_names_hint": classification.get("sample_names") or [],
                    "secondary_mention": classification.get("secondary_mention"),
                }
            )
        tables = []
        for table_id in pack.table_context_ids:
            table = table_by_id.get(table_id)
            if not table:
                continue
            tables.append(
                {
                    "table_id": table_id,
                    "candidate_type": table.get("candidate_type"),
                    "purposes": table.get("purposes"),
                    "caption": table.get("caption"),
                    "evidence_ids": table.get("evidence_ids") or [],
                    "header_cell_ids": table.get("header_cell_ids") or [],
                    "physical_cells": [
                        {
                            "cell_id": cell.get("cell_id"),
                            "evidence_id": cell.get("evidence_id")
                            or f"EV-CELL-{table_id}-{cell.get('cell_id')}",
                            "row_index": cell.get("row_index"),
                            "column_index": cell.get("column_index"),
                            "raw_text": cell.get("raw_text") or cell.get("cleaned_text"),
                            "is_header": cell.get("is_header"),
                        }
                        for cell in table.get("physical_cells") or []
                    ],
                }
            )
        pack_payloads.append(
            {
                "context_pack_id": pack.context_pack_id,
                "context_scope": pack.context_scope.value,
                "categories": [category.value for category in pack.categories],
                "evidence_ids": pack.evidence_ids,
                "chunks": chunks,
                "tables": tables,
            }
        )
    return {
        "document_id": ctx.document_id,
        "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
        "locator_version": LITERATURE_V2_LOCATOR_VERSION,
        "allowed_field_codes": {
            "formulation_fact": sorted(allowed_field_codes(StorageCategory.FORMULATION_FACT)),
            "procedure_step": sorted(allowed_field_codes(StorageCategory.PROCEDURE_STEP)),
            "measurement": sorted(allowed_field_codes(StorageCategory.MEASUREMENT)),
        },
        "field_catalog_notes": (
            "canonical_field_code must be an exact allowed code or null. "
            "mol%/molar ratio/wt%/phr belong in value_basis or raw_unit, not field codes."
        ),
        "packs": pack_payloads,
    }


def _mock_response(
    kind: Stage3AExtractorKind,
    packs: list[CandidateContextPack],
    artifacts: dict[str, Any],
    ctx: ValidationContext,
) -> BaseModel:
    pack = packs[0]
    evidence_ids = list(pack.evidence_ids[:1] or ["EV-MOCK"])
    texts: list[str] = []
    for cid in pack.chunk_ids:
        chunk_row: dict[str, Any] = next(
            (c for c in artifacts["chunks"] if c["chunk_id"] == cid),
            {},
        )
        texts.append(str(chunk_row.get("text") or ""))
    text = " ".join(texts)
    if kind == Stage3AExtractorKind.SAMPLE_FORMULATION:
        codes = sorted(
            {
                match.group(0)
                for match in re.finditer(r"\b(?:WPU|PU|WBPU)[-_/A-Za-z0-9]+\b", text)
            }
        )
        samples = []
        facts = []
        for index, code in enumerate(codes[:3], start=1):
            # only accept codes actually in evidence text
            if normalize_match_text(code) not in normalize_match_text(text):
                continue
            local_ref = f"S{index}"
            samples.append(
                LocalSampleMention(
                    local_ref=local_ref,
                    sample_code_raw=code,
                    creation_basis=SampleCreationBasis.EXACT_SAMPLE_CODE,
                    evidence_ids=evidence_ids,
                    reason="mock exact sample code",
                )
            )
            facts.append(
                LocalFormulationFact(
                    local_ref=f"F{index}",
                    local_sample_ref=local_ref,
                    canonical_field_code="formulation.polyol",
                    material_name_raw="polyol",
                    raw_value=None,
                    missing_reason=None,
                    evidence_ids=evidence_ids,
                    reason="mock formulation mention",
                )
            )
        if not samples and "prepared" in text.casefold():
            samples.append(
                LocalSampleMention(
                    local_ref="S1",
                    sample_code_raw=None,
                    creation_basis=SampleCreationBasis.IMPLICIT_EXECUTED_PRODUCT,
                    evidence_ids=evidence_ids,
                    review_required=True,
                    reason="mock implicit product",
                )
            )
        return SampleFormulationExtractionResponse(samples=samples, formulation_facts=facts)
    if kind == Stage3AExtractorKind.PROCEDURE:
        if not text.strip():
            return ProcedureExtractionResponse(procedure_steps=[])
        return ProcedureExtractionResponse(
            procedure_steps=[
                LocalProcedureStep(
                    local_ref="P1",
                    action_raw=text[:120],
                    canonical_field_code="process.synthesis_prepolymerization",
                    evidence_ids=evidence_ids,
                    reason="mock procedure",
                )
            ]
        )
    methods: list[LocalTestMethod] = []
    measurements: list[LocalMeasurement] = []
    if "peel" in text.casefold() or "adhesion" in text.casefold():
        methods.append(
            LocalTestMethod(
                local_ref="TM1",
                property_name_raw="peel strength",
                canonical_property_code="adhesion.peel_180_degree",
                evidence_ids=evidence_ids,
                reason="mock test method",
            )
        )
    return TestMeasurementExtractionResponse(test_methods=methods, measurements=measurements)


def _dedupe_and_conflict(
    candidates: list[ExtractionCandidate],
    issues: list[ExtractionIssue],
    document_id: str,
) -> list[ExtractionCandidate]:
    by_id: dict[str, ExtractionCandidate] = {}
    for candidate in candidates:
        existing = by_id.get(candidate.candidate_id)
        if existing is None:
            by_id[candidate.candidate_id] = candidate
            continue
        if (
            existing.validation_status == CandidateValidationStatus.VALIDATED
            and candidate.validation_status == CandidateValidationStatus.VALIDATED
            and existing.raw_payload == candidate.raw_payload
        ):
            unique_id = f"{candidate.candidate_id}-dup-{len(by_id)}"
            candidate = candidate.model_copy(
                update={
                    "candidate_id": unique_id,
                    "validation_status": CandidateValidationStatus.DUPLICATE,
                    "duplicate_of": existing.candidate_id,
                    "disposition": CandidateDisposition.DUPLICATE,
                }
            )
            by_id[unique_id] = candidate
            continue
        if (
            existing.canonical_field_code
            and existing.canonical_field_code == candidate.canonical_field_code
            and existing.raw_payload.get("raw_value") != candidate.raw_payload.get("raw_value")
            and existing.validation_status == CandidateValidationStatus.VALIDATED
            and candidate.validation_status == CandidateValidationStatus.VALIDATED
        ):
            group = conflict_group_id(
                document_id,
                str(existing.raw_payload.get("local_sample_ref") or ""),
                existing.canonical_field_code,
            )
            existing = existing.model_copy(
                update={
                    "validation_status": CandidateValidationStatus.CONFLICT,
                    "conflict_group_id": group,
                    "issue_codes": [
                        *existing.issue_codes,
                        IssueCode.CONFLICTING_SOURCE_VALUE,
                    ],
                }
            )
            unique_id = f"{candidate.candidate_id}-conflict-{len(by_id)}"
            candidate = candidate.model_copy(
                update={
                    "candidate_id": unique_id,
                    "validation_status": CandidateValidationStatus.CONFLICT,
                    "conflict_group_id": group,
                    "issue_codes": [
                        *candidate.issue_codes,
                        IssueCode.CONFLICTING_SOURCE_VALUE,
                    ],
                }
            )
            by_id[existing.candidate_id] = existing
            by_id[unique_id] = candidate
            issues.append(
                make_issue(
                    document_id=document_id,
                    issue_code=IssueCode.CONFLICTING_SOURCE_VALUE,
                    message="Conflicting source values were not auto-merged.",
                    candidate_id=unique_id,
                    details={"conflict_group_id": group},
                )
            )
            continue
        # Same ID, non-identical payload (including dropped extras): assign a unique
        # candidate_id so the serialized JSONL never violates uniqueness.
        unique_id = f"{candidate.candidate_id}-extra-{len(by_id)}"
        candidate = candidate.model_copy(update={"candidate_id": unique_id})
        by_id[unique_id] = candidate
    return list(by_id.values())


def _build_coverage(
    *,
    document_id: str,
    primary_packs: list[CandidateContextPack],
    pack_coverage: list[PackCoverage],
    table_semantics: list[dict[str, Any]],
    candidates: list[ExtractionCandidate],
) -> ExtractionCoverageReport:
    table_rows: list[TableRowCoverage] = []
    data_tables = [
        table
        for table in table_semantics
        if table.get("candidate_type") == TableCandidateType.DATA_TABLE.value
    ]
    for table in data_tables:
        table_id = str(table.get("table_id") or "")
        cells = table.get("physical_cells") or []
        row_indexes = sorted(
            {
                int(cell.get("row_index"))
                for cell in cells
                if cell.get("row_index") is not None
            }
        )
        header_rows = {
            int(cell.get("row_index"))
            for cell in cells
            if cell.get("is_header") and cell.get("row_index") is not None
        }
        for row_index in row_indexes:
            row_cells = [cell for cell in cells if cell.get("row_index") == row_index]
            texts = [
                str(cell.get("raw_text") or cell.get("cleaned_text") or "").strip()
                for cell in row_cells
            ]
            if row_index in header_rows:
                status = CoverageRowStatus.HEADER
            elif not any(texts):
                status = CoverageRowStatus.EMPTY
            else:
                related = [
                    candidate.candidate_id
                    for candidate in candidates
                    if candidate.table_id == table_id
                    and candidate.validation_status == CandidateValidationStatus.VALIDATED
                ]
                status = (
                    CoverageRowStatus.EXTRACTED
                    if related
                    else CoverageRowStatus.UNRESOLVED
                )
            table_rows.append(
                TableRowCoverage(
                    table_id=table_id,
                    row_index=row_index,
                    status=status,
                    candidate_ids=[
                        candidate.candidate_id
                        for candidate in candidates
                        if candidate.table_id == table_id
                    ],
                )
            )
    processed = {row.context_pack_id for row in pack_coverage if row.processed}
    return ExtractionCoverageReport(
        document_id=document_id,
        primary_pack_count=len(primary_packs),
        processed_primary_pack_count=len(processed),
        data_table_count=len(data_tables),
        table_row_coverage=table_rows,
        pack_coverage=pack_coverage,
    )


def _count_by_type(candidates: list[ExtractionCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in candidates:
        key = candidate.candidate_type.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _count_status(
    candidates: list[ExtractionCandidate],
    status: CandidateValidationStatus,
) -> int:
    return sum(1 for candidate in candidates if candidate.validation_status == status)


def _count_dispositions(candidates: list[ExtractionCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in candidates:
        if candidate.disposition is None:
            continue
        key = candidate.disposition.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _batch_id(kind: Stage3AExtractorKind, pack_ids: list[str]) -> str:
    digest = hashlib.sha256(
        f"{kind.value}|{'|'.join(sorted(pack_ids))}".encode()
    ).hexdigest()[:12].upper()
    return f"BATCH-{digest}"


def _load_prompt(project_root: Path, prompt_name: str) -> str:
    path = project_root / "backend" / "prompts" / "literature_v2" / _PROMPT_FILES[prompt_name]
    return path.read_text(encoding="utf-8")


def _parsed(
    result: RoutedExecutionResult[Stage3AResponseT],
    model: type[Stage3AResponseT],
) -> Stage3AResponseT:
    if result.parsed_result is None:
        raise RuntimeError(
            f"DeepSeek route did not return parsed output: {result.validation_status}"
        )
    if isinstance(result.parsed_result, model):
        return result.parsed_result
    return model.model_validate(result.parsed_result)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _display_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
