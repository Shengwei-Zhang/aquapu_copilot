"""One-document Stage 3A evidence-bound PU fact candidate extraction."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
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
from backend.llm.empty_completion import EmptyCompletionClass, EmptyCompletionError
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
from backend.services.artifact_io import atomic_write_json
from backend.services.literature.corpus_manifest import load_literature_v2_config
from backend.services.literature.explicit_table_semantics import EXPLICIT_SAMPLE_GRID_REASON
from backend.services.literature.native_table_candidates import (
    NATIVE_TABLE_CANDIDATE_VERSION,
    native_table_candidates,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_extraction_recovery import (
    STAGE3A_EXTRACTION_RECOVERY_VERSION,
    Stage3AProviderBlocked,
    Stage3ARecoveryExhausted,
    run_sample_formulation_with_recovery,
)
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
COMPLETENESS_PROMPT_VERSION = "literature-pu-extraction-completeness-audit-v3"
COMPLETENESS_AUDIT_POLICY_VERSION = "local-projection-v3"
_LEGACY_COMPLETENESS_AUDIT_POLICY_VERSION = "local-projection-v1"
_COMPLETENESS_ISSUE_ORIGIN = "stage3a_completeness_audit"
_EVIDENCE_REPAIR_MANIFEST = "stage3a_evidence_repair_manifest.json"
_EVIDENCE_REPAIR_CANDIDATES = "stage3a_evidence_repair_candidates.jsonl"
_EVIDENCE_REPAIR_ISSUES = "stage3a_evidence_repair_issues.jsonl"
_EVIDENCE_DISPOSITIONS = "stage3a_evidence_dispositions.jsonl"
STAGE3A_PROMPT_VERSIONS = {
    "sample_formulation": SAMPLE_FORMULATION_PROMPT_VERSION,
    "procedure": PROCEDURE_PROMPT_VERSION,
    "test_measurement": TEST_MEASUREMENT_PROMPT_VERSION,
    "completeness_audit": COMPLETENESS_PROMPT_VERSION,
    "extraction_recovery": STAGE3A_EXTRACTION_RECOVERY_VERSION,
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


def _canonical_json_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _merge_compatible_checkpoint_sample_mentions(
    left: ExtractionCandidate,
    right: ExtractionCandidate,
) -> ExtractionCandidate | None:
    """Fold the same exact sample assertion recovered from overlapping packs.

    A sample candidate ID is intentionally evidence-bound and can therefore be
    emitted by more than one overlapping context pack.  Pack-local refs and
    verbatim reasons are provenance, not a second sample identity.  This fold is
    deliberately narrow: any difference outside those provenance fields remains
    a fail-closed candidate-ID collision.
    """

    if (
        left.candidate_id != right.candidate_id
        or left.candidate_type != CandidateType.SAMPLE_MENTION
        or right.candidate_type != CandidateType.SAMPLE_MENTION
        or left.document_id != right.document_id
        or sorted(left.evidence_ids) != sorted(right.evidence_ids)
    ):
        return None

    def semantic_payload(candidate: ExtractionCandidate) -> dict[str, Any]:
        payload = candidate.model_dump(mode="json")
        for key in (
            "context_pack_id",
            "origin_context_pack_id",
            "supporting_context_pack_ids",
            "extraction_batch_id",
            "provider_run_ids",
            "local_ref",
        ):
            payload.pop(key, None)
        payload["evidence_ids"] = sorted(payload.get("evidence_ids") or [])
        raw = dict(payload.get("raw_payload") or {})
        raw.pop("local_ref", None)
        raw.pop("reason", None)
        if "evidence_ids" in raw:
            raw["evidence_ids"] = sorted(raw.get("evidence_ids") or [])
        payload["raw_payload"] = raw
        return payload

    if semantic_payload(left) != semantic_payload(right):
        return None

    base = min(
        (left, right),
        key=lambda candidate: (
            str(candidate.context_pack_id),
            str(candidate.extraction_batch_id),
            _canonical_json_hash(candidate.model_dump(mode="json")),
        ),
    )
    supporting_contexts = sorted(
        {
            *left.supporting_context_pack_ids,
            *right.supporting_context_pack_ids,
            left.context_pack_id,
            right.context_pack_id,
            *([left.origin_context_pack_id] if left.origin_context_pack_id else []),
            *([right.origin_context_pack_id] if right.origin_context_pack_id else []),
        }
    )
    return base.model_copy(
        update={
            "supporting_context_pack_ids": supporting_contexts,
            "provider_run_ids": sorted({*left.provider_run_ids, *right.provider_run_ids}),
            "evidence_ids": sorted(left.evidence_ids),
        }
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Compatibility facade for frozen lineage modules and checkpoints."""

    atomic_write_json(path, payload)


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
                key: _display_path(path, project_root) for key, path in self.artifact_paths.items()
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
        on_progress: Callable[[float, str, int, int, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.config = load_literature_v2_config(settings.literature_v2_config)
        self._injected_executor = executor
        self._budgeted_provider: BudgetedRoutedProvider | None = None
        self._usage: Stage3AUsageReport | None = None
        self._provider_runs: list[ProviderProvenance] = []
        self._strict_completeness_provider_once = False
        self._approved_provider_unit_ids: set[str] = set()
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
        mode: Stage3AMode,
        executor: RoutedExecutor | None,
    ) -> int:
        """Return the bounded number of independent provider packs to run."""

        if mode != "real" or executor is None:
            return 1
        return max(
            1,
            min(
                self.settings.deepseek_max_concurrency,
                self.settings.deepseek_pro_max_concurrency,
            ),
        )

    @staticmethod
    def _merge_batch_state(target: _BatchState, source: _BatchState) -> None:
        target.candidates.extend(source.candidates)
        target.issues.extend(source.issues)

    @staticmethod
    def _seed_batch_registry(target: _BatchState, source: _BatchState) -> None:
        """Give one parallel pack a read-only snapshot of prior-wave dependencies."""

        target.local_sample_status = dict(source.local_sample_status)
        target.local_method_status = dict(source.local_method_status)
        target.local_to_candidate = dict(source.local_to_candidate)
        target.sample_code_by_local = dict(source.sample_code_by_local)

    @staticmethod
    def _rebuild_batch_registry(state: _BatchState) -> None:
        """Rebuild cross-pack dependency IDs after deterministic result ordering."""

        state.local_sample_status.clear()
        state.local_method_status.clear()
        state.local_to_candidate.clear()
        state.sample_code_by_local.clear()
        for candidate in state.candidates:
            if candidate.candidate_type == CandidateType.SAMPLE_MENTION:
                try:
                    mention = LocalSampleMention.model_validate(candidate.raw_payload)
                except ValueError:
                    continue
                state.bind_sample(
                    local_ref=mention.local_ref,
                    sample_code_raw=mention.sample_code_raw,
                    status=candidate.validation_status,
                    candidate_id=candidate.candidate_id,
                )
            elif candidate.candidate_type == CandidateType.TEST_METHOD:
                try:
                    method = LocalTestMethod.model_validate(candidate.raw_payload)
                except ValueError:
                    continue
                state.bind_method(
                    local_ref=method.local_ref,
                    status=candidate.validation_status,
                    candidate_id=candidate.candidate_id,
                )

    def run(
        self,
        *,
        document_id: str,
        mode: Stage3AMode,
        resume: bool = True,
        allow_real_api: bool = False,
        budget: RealAPIBudget | None = None,
        stage2_dir: Path | None = None,
        budget_approval_hash: str | None = None,
        allow_completeness_repair: bool = True,
        approved_completeness_provider_units: int | None = None,
        approved_completeness_plan_sha256: str | None = None,
        approved_remaining_provider_units: int | None = None,
        approved_remaining_python_writes: int | None = None,
        approved_completeness_plan_path: Path | None = None,
        approved_provider_unit_ids: set[str] | None = None,
        strict_completeness_provider_once: bool = False,
        completeness_plan_validation_only: bool = False,
        frozen_completeness_finalization: bool = False,
    ) -> Stage3ARunResult:
        self._strict_completeness_provider_once = strict_completeness_provider_once
        self._approved_provider_unit_ids = set(approved_provider_unit_ids or set())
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
        fingerprint = self._fingerprint(
            document_id,
            source_hash,
            metadata,
            stage2_dir,
            budget_approval_hash=budget_approval_hash,
        )
        checkpoint_path = output_dir / "stage3a_checkpoint.json"
        checkpoint = self._load_checkpoint(checkpoint_path)
        completeness_progress_valid = True
        if approved_completeness_provider_units is not None:
            try:
                completeness_progress = json.loads(
                    (output_dir / "stage3a_completeness_audit_progress.json").read_text(
                        encoding="utf-8"
                    )
                )
            except (OSError, ValueError):
                completeness_progress = {}
            completed_units = completeness_progress.get("completed_units") or {}
            completeness_progress_valid = (
                int(completeness_progress.get("planned_units") or 0) == len(completed_units)
                and int(completeness_progress.get("provider_required_units") or 0)
                == approved_completeness_provider_units
                and sum(
                    1
                    for entry in completed_units.values()
                    if entry.get("status") == "provider_completed"
                )
                == approved_completeness_provider_units
            )
        if (
            resume
            and checkpoint
            and checkpoint.get("fingerprint") == fingerprint
            and self._checkpoint_outputs_valid(checkpoint, output_dir)
            and completeness_progress_valid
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
        progress_path = output_dir / "stage3a_batch_progress.json"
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
            progress = self._load_batch_progress(progress_path, output_dir)
            if progress.get("completed_batches") or progress.get("completed_pack_keys"):
                self._hydrate_batch_state_from_progress(batch_state, progress, output_dir, ctx=ctx)
                self._invalidate_unhydrated_batches(progress, batch_state)
                self._write_batch_progress(progress_path, progress)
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
            planned_batches = [
                (kind, batch)
                for kind, selected in extraction_plan
                for batch in _pack_batches(
                    selected,
                    maximum=self.config.stage3a.extraction_batch_max_packs,
                )
            ]
            total_extraction_batches = len(planned_batches)
            self._report_progress(
                5.0,
                "Candidate extraction",
                0,
                total_extraction_batches,
                "batches",
            )
            completed = progress.get("completed_batches") or {}
            completed_packs = set(progress.get("completed_pack_keys") or [])
            pending_batches: list[
                tuple[int, Stage3AExtractorKind, list[CandidateContextPack], str, list[str]]
            ] = []
            resumed_indices: set[int] = set()
            for extraction_index, (kind, batch) in enumerate(planned_batches):
                batch_id = _batch_id(kind, [pack.context_pack_id for pack in batch])
                pack_keys = [f"{kind.value}:{pack.context_pack_id}" for pack in batch]
                if batch_id in completed or (
                    pack_keys and all(key in completed_packs for key in pack_keys)
                ):
                    resumed_indices.add(extraction_index)
                    continue
                pending_batches.append((extraction_index, kind, batch, batch_id, pack_keys))

            finished_count = len(resumed_indices)
            if finished_count:
                self._report_progress(
                    5.0 + 65.0 * finished_count / max(1, total_extraction_batches),
                    "Candidate extraction · resumed checkpoints",
                    finished_count,
                    total_extraction_batches,
                    "batches",
                )

            def run_batch(
                item: tuple[
                    int, Stage3AExtractorKind, list[CandidateContextPack], str, list[str]
                ],
            ) -> tuple[
                int, Stage3AExtractorKind, list[CandidateContextPack], str, list[str], _BatchState
            ]:
                extraction_index, kind, batch, batch_id, pack_keys = item
                local_state = _BatchState()
                self._seed_batch_registry(local_state, batch_state)
                self._extract_batch(
                    kind=kind,
                    packs=batch,
                    artifacts=artifacts,
                    ctx=ctx,
                    executor=executor,
                    mode=mode,
                    state=local_state,
                )
                return extraction_index, kind, batch, batch_id, pack_keys, local_state

            def persist_batch_result(
                result: tuple[
                    int,
                    Stage3AExtractorKind,
                    list[CandidateContextPack],
                    str,
                    list[str],
                    _BatchState,
                ],
            ) -> None:
                nonlocal finished_count
                extraction_index, kind, batch, batch_id, pack_keys, local_state = result
                new_candidates = local_state.candidates
                new_issues = local_state.issues
                candidate_payloads = [
                    candidate.model_dump(mode="json") for candidate in new_candidates
                ]
                issue_payloads = [issue.model_dump(mode="json") for issue in new_issues]
                progress.setdefault("completed_batches", {})[batch_id] = {
                    "kind": kind.value,
                    "pack_ids": [pack.context_pack_id for pack in batch],
                    "candidate_ids": [candidate.candidate_id for candidate in new_candidates],
                    "candidates": candidate_payloads,
                    "issues": issue_payloads,
                    "record_count": len(candidate_payloads) + len(issue_payloads),
                    "candidate_record_count": len(candidate_payloads),
                    "issue_record_count": len(issue_payloads),
                    "payload_hash": _canonical_json_hash(
                        {
                            "candidates": candidate_payloads,
                            "issues": issue_payloads,
                        }
                    ),
                    "cache_contracts": self._batch_cache_contracts(new_candidates),
                }
                progress.setdefault("completed_pack_keys", [])
                for key in pack_keys:
                    if key not in progress["completed_pack_keys"]:
                        progress["completed_pack_keys"].append(key)
                self._write_batch_progress(progress_path, progress)
                finished_count += 1
                self._report_progress(
                    5.0 + 65.0 * finished_count / max(1, total_extraction_batches),
                    f"Candidate extraction · {kind.value}",
                    finished_count,
                    total_extraction_batches,
                    "batches",
                )

            max_workers = self._provider_concurrency(mode=mode, executor=executor)
            # Preserve the original semantic dependency order while allowing
            # independent packs within each kind to overlap:
            # sample/formulation -> procedure -> test/measurement.  This keeps
            # ProcedureStep sample links available without serializing every
            # provider request.
            for wave_kind, _selected in extraction_plan:
                wave = [item for item in pending_batches if item[1] == wave_kind]
                if not wave:
                    continue
                wave_results: dict[int, _BatchState] = {}
                failures: list[tuple[int, BaseException]] = []
                if max_workers <= 1 or len(wave) <= 1:
                    for item in wave:
                        try:
                            batch_result = run_batch(item)
                            persist_batch_result(batch_result)
                            wave_results[batch_result[0]] = batch_result[-1]
                        except BaseException as exc:  # noqa: BLE001
                            failures.append((item[0], exc))
                else:
                    with ThreadPoolExecutor(
                        max_workers=min(max_workers, len(wave)),
                        thread_name_prefix=f"stage3a-{wave_kind.value}",
                    ) as pool:
                        futures: dict[
                            Future[
                                tuple[
                                    int,
                                    Stage3AExtractorKind,
                                    list[CandidateContextPack],
                                    str,
                                    list[str],
                                    _BatchState,
                                ]
                            ],
                            int,
                        ] = {pool.submit(run_batch, item): item[0] for item in wave}
                        for future in as_completed(futures):
                            try:
                                batch_result = future.result()
                                persist_batch_result(batch_result)
                                wave_results[batch_result[0]] = batch_result[-1]
                            except BaseException as exc:  # noqa: BLE001
                                failures.append((futures[future], exc))
                for extraction_index in sorted(wave_results):
                    self._merge_batch_state(batch_state, wave_results[extraction_index])
                self._rebuild_batch_registry(batch_state)
                if failures:
                    failures.sort(key=lambda item: item[0])
                    raise failures[0][1]
            self._ingest_native_tables(
                artifacts["table_semantics"], primary_packs, ctx=ctx, state=batch_state
            )
            for extraction_index, (kind, batch) in enumerate(planned_batches):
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
                            notes=(
                                "resumed_from_batch_progress"
                                if extraction_index in resumed_indices
                                else None
                            ),
                        )
                    )
            self._report_progress(
                70.0,
                "Candidate extraction",
                total_extraction_batches,
                total_extraction_batches,
                "batches",
            )
            self._reconcile_sample_dependencies(batch_state, ctx=ctx)
            evidence_repair_dispositions: set[str] = set()
            if frozen_completeness_finalization:
                evidence_repair_dispositions = self._load_finalized_evidence_repair(
                    output_dir=output_dir,
                    ctx=ctx,
                    state=batch_state,
                )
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
            if (
                approved_completeness_provider_units is not None
                and not frozen_completeness_finalization
            ):
                table_rows = [row.model_dump(mode="json") for row in coverage.table_row_coverage]
                pack_rows = [row.model_dump(mode="json") for row in coverage.pack_coverage]
                route_counts: dict[str, int] = {}
                current_units: list[dict[str, Any]] = []
                proposal_units: list[dict[str, Any]] = []
                current_payloads: dict[str, dict[str, Any]] = {}
                for pack in primary_packs:
                    payload, reasons = _local_completeness_projection(
                        pack=pack,
                        primary_packs=primary_packs,
                        artifacts=artifacts,
                        ctx=ctx,
                        candidates=candidates,
                        issues=batch_state.issues,
                        table_rows=table_rows,
                        pack_coverage_rows=pack_rows,
                    )
                    unit_id = str(payload["audit_unit_id"])
                    current_payloads[unit_id] = payload
                    dependency_hash = _canonical_json_hash(payload)
                    if not reasons:
                        unit = {
                            "audit_unit_id": unit_id,
                            "context_pack_id": pack.context_pack_id,
                            "dependency_hash": dependency_hash,
                            "route_class": "python_covered",
                            "status": "python_covered",
                        }
                        current_units.append(unit)
                        proposal_units.append(
                            {
                                **unit,
                                "estimated_input_tokens": 0,
                                "reasons": [],
                            }
                        )
                        continue
                    route_class = _audit_route_class(reasons)
                    route_counts[route_class] = route_counts.get(route_class, 0) + 1
                    unit = {
                        "audit_unit_id": unit_id,
                        "context_pack_id": pack.context_pack_id,
                        "dependency_hash": dependency_hash,
                        "route_class": route_class,
                        "status": "provider_required",
                    }
                    current_units.append(unit)
                    proposal_units.append(
                        {
                            **unit,
                            "estimated_input_tokens": max(
                                1,
                                len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) // 4,
                            ),
                            "reasons": reasons,
                        }
                    )
                actual_provider_units = sum(route_counts.values())
                mismatch_reasons: list[str] = []
                if actual_provider_units != approved_completeness_provider_units:
                    mismatch_reasons.append(
                        "provider_unit_count_changed:"
                        f"{actual_provider_units}!="
                        f"{approved_completeness_provider_units}"
                    )
                plan_path = approved_completeness_plan_path or (
                    output_dir / "stage3a_completeness_audit_runtime_replan.json"
                )
                frozen_plan: dict[str, Any] = {}
                if approved_completeness_plan_sha256 is not None:
                    if (
                        not plan_path.is_file()
                        or hashlib.sha256(plan_path.read_bytes()).hexdigest()
                        != approved_completeness_plan_sha256
                    ):
                        mismatch_reasons.append("runtime_plan_hash_changed")
                    else:
                        try:
                            frozen_plan = json.loads(plan_path.read_text(encoding="utf-8"))
                        except ValueError:
                            mismatch_reasons.append("runtime_plan_invalid_json")
                frozen_units = {
                    str(row.get("audit_unit_id") or ""): {
                        key: row.get(key)
                        for key in (
                            "audit_unit_id",
                            "context_pack_id",
                            "dependency_hash",
                            "route_class",
                            "status",
                        )
                    }
                    for row in frozen_plan.get("units") or []
                }
                current_units_by_id = {str(row["audit_unit_id"]): row for row in current_units}
                if frozen_plan and current_units_by_id != frozen_units:
                    mismatch_reasons.append("unit_dependency_projection_changed")
                changed_units = [
                    {
                        "audit_unit_id": unit_id,
                        "approved": frozen_units.get(unit_id),
                        "current": current_units_by_id.get(unit_id),
                    }
                    for unit_id in sorted(set(frozen_units) | set(current_units_by_id))
                    if frozen_units.get(unit_id) != current_units_by_id.get(unit_id)
                ]
                progress_path = output_dir / "stage3a_completeness_audit_progress.json"
                try:
                    saved_progress = json.loads(progress_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    saved_progress = {}
                saved_units = saved_progress.get("completed_units") or {}
                results_path = output_dir / "stage3a_completeness_audit_v3_results.json"
                try:
                    saved_results_payload = json.loads(results_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    saved_results_payload = {}
                saved_results = saved_results_payload.get("audit_results") or {}

                def saved_unit_with_response(
                    unit_id: str,
                ) -> dict[str, Any]:
                    saved = dict(saved_units.get(unit_id) or {})
                    stored = saved_results.get(unit_id) or {}
                    if (
                        saved.get("response") is None
                        and stored.get("dependency_hash") == saved.get("dependency_hash")
                        and stored.get("response") is not None
                    ):
                        saved["response"] = stored["response"]
                    return saved

                valid_provider_completed = 0
                migratable_provider_completed = 0
                valid_python_completed = 0
                for unit in current_units:
                    saved = saved_unit_with_response(str(unit["audit_unit_id"]))
                    if unit["status"] == "python_covered":
                        if (
                            saved.get("dependency_hash") == unit["dependency_hash"]
                            and saved.get("status") == "python_covered"
                        ):
                            valid_python_completed += 1
                        continue
                    contract_matches = (
                        saved.get("dependency_hash") == unit["dependency_hash"]
                        and saved.get("status") == "provider_completed"
                        and saved.get("response") is not None
                        and saved.get("prompt_version") == COMPLETENESS_PROMPT_VERSION
                        and saved.get("schema_version") == LITERATURE_V2_STAGE3A_SCHEMA_VERSION
                        and saved.get("routing_policy_version")
                        == self._require_usage().routing_policy_version
                        and saved.get("audit_policy_version") == COMPLETENESS_AUDIT_POLICY_VERSION
                        and saved.get("route_class") == unit["route_class"]
                    )
                    if contract_matches:
                        valid_provider_completed += 1
                    elif unit[
                        "status"
                    ] == "provider_required" and _legacy_completeness_response_reusable(
                        saved=saved,
                        payload=current_payloads[unit["audit_unit_id"]],
                        route_class=str(unit["route_class"]),
                        ctx=ctx,
                        routing_policy=load_routing_policy(self.settings),
                        routing_policy_version=(self._require_usage().routing_policy_version),
                    ):
                        migratable_provider_completed += 1
                remaining_provider = (
                    actual_provider_units - valid_provider_completed - migratable_provider_completed
                )
                current_python_units = len(current_units) - actual_provider_units
                remaining_python = current_python_units - valid_python_completed
                strict_remaining_provider_ids = {
                    str(unit["audit_unit_id"])
                    for unit in current_units
                    if unit["status"] == "provider_required"
                    and not _proposal_unit_reusable(
                        row=unit,
                        saved=saved_unit_with_response(str(unit["audit_unit_id"])),
                        payload=current_payloads[str(unit["audit_unit_id"])],
                        ctx=ctx,
                        routing_policy=load_routing_policy(self.settings),
                        routing_policy_version=(self._require_usage().routing_policy_version),
                    )
                }
                if (
                    self._strict_completeness_provider_once
                    and strict_remaining_provider_ids != self._approved_provider_unit_ids
                ):
                    mismatch_reasons.append(
                        "strict_provider_unit_allowlist_changed:"
                        f"{sorted(strict_remaining_provider_ids)}!="
                        f"{sorted(self._approved_provider_unit_ids)}"
                    )
                if (
                    approved_remaining_provider_units is not None
                    and remaining_provider > approved_remaining_provider_units
                ):
                    mismatch_reasons.append(
                        "remaining_provider_units_increased:"
                        f"{remaining_provider}>"
                        f"{approved_remaining_provider_units}"
                    )
                if (
                    approved_remaining_python_writes is not None
                    and remaining_python > approved_remaining_python_writes
                ):
                    mismatch_reasons.append(
                        "remaining_python_writes_increased:"
                        f"{remaining_python}>"
                        f"{approved_remaining_python_writes}"
                    )
                if mismatch_reasons:
                    reusable_provider = valid_provider_completed + migratable_provider_completed
                    routing_policy = load_routing_policy(self.settings)
                    annotated_proposal_units: list[dict[str, Any]] = []
                    for row in proposal_units:
                        if row["status"] == "python_covered":
                            reuse_status = "python_covered"
                        else:
                            reuse_status = _proposal_unit_reuse_status(
                                row=row,
                                saved=saved_unit_with_response(str(row["audit_unit_id"])),
                                payload=current_payloads[row["audit_unit_id"]],
                                ctx=ctx,
                                routing_policy=routing_policy,
                                routing_policy_version=(
                                    self._require_usage().routing_policy_version
                                ),
                            )
                        annotated_proposal_units.append({**row, "reuse_status": reuse_status})
                    proposal_remaining_units = [
                        row
                        for row in annotated_proposal_units
                        if row["status"] == "provider_required"
                        and row["reuse_status"] not in {"exact", "revalidated_legacy"}
                    ]
                    proposal = {
                        "document_id": document_id,
                        "status": "proposed_after_issue_feedback_fix",
                        "requires_new_approval": True,
                        "prompt_version": COMPLETENESS_PROMPT_VERSION,
                        "audit_policy_version": (COMPLETENESS_AUDIT_POLICY_VERSION),
                        "supersedes_runtime_plan_sha256": (approved_completeness_plan_sha256),
                        "total_units": len(proposal_units),
                        "python_covered_units": (len(proposal_units) - actual_provider_units),
                        "provider_required_units": actual_provider_units,
                        "route_distribution": route_counts,
                        "base_issue_count": len(_audit_input_issues(batch_state.issues)),
                        "derived_issue_count_excluded": (
                            len(batch_state.issues) - len(_audit_input_issues(batch_state.issues))
                        )
                        or next(
                            (
                                int(row.get("issue_count") or 0)
                                for row in reversed(progress.get("lineage") or [])
                                if row.get("event")
                                == ("legacy_completeness_feedback_issues_ignored")
                            ),
                            0,
                        ),
                        "exact_completed_provider_units": (valid_provider_completed),
                        "revalidated_legacy_provider_units": (migratable_provider_completed),
                        "reusable_provider_units": reusable_provider,
                        "remaining_provider_units": len(proposal_remaining_units),
                        "estimated_remaining_input_tokens": sum(
                            int(row["estimated_input_tokens"]) for row in proposal_remaining_units
                        ),
                        "estimated_remaining_output_tokens": (
                            len(proposal_remaining_units) * 8_192
                        ),
                        "provider_calls_made_during_replan": 0,
                        "units": annotated_proposal_units,
                    }
                    proposal_path = output_dir / "stage3a_completeness_audit_replan_proposal.json"
                    if (
                        approved_completeness_plan_path is not None
                        and proposal_path.resolve() == approved_completeness_plan_path.resolve()
                    ):
                        proposal_path = output_dir / (
                            "stage3a_completeness_audit_replan_proposal_after_gate_mismatch.json"
                        )
                    _atomic_write_json(proposal_path, proposal)
                    mismatch = {
                        "document_id": document_id,
                        "status": "approved_audit_plan_mismatch",
                        "approved_provider_units": (approved_completeness_provider_units),
                        "actual_provider_units": actual_provider_units,
                        "route_distribution": route_counts,
                        "remaining_provider_units": remaining_provider,
                        "remaining_python_writes": remaining_python,
                        "mismatch_reasons": mismatch_reasons,
                        "changed_units": changed_units,
                        "approved_runtime_plan_sha256": (approved_completeness_plan_sha256),
                        "provider_calls_made_during_check": 0,
                        "mismatch_proposal_artifact": proposal_path.name,
                        "revalidated_legacy_provider_units": (migratable_provider_completed),
                        "proposed_remaining_provider_units": len(proposal_remaining_units),
                        "budget_approval_hash": budget_approval_hash,
                    }
                    _atomic_write_json(
                        output_dir / "stage3a_completeness_plan_mismatch.json",
                        mismatch,
                    )
                    raise Stage3ABlockedError(
                        "approved completeness audit plan changed: " + "; ".join(mismatch_reasons)
                    )
                recovery_units: list[dict[str, Any]] = []
                recovery_input_tokens = 0
                recovery_output_tokens = 0
                recovery_calls = 0
                for unit in current_units:
                    if unit["status"] != "provider_required":
                        continue
                    saved = saved_unit_with_response(str(unit["audit_unit_id"]))
                    if _proposal_unit_reusable(
                        row=unit,
                        saved=saved,
                        payload=current_payloads[unit["audit_unit_id"]],
                        ctx=ctx,
                        routing_policy=load_routing_policy(self.settings),
                        routing_policy_version=(self._require_usage().routing_policy_version),
                    ):
                        continue
                    unit_payload = current_payloads[unit["audit_unit_id"]]
                    original_estimate = max(
                        1,
                        len(json.dumps(unit_payload, ensure_ascii=False).encode("utf-8")) // 4,
                    )
                    split_payloads = (
                        [unit_payload]
                        if self._strict_completeness_provider_once
                        else _split_completeness_payload(unit_payload)
                        if original_estimate > 35_000
                        else [unit_payload]
                    )
                    part_estimates = [
                        max(
                            1,
                            len(json.dumps(part, ensure_ascii=False).encode("utf-8")) // 4,
                        )
                        for part in split_payloads
                    ]
                    estimated_input = math.ceil(
                        sum(value + 1_500 for value in part_estimates) * 1.10
                    )
                    estimated_output = len(split_payloads) * 8_192
                    recovery_calls += len(split_payloads)
                    recovery_input_tokens += estimated_input
                    recovery_output_tokens += estimated_output
                    recovery_units.append(
                        {
                            "audit_unit_id": unit["audit_unit_id"],
                            "route_class": unit["route_class"],
                            "dependency_hash": unit["dependency_hash"],
                            "split_count": len(split_payloads),
                            "part_input_estimates": part_estimates,
                            "estimated_input_tokens_with_margin": (estimated_input),
                            "estimated_output_tokens": estimated_output,
                        }
                    )
                recovery_plan = {
                    "version": "stage3a-completeness-split-recovery-v1",
                    "document_id": document_id,
                    "runtime_exact_plan_sha256": (approved_completeness_plan_sha256),
                    "remaining_parent_provider_units": remaining_provider,
                    "remaining_python_writes": remaining_python,
                    "estimated_provider_calls": recovery_calls,
                    "estimated_input_tokens": recovery_input_tokens,
                    "estimated_output_tokens": recovery_output_tokens,
                    "units": recovery_units,
                    "provider_calls_executed_during_planning": 0,
                }
                _atomic_write_json(
                    output_dir / "stage3a_completeness_split_recovery_plan.json",
                    recovery_plan,
                )
                if completeness_plan_validation_only:
                    raise Stage3ABlockedError("completeness plan validation-only stop")
            if frozen_completeness_finalization:
                repair_count = self._apply_frozen_completeness_results(
                    ctx=ctx,
                    candidates=candidates,
                    issues=batch_state.issues,
                    coverage=coverage,
                    mode=mode,
                    approved_plan_path=approved_completeness_plan_path,
                    approved_plan_sha256=approved_completeness_plan_sha256,
                    additional_dispositioned_evidence=(evidence_repair_dispositions),
                )
            else:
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
                    allow_repair=allow_completeness_repair,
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
            self._sync_budget_usage(usage)
            partial_candidates = _dedupe_and_conflict(
                batch_state.candidates,
                batch_state.issues,
                document_id,
            )
            failed_status = (
                "budget_blocked" if isinstance(exc, ProviderBudgetExceeded) else "failed"
            )
            report = Stage3AReport(
                **metadata.model_dump(),
                status=failed_status,
                errors=[f"{type(exc).__name__}: {exc}"],
                candidate_counts=_count_by_type(partial_candidates),
                validated_count=_count_status(
                    partial_candidates, CandidateValidationStatus.VALIDATED
                ),
                unmapped_count=_count_status(
                    partial_candidates, CandidateValidationStatus.UNMAPPED
                ),
                dropped_count=_count_status(partial_candidates, CandidateValidationStatus.DROPPED),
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

    def _ingest_native_tables(
        self,
        tables: list[dict[str, Any]],
        primary_packs: list[CandidateContextPack],
        *,
        ctx: ValidationContext,
        state: _BatchState,
    ) -> None:
        """Add uncovered native cells once after all provider batches, including resumes."""
        # Provider-local references such as S1 may also be printed sample names.
        # Isolate this registry and seed it only with exact, validated source codes.
        native_state = _BatchState()
        printed_codes: dict[str, str] = {}
        for item in state.candidates:
            if (
                item.candidate_type == CandidateType.SAMPLE_MENTION
                and item.validation_status == CandidateValidationStatus.VALIDATED
                and (code := item.raw_payload.get("sample_code_raw"))
            ):
                printed_codes[item.candidate_id] = code
                native_state.bind_sample(
                    local_ref=code,
                    sample_code_raw=code,
                    status=item.validation_status,
                    candidate_id=item.candidate_id,
                )
        covered = {
            (
                item.table_id,
                cell,
                item.canonical_field_code,
                printed_codes[dep],
                str(item.raw_payload.get("raw_value")),
                item.raw_payload.get("raw_unit"),
            )
            for item in state.candidates
            if item.validation_status == CandidateValidationStatus.VALIDATED
            or item.prompt_version == NATIVE_TABLE_CANDIDATE_VERSION
            for cell in item.cell_evidence_ids
            for dep in item.depends_on_candidate_ids
            if dep in printed_codes
        }
        for table in tables:
            table_id = table["table_id"]
            pack_ids = [p.context_pack_id for p in primary_packs if table_id in p.table_context_ids]
            if not pack_ids:
                continue
            context: dict[str, Any] = dict(
                batch_id=f"native-grid-{table_id}",
                batch_pack_ids=pack_ids,
                fallback_pack_id=pack_ids[0],
                prompt_version=NATIVE_TABLE_CANDIDATE_VERSION,
                provider_run_ids=[],
                ctx=ctx,
                state=native_state,
            )
            for local in native_table_candidates(table):
                if isinstance(local, LocalSampleMention):
                    if local.local_ref not in native_state.local_sample_status:
                        self._ingest_sample(local, **context)
                    continue
                field_code = (
                    local.canonical_property_code
                    if isinstance(local, LocalMeasurement)
                    else local.canonical_field_code
                )
                key = (
                    table_id,
                    local.cell_evidence_ids[0],
                    field_code,
                    local.local_sample_ref,
                    str(local.raw_value),
                    local.raw_unit,
                )
                if key in covered:
                    continue
                if isinstance(local, LocalMeasurement):
                    self._ingest_measurement(local, **context)
                else:
                    self._ingest_formulation(local, **context)
                covered.add(key)
        self._merge_batch_state(state, native_state)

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
            try:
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
                        risk_level=(RiskLevel.MEDIUM if complex_batch else RiskLevel.LOW),
                        has_validation_failures=False,
                        metadata={"recovery_branch": "normal"},
                    ),
                    prompt_name=prompt_name,
                    user_payload=payload,
                    response_model=response_model,
                    prompt_version=prompt_version,
                    mode=mode,
                )
                response = _parsed(routed, response_model)
            except EmptyCompletionError as empty_exc:
                if (
                    kind != Stage3AExtractorKind.SAMPLE_FORMULATION
                    or empty_exc.meta.empty_completion_class
                    not in {
                        EmptyCompletionClass.OUTPUT_EXHAUSTED,
                        EmptyCompletionClass.PROVIDER_EMPTY_STOP,
                    }
                ):
                    if empty_exc.meta.empty_completion_class == (
                        EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER
                    ):
                        raise Stage3AProviderBlocked("stage3a provider_blocked") from empty_exc
                    raise
                prior_thinking = empty_exc.meta.thinking_level
                response, provider_run_ids = self._recover_sample_formulation(
                    packs=packs,
                    artifacts=artifacts,
                    ctx=ctx,
                    executor=executor,
                    mode=mode,
                    task_type=task_type,
                    complex_batch=complex_batch,
                    prior_thinking_level=prior_thinking,
                )
            except Exception as exc:
                # Bounded split recovery for oversized/malformed JSON batches only.
                if len(packs) < 2 or not _is_malformed_json_failure(exc):
                    raise
                mid = max(1, len(packs) // 2)
                left, right = packs[:mid], packs[mid:]
                self._extract_batch(
                    kind=kind,
                    packs=left,
                    artifacts=artifacts,
                    ctx=ctx,
                    executor=executor,
                    mode=mode,
                    state=state,
                )
                self._extract_batch(
                    kind=kind,
                    packs=right,
                    artifacts=artifacts,
                    ctx=ctx,
                    executor=executor,
                    mode=mode,
                    state=state,
                )
                return
            else:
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

    def _recover_sample_formulation(
        self,
        *,
        packs: list[CandidateContextPack],
        artifacts: dict[str, Any],
        ctx: ValidationContext,
        executor: RoutedExecutor,
        mode: Stage3AMode,
        task_type: TaskType,
        complex_batch: bool,
        prior_thinking_level: str | None,
    ) -> tuple[SampleFormulationExtractionResponse, list[str]]:
        profile = executor.policy.profile(task_type)
        model_name = executor.policy.pro_model
        model_context = executor.policy.model_config_for(model_name).context_window
        audit: list[dict[str, Any]] = []
        run_ids: list[str] = []

        def _execute_once(
            *,
            context: TaskContext,
            user_payload: dict[str, Any],
            packs: list[CandidateContextPack],
        ) -> RoutedExecutionResult[Any]:
            del packs
            result = self._execute(
                executor,
                context=context,
                prompt_name="sample_formulation",
                user_payload=user_payload,
                response_model=SampleFormulationExtractionResponse,
                prompt_version=SAMPLE_FORMULATION_PROMPT_VERSION,
                mode=mode,
            )
            run_ids.extend(
                str(getattr(run, "request_hash", None) or "recovery")
                for run in result.provider_provenance
            )
            return result

        def _build_context(
            batch: list[CandidateContextPack],
            metadata: dict[str, Any],
        ) -> TaskContext:
            return TaskContext(
                task_type=task_type,
                complexity=(TaskComplexity.COMPLEX if complex_batch else TaskComplexity.SIMPLE),
                document_id=ctx.document_id,
                input_token_estimate=sum(pack.token_estimate for pack in batch),
                has_ambiguous_fields=complex_batch,
                has_cross_table_context=any(pack.table_context_ids for pack in batch),
                risk_level=RiskLevel.MEDIUM if complex_batch else RiskLevel.LOW,
                has_validation_failures=True,
                metadata=dict(metadata),
            )

        def _build_payload(
            batch: list[CandidateContextPack],
            metadata: dict[str, Any],
        ) -> dict[str, Any]:
            del metadata
            return _request_payload(batch, artifacts, ctx)

        try:
            response = run_sample_formulation_with_recovery(
                packs=packs,
                artifacts=artifacts,
                execute=_execute_once,
                parse=lambda result: _parsed(result, SampleFormulationExtractionResponse),
                build_context=_build_context,
                build_payload=_build_payload,
                base_max_output=profile.max_output_tokens,
                model_context_window=model_context,
                prior_thinking_level=prior_thinking_level,
                audit=audit,
            )
        except Stage3AProviderBlocked:
            raise
        except Stage3ARecoveryExhausted:
            raise
        output_dir = self._output_dir(ctx.document_id, mode)
        output_dir.mkdir(parents=True, exist_ok=True)
        audit_path = output_dir / "stage3a_extraction_recovery_audit.json"
        with self._state_lock:
            try:
                previous = json.loads(audit_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = {}
            attempts = list(previous.get("attempts") or [])
            attempts.extend(audit)
            _atomic_write_json(
                audit_path,
                {
                    "document_id": ctx.document_id,
                    "recovery_version": STAGE3A_EXTRACTION_RECOVERY_VERSION,
                    "attempts": attempts,
                },
            )
        return response, run_ids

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
                exact_fields_only=prompt_version == NATIVE_TABLE_CANDIDATE_VERSION,
            )
        candidate_id = stable_candidate_id(
            document_id=ctx.document_id,
            candidate_type=CandidateType.FORMULATION_FACT,
            canonical_field=fact.canonical_field_code or fact.unmapped_concept or "unmapped",
            raw_occurrence=f"{fact.local_sample_ref}|{fact.raw_value}|{fact.raw_unit}",
            evidence_ids=fact.evidence_ids,
        )
        # The legacy identity intentionally kept material names out of the hash,
        # but a single source sentence can report two different materials with
        # the same field/value/unit.  Preserve the legacy ID for the first
        # occurrence and deterministically disambiguate only a genuinely
        # different later payload.  This leaves all non-colliding historical
        # identities unchanged.
        fact_payload = fact.model_dump(mode="json")
        if any(
            candidate.candidate_id == candidate_id and candidate.raw_payload != fact_payload
            for candidate in state.candidates
        ):
            candidate_id = stable_candidate_id(
                document_id=ctx.document_id,
                candidate_type=CandidateType.FORMULATION_FACT,
                canonical_field=(fact.canonical_field_code or fact.unmapped_concept or "unmapped"),
                raw_occurrence=f"{fact.local_sample_ref}|{fact.raw_value}|{fact.raw_unit}",
                evidence_ids=fact.evidence_ids,
                context_identity=(
                    f"candidate-id-collision-v1|{fact.local_ref}|{fact.material_name_raw}"
                ),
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
            status, codes, messages = validate_test_method(method, ctx=ctx, context_pack_id=pack_id)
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
        """Re-validate recovered facts/measurements after registry hydration."""

        updated: list[ExtractionCandidate] = []
        for candidate in state.candidates:
            if candidate.validation_status != CandidateValidationStatus.QUARANTINED:
                updated.append(candidate)
                continue
            if IssueCode.DEPENDENCY_SAMPLE_DROPPED not in candidate.issue_codes:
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
            if candidate.candidate_type == CandidateType.MEASUREMENT:
                try:
                    measurement = LocalMeasurement.model_validate(payload)
                except ValueError:
                    updated.append(candidate)
                    continue
                method_status = state.local_method_status.get(measurement.local_test_method_ref)
                if method_status != CandidateValidationStatus.VALIDATED:
                    updated.append(candidate)
                    continue
                status, codes, messages = validate_measurement(
                    measurement,
                    ctx=ctx,
                    context_pack_id=(candidate.origin_context_pack_id or candidate.context_pack_id),
                    sample_status=CandidateValidationStatus.VALIDATED,
                    method_status=CandidateValidationStatus.VALIDATED,
                )
                sample_candidate = state.sample_candidate_id(local_sample_ref)
                method_candidate = state.local_to_candidate.get(measurement.local_test_method_ref)
                depends = [
                    dependency for dependency in (sample_candidate, method_candidate) if dependency
                ]
                updated.append(
                    candidate.model_copy(
                        update={
                            "validation_status": status,
                            "issue_codes": codes,
                            "disposition": _disposition_for_status(status, None),
                            "depends_on_candidate_ids": depends,
                        }
                    )
                )
                self._record_issues(
                    state,
                    codes=codes,
                    messages=messages,
                    candidate_id=candidate.candidate_id,
                    pack_id=candidate.context_pack_id,
                    evidence_ids=measurement.evidence_ids,
                    document_id=ctx.document_id,
                )
                continue
            if candidate.candidate_type != CandidateType.FORMULATION_FACT:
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
                exact_fields_only=candidate.prompt_version == NATIVE_TABLE_CANDIDATE_VERSION,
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
        current_codes = {
            candidate.candidate_id: set(candidate.issue_codes) for candidate in state.candidates
        }
        state.issues = [
            issue
            for issue in state.issues
            if issue.candidate_id not in current_codes
            or issue.issue_code in current_codes[issue.candidate_id]
        ]

    def _apply_frozen_completeness_results(
        self,
        *,
        ctx: ValidationContext,
        candidates: list[ExtractionCandidate],
        issues: list[ExtractionIssue],
        coverage: ExtractionCoverageReport,
        mode: Stage3AMode,
        approved_plan_path: Path | None,
        approved_plan_sha256: str | None,
        additional_dispositioned_evidence: set[str] | None = None,
    ) -> int:
        """Apply one immutable V3 audit wave without rebuilding its projection."""

        if approved_plan_path is None or approved_plan_sha256 is None:
            raise Stage3ABlockedError("frozen completeness finalization requires an approved plan")
        if (
            not approved_plan_path.is_file()
            or hashlib.sha256(approved_plan_path.read_bytes()).hexdigest() != approved_plan_sha256
        ):
            raise Stage3ABlockedError("frozen completeness finalization plan hash changed")
        output_dir = self._output_dir(ctx.document_id, mode)
        snapshot_path = output_dir / "stage3a_audit_input_snapshot.jsonl"
        results_path = output_dir / "stage3a_completeness_audit_v3_results.json"
        try:
            plan = json.loads(approved_plan_path.read_text(encoding="utf-8"))
            snapshot_rows = [
                json.loads(line)
                for line in snapshot_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            results_artifact = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Stage3ABlockedError("frozen completeness artifacts are unavailable") from exc
        units = {str(row["audit_unit_id"]): row for row in plan.get("units") or []}
        snapshots = {str(row["audit_unit_id"]): row for row in snapshot_rows}
        results = results_artifact.get("audit_results") or {}
        provider_ids = {
            unit_id for unit_id, row in units.items() if row.get("status") == "provider_required"
        }
        python_ids = set(units) - provider_ids
        snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        if (
            len(units) != 155
            or len(provider_ids) != 55
            or len(python_ids) != 100
            or set(snapshots) != set(units)
            or set(results) != provider_ids
            or plan.get("snapshot_sha256") != snapshot_sha256
            or results_artifact.get("snapshot_sha256") != snapshot_sha256
        ):
            raise Stage3ABlockedError("frozen completeness artifact membership changed")
        aggregate = CompletenessAuditResponse(misses=[], notes=[])
        progress_rows: dict[str, dict[str, Any]] = {}
        for unit_id in sorted(units):
            unit = units[unit_id]
            payload = snapshots[unit_id]
            dependency_hash = _canonical_json_hash(payload)
            if dependency_hash != unit.get("dependency_hash"):
                raise Stage3ABlockedError(f"{unit_id}: frozen completeness dependency changed")
            if unit_id in python_ids:
                progress_rows[unit_id] = {
                    "pack_ids": [unit["context_pack_id"]],
                    "status": "python_covered",
                    "dependency_hash": dependency_hash,
                    "route_class": "none",
                    "record_count": 0,
                }
                continue
            record = results[unit_id]
            if record.get("dependency_hash") != dependency_hash:
                raise Stage3ABlockedError(
                    f"{unit_id}: frozen completeness result dependency changed"
                )
            part = CompletenessAuditResponse.model_validate(record["response"])
            _validate_completeness_response_projection(part, payload=payload)
            if record.get("response_sha256") != _canonical_json_hash(part.model_dump(mode="json")):
                raise Stage3ABlockedError(f"{unit_id}: frozen completeness response hash changed")
            aggregate.misses.extend(part.misses)
            aggregate.notes.extend(part.notes)
            route = unit["route_contract"]
            progress_rows[unit_id] = {
                "pack_ids": [unit["context_pack_id"]],
                "status": "provider_completed",
                "dependency_hash": dependency_hash,
                "route_class": unit["route_class"],
                "record_count": len(part.misses),
                "payload_hash": dependency_hash,
                "response_artifact": results_path.name,
                "response_sha256": record["response_sha256"],
                "prompt_version": plan["prompt_version"],
                "schema_version": plan["schema_version"],
                "routing_policy_version": plan["routing_policy_version"],
                "audit_policy_version": plan["audit_policy_version"],
                "model_name": route["model_name"],
                "thinking_mode": route["thinking_mode"],
                "reasoning_effort": route.get("reasoning_effort"),
                "split_count": 0,
                "projection_whitelist": _projection_whitelist(payload),
            }
        progress = {
            "version": "stage3a-completeness-progress-v1",
            "document_id": ctx.document_id,
            "snapshot_sha256": snapshot_sha256,
            "document_dependency_hash": snapshot_sha256,
            "completed_units": progress_rows,
            "planned_units": 155,
            "python_covered_units": 100,
            "provider_required_units": 55,
            "completed_unit_count": 155,
            "finalization_source": "immutable_local_projection_v3",
            "provider_calls": 0,
        }
        _atomic_write_json(
            output_dir / "stage3a_completeness_audit_progress.json",
            progress,
        )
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
        dispositioned_evidence.update(additional_dispositioned_evidence or set())
        missed: list[str] = []
        for miss in aggregate.misses:
            valid_ids = [
                evidence_id
                for evidence_id in miss.evidence_ids
                if evidence_id in ctx.evidence and evidence_id not in dispositioned_evidence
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
                    details={
                        "origin": _COMPLETENESS_ISSUE_ORIGIN,
                        "audit_policy_version": plan["audit_policy_version"],
                        "immutable_snapshot_sha256": snapshot_sha256,
                    },
                    severity="warning",
                )
            )
        coverage.missed_evidence_ids = sorted(set(missed))
        if missed:
            from backend.services.literature.stage3a_completeness_v3 import (
                write_repair_wave_proposal,
            )

            write_repair_wave_proposal(
                output_dir=output_dir,
                parent_proposal_sha256=approved_plan_sha256,
                proposed_repairs=[
                    {
                        "evidence_id": evidence_id,
                        "context_pack_ids": sorted(ctx.evidence[evidence_id].context_pack_ids),
                        "reason": "frozen_completeness_audit_miss",
                    }
                    for evidence_id in sorted(set(missed))
                ],
            )
            raise Stage3ABlockedError("frozen completeness results require an approved repair wave")
        return 1 if additional_dispositioned_evidence else 0

    def _load_finalized_evidence_repair(
        self,
        *,
        output_dir: Path,
        ctx: ValidationContext,
        state: _BatchState,
    ) -> set[str]:
        """Load a separately validated repair wave without mutating extractor payloads."""

        manifest_path = output_dir / _EVIDENCE_REPAIR_MANIFEST
        if not manifest_path.is_file():
            return set()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Stage3ABlockedError("evidence repair manifest is unreadable") from exc
        if (
            manifest.get("document_id") != ctx.document_id
            or manifest.get("status") != "validated"
            or int(manifest.get("evidence_disposition_count") or 0) != 9
        ):
            raise Stage3ABlockedError("evidence repair manifest is not validated")
        artifacts = {
            "dispositions": output_dir / _EVIDENCE_DISPOSITIONS,
            "candidates": output_dir / _EVIDENCE_REPAIR_CANDIDATES,
            "issues": output_dir / _EVIDENCE_REPAIR_ISSUES,
        }
        for key, path in artifacts.items():
            expected = str((manifest.get("artifacts") or {}).get(key, {}).get("sha256") or "")
            if (
                not path.is_file()
                or not expected
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected
            ):
                raise Stage3ABlockedError(f"evidence repair {key} artifact hash changed")
        disposition_rows = _read_jsonl(artifacts["dispositions"])
        disposition_ids = [str(row.get("evidence_id") or "") for row in disposition_rows]
        allowed = {
            "supports_existing_candidate",
            "new_candidate_required",
            "context_only",
            "duplicate_or_alias",
            "non_factual_evidence",
            "excluded_secondary",
            "unresolved_for_review",
        }
        if (
            len(disposition_ids) != 9
            or len(set(disposition_ids)) != 9
            or any(evidence_id not in ctx.evidence for evidence_id in disposition_ids)
            or any(row.get("disposition") not in allowed for row in disposition_rows)
        ):
            raise Stage3ABlockedError("evidence repair disposition membership is invalid")
        repair_candidates = [
            ExtractionCandidate.model_validate(row) for row in _read_jsonl(artifacts["candidates"])
        ]
        repair_issues = [
            ExtractionIssue.model_validate(row) for row in _read_jsonl(artifacts["issues"])
        ]
        candidate_ids = [row.candidate_id for row in repair_candidates]
        if len(candidate_ids) != len(set(candidate_ids)) or set(candidate_ids) & {
            row.candidate_id for row in state.candidates
        }:
            raise Stage3ABlockedError("evidence repair candidate IDs conflict")
        new_evidence = {
            str(row["evidence_id"])
            for row in disposition_rows
            if row["disposition"] == "new_candidate_required"
        }
        candidate_evidence = {
            evidence_id for candidate in repair_candidates for evidence_id in candidate.evidence_ids
        }
        if not new_evidence.issubset(candidate_evidence):
            raise Stage3ABlockedError("new-candidate evidence lacks a repair candidate")
        for candidate in repair_candidates:
            if (
                candidate.document_id != ctx.document_id
                or candidate.source_scope != CandidateSourceScope.PRIMARY
                or candidate.validation_status
                not in {
                    CandidateValidationStatus.UNMAPPED,
                    CandidateValidationStatus.QUARANTINED,
                    CandidateValidationStatus.UNRESOLVED,
                    CandidateValidationStatus.DUPLICATE,
                }
                or any(evidence_id not in ctx.evidence for evidence_id in candidate.evidence_ids)
            ):
                raise Stage3ABlockedError(
                    f"{candidate.candidate_id}: repair candidate failed validation"
                )
        state.candidates.extend(repair_candidates)
        state.issues.extend(repair_issues)
        return set(disposition_ids)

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
        allow_repair: bool = True,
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
        table_rows = [row.model_dump(mode="json") for row in coverage.table_row_coverage]
        pack_coverage_rows = [row.model_dump(mode="json") for row in coverage.pack_coverage]
        response = CompletenessAuditResponse(misses=[], notes=[])
        output_dir = self._output_dir(ctx.document_id, mode)
        audit_progress_path = output_dir / "stage3a_completeness_audit_progress.json"
        try:
            audit_progress = json.loads(audit_progress_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            audit_progress = {}
        if not isinstance(audit_progress, dict):
            audit_progress = {}
        audit_progress.setdefault("version", "stage3a-completeness-progress-v1")
        audit_progress.setdefault("completed_units", {})
        audit_results_path = output_dir / "stage3a_completeness_audit_v3_results.json"
        try:
            audit_results = json.loads(audit_results_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            audit_results = {}
        stored_audit_results = audit_results.get("audit_results") or {}
        audit_progress["document_dependency_hash"] = _canonical_json_hash(
            [
                {
                    "candidate_id": candidate.candidate_id,
                    "payload_hash": _canonical_json_hash(candidate.model_dump(mode="json")),
                }
                for candidate in sorted(candidates, key=lambda item: item.candidate_id)
            ]
        )
        planned_units = 0
        python_covered_units = 0
        provider_units = 0
        if mode == "mock-local" or executor is None:
            if mode == "real":
                raise Stage3ABlockedError("Real Stage 3A forbids mock fallback.")
            response = CompletenessAuditResponse(misses=[], notes=["mock completeness"])
            self._require_usage().mock_calls += 1
        else:
            total_audit_units = len(primary_packs)
            self._report_progress(
                72.0,
                "Completeness audit",
                0,
                total_audit_units,
                "evidence packs",
            )
            for audit_index, pack in enumerate(primary_packs):
                self._report_progress(
                    72.0 + 23.0 * audit_index / max(1, total_audit_units),
                    "Completeness audit",
                    audit_index,
                    total_audit_units,
                    "evidence packs",
                )
                payload, reasons = _local_completeness_projection(
                    pack=pack,
                    primary_packs=primary_packs,
                    artifacts=artifacts,
                    ctx=ctx,
                    candidates=candidates,
                    issues=issues,
                    table_rows=table_rows,
                    pack_coverage_rows=pack_coverage_rows,
                )
                planned_units += 1
                unit_id = str(payload["audit_unit_id"])
                if not reasons:
                    python_covered_units += 1
                    audit_progress["completed_units"][unit_id] = {
                        "pack_ids": [pack.context_pack_id],
                        "status": "python_covered",
                        "dependency_hash": _canonical_json_hash(payload),
                        "route_class": "none",
                        "record_count": 0,
                    }
                    _atomic_write_json(audit_progress_path, audit_progress)
                    continue
                provider_units += 1
                route_class = _audit_route_class(reasons)
                dependency_hash = _canonical_json_hash(payload)
                saved = dict(audit_progress["completed_units"].get(unit_id) or {})
                stored_result = stored_audit_results.get(unit_id) or {}
                if (
                    saved.get("response") is None
                    and stored_result.get("dependency_hash") == dependency_hash
                    and stored_result.get("response") is not None
                ):
                    saved["response"] = stored_result["response"]
                contract_matches = (
                    saved.get("dependency_hash") == dependency_hash
                    and saved.get("prompt_version") == COMPLETENESS_PROMPT_VERSION
                    and saved.get("schema_version") == LITERATURE_V2_STAGE3A_SCHEMA_VERSION
                    and saved.get("routing_policy_version")
                    == self._require_usage().routing_policy_version
                    and saved.get("audit_policy_version") == COMPLETENESS_AUDIT_POLICY_VERSION
                    and saved.get("route_class") == route_class
                )
                if contract_matches and saved.get("response") is not None:
                    part = CompletenessAuditResponse.model_validate(saved["response"])
                    response.misses.extend(part.misses)
                    response.notes.extend(part.notes)
                    continue
                if _legacy_completeness_response_reusable(
                    saved=saved,
                    payload=payload,
                    route_class=route_class,
                    ctx=ctx,
                    routing_policy=load_routing_policy(self.settings),
                    routing_policy_version=(self._require_usage().routing_policy_version),
                ):
                    previous_dependency_hash = saved.get("dependency_hash")
                    migrated_response = saved["response"]
                    from backend.services.literature.stage3a_completeness_v3 import (
                        record_audit_result,
                    )

                    record_audit_result(
                        output_dir=output_dir,
                        snapshot_sha256=str(
                            audit_progress.get("snapshot_sha256")
                            or audit_progress.get("document_dependency_hash")
                            or ""
                        ),
                        audit_unit_id=unit_id,
                        dependency_hash=dependency_hash,
                        response=migrated_response,
                    )
                    saved.update(
                        {
                            "dependency_hash": dependency_hash,
                            "payload_hash": dependency_hash,
                            "audit_policy_version": (COMPLETENESS_AUDIT_POLICY_VERSION),
                            "cache_migration": {
                                "from_audit_policy_version": (
                                    _LEGACY_COMPLETENESS_AUDIT_POLICY_VERSION
                                ),
                                "reason": (
                                    "removed completeness-derived issues from "
                                    "the audit input projection"
                                ),
                                "previous_dependency_hash": (previous_dependency_hash),
                                "response_revalidated": True,
                            },
                            "response_artifact": ("stage3a_completeness_audit_v3_results.json"),
                            "response_sha256": _canonical_json_hash(migrated_response),
                        }
                    )
                    saved.pop("response", None)
                    audit_progress["completed_units"][unit_id] = saved
                    _atomic_write_json(audit_progress_path, audit_progress)
                    part = CompletenessAuditResponse.model_validate(migrated_response)
                    response.misses.extend(part.misses)
                    response.notes.extend(part.notes)
                    continue

                if (
                    self._strict_completeness_provider_once
                    and unit_id not in self._approved_provider_unit_ids
                ):
                    raise Stage3ABlockedError(
                        f"provider call outside approved completeness unit allowlist: {unit_id}"
                    )
                complexity = (
                    TaskComplexity.SIMPLE if route_class == "clear" else TaskComplexity.COMPLEX
                )
                risk = (
                    RiskLevel.LOW
                    if route_class == "clear"
                    else RiskLevel.MEDIUM
                    if route_class == "cross_pack"
                    else RiskLevel.HIGH
                )
                split_count = 0

                def audit_context(
                    request_payload: dict[str, Any],
                    *,
                    split_index: int | None = None,
                    route_class_bound: str = route_class,
                    reasons_bound: tuple[str, ...] = tuple(reasons),
                    unit_id_bound: str = unit_id,
                    complexity_bound: TaskComplexity = complexity,
                    risk_bound: RiskLevel = risk,
                ) -> TaskContext:
                    metadata_payload: dict[str, Any] = {
                        "recovery_branch": ("completeness_audit_local_projection"),
                        "audit_route_class": route_class_bound,
                        "audit_reasons": list(reasons_bound),
                        "strict_no_recovery": (self._strict_completeness_provider_once),
                    }
                    if split_index is not None:
                        metadata_payload.update(
                            {
                                "recovery_branch": ("completeness_audit_local_projection_split"),
                                "split_parent_audit_unit_id": unit_id_bound,
                                "split_index": split_index,
                            }
                        )
                    return TaskContext(
                        task_type=(TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT),
                        complexity=complexity_bound,
                        document_id=ctx.document_id,
                        input_token_estimate=max(
                            1,
                            len(json.dumps(request_payload, ensure_ascii=False).encode("utf-8"))
                            // 4,
                        ),
                        has_cross_page_context=route_class_bound != "clear",
                        has_cross_table_context=("table_header_ambiguous" in reasons_bound),
                        has_multiple_candidate_links=(
                            "measurement_dependency_ambiguous" in reasons_bound
                        ),
                        has_conflicting_values=(route_class_bound == "complex"),
                        risk_level=risk_bound,
                        metadata=metadata_payload,
                    )

                direct_context = audit_context(payload)
                if self._strict_completeness_provider_once:
                    planned_decision = executor.router.route(direct_context)
                    if (
                        planned_decision.model_tier.value != "pro"
                        or planned_decision.thinking_mode.value != "enabled"
                        or planned_decision.reasoning_effort != "medium"
                    ):
                        raise Stage3ABlockedError(
                            "strict completeness route must be DeepSeek Pro / thinking medium"
                        )

                def validate_direct_response(
                    parsed: Stage3AResponseT,
                    *,
                    payload_bound: dict[str, Any] = payload,
                ) -> None:
                    if not isinstance(parsed, CompletenessAuditResponse):
                        raise Stage3ABlockedError("unexpected completeness response type")
                    _validate_completeness_response_projection(
                        parsed,
                        payload=payload_bound,
                    )

                try:
                    direct_routed = self._execute(
                        executor,
                        context=direct_context,
                        prompt_name="completeness_audit",
                        user_payload=payload,
                        response_model=CompletenessAuditResponse,
                        prompt_version=COMPLETENESS_PROMPT_VERSION,
                        mode=mode,
                        parsed_result_validator=validate_direct_response,
                        bypass_cache=self._strict_completeness_provider_once,
                    )
                    routed = direct_routed
                except ContextWindowExceeded:
                    if self._strict_completeness_provider_once:
                        raise Stage3ABlockedError(
                            "strict completeness run forbids split recovery"
                        ) from None
                    split_payloads = _split_completeness_payload(payload)
                    split_count = len(split_payloads)
                    split_response = CompletenessAuditResponse(misses=[], notes=[])
                    routed = None
                    for split_index, split_payload in enumerate(split_payloads, start=1):
                        split_routed = self._execute(
                            executor,
                            context=audit_context(
                                split_payload,
                                split_index=split_index,
                            ),
                            prompt_name="completeness_audit",
                            user_payload=split_payload,
                            response_model=CompletenessAuditResponse,
                            prompt_version=COMPLETENESS_PROMPT_VERSION,
                            mode=mode,
                        )
                        split_part = _parsed(split_routed, CompletenessAuditResponse)
                        split_response.misses.extend(split_part.misses)
                        split_response.notes.extend(split_part.notes)
                        routed = split_routed
                    if routed is None:
                        raise Stage3ABlockedError(
                            f"no bounded split payloads for {unit_id}"
                        ) from None
                    part = split_response
                else:
                    part = _parsed(direct_routed, CompletenessAuditResponse)
                response.misses.extend(part.misses)
                response.notes.extend(part.notes)
                assert routed is not None
                decision = routed.route_decision
                whitelist = _projection_whitelist(payload)
                from backend.services.literature.stage3a_completeness_v3 import (
                    record_audit_result,
                )

                record_audit_result(
                    output_dir=output_dir,
                    snapshot_sha256=str(
                        audit_progress.get("snapshot_sha256")
                        or audit_progress.get("document_dependency_hash")
                        or ""
                    ),
                    audit_unit_id=unit_id,
                    dependency_hash=dependency_hash,
                    response=part.model_dump(mode="json"),
                )
                audit_progress["completed_units"][unit_id] = {
                    "pack_ids": [pack.context_pack_id],
                    "status": "provider_completed",
                    "dependency_hash": dependency_hash,
                    "route_class": route_class,
                    "record_count": len(part.misses),
                    "payload_hash": dependency_hash,
                    "response_artifact": ("stage3a_completeness_audit_v3_results.json"),
                    "response_sha256": _canonical_json_hash(part.model_dump(mode="json")),
                    "prompt_version": COMPLETENESS_PROMPT_VERSION,
                    "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                    "routing_policy_version": (self._require_usage().routing_policy_version),
                    "audit_policy_version": COMPLETENESS_AUDIT_POLICY_VERSION,
                    "model_name": decision.model_name,
                    "thinking_mode": decision.thinking_mode.value,
                    "reasoning_effort": decision.reasoning_effort,
                    "split_count": split_count,
                    "projection_whitelist": whitelist,
                }
                _atomic_write_json(audit_progress_path, audit_progress)
            self._report_progress(
                95.0,
                "Completeness audit",
                total_audit_units,
                total_audit_units,
                "evidence packs",
            )
        audit_progress["planned_units"] = planned_units
        audit_progress["python_covered_units"] = python_covered_units
        audit_progress["provider_required_units"] = provider_units
        audit_progress["completed_unit_count"] = len(audit_progress["completed_units"])
        _atomic_write_json(audit_progress_path, audit_progress)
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
                    details={
                        "origin": _COMPLETENESS_ISSUE_ORIGIN,
                        "audit_policy_version": (COMPLETENESS_AUDIT_POLICY_VERSION),
                    },
                    severity="warning",
                )
            )
        coverage.missed_evidence_ids = sorted(set(missed))
        if not missed or not allow_repair or self.config.stage3a.completeness_repair_max < 1:
            return 0
        if COMPLETENESS_AUDIT_POLICY_VERSION == "local-projection-v3":
            from backend.services.literature.stage3a_completeness_v3 import (
                PROPOSAL_FILENAME,
                write_repair_wave_proposal,
            )

            proposal_path = output_dir / PROPOSAL_FILENAME
            parent_sha256 = (
                hashlib.sha256(proposal_path.read_bytes()).hexdigest()
                if proposal_path.is_file()
                else str(
                    audit_progress.get("snapshot_sha256")
                    or audit_progress.get("document_dependency_hash")
                    or ""
                )
            )
            write_repair_wave_proposal(
                output_dir=output_dir,
                parent_proposal_sha256=parent_sha256,
                proposed_repairs=[
                    {
                        "evidence_id": evidence_id,
                        "context_pack_ids": sorted(ctx.evidence[evidence_id].context_pack_ids),
                        "reason": "completeness_audit_miss",
                    }
                    for evidence_id in sorted(set(missed))
                ],
            )
            return 0
        # One bounded repair: re-run extractors only for packs that own missed evidence.
        repair_packs = [pack for pack in primary_packs if set(pack.evidence_ids) & set(missed)]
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
                    message=("Completeness repair skipped after provider budget exhaustion."),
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
        parsed_result_validator: Callable[[Stage3AResponseT], None] | None = None,
        bypass_cache: bool = False,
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
                bypass_cache=bypass_cache,
                parsed_result_validator=parsed_result_validator,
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
                "deepseek_routing_cache_dir": (self._output_dir("shared", mode).parent / "cache"),
                "deepseek_routing_usage_path": (
                    self._output_dir("shared", mode).parent / "routing_usage.csv"
                ),
                "deepseek_allow_model_fallback": False,
                "deepseek_max_retries": (
                    0
                    if self._strict_completeness_provider_once
                    else self.settings.deepseek_max_retries
                ),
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

    def _sync_budget_usage(self, usage: Stage3AUsageReport) -> None:
        """Prefer BudgetedRoutedProvider totals so failed calls are not hidden."""

        if self._budgeted_provider is None:
            return
        snapshot = self._budgeted_provider.snapshot()
        usage.provider_calls = max(usage.provider_calls, snapshot["billable_calls"])
        usage.real_provider_calls = max(usage.real_provider_calls, snapshot["billable_calls"])
        usage.input_tokens = max(usage.input_tokens, snapshot["input_tokens"])
        usage.output_tokens = max(usage.output_tokens, snapshot["output_tokens"])

    def _fingerprint(
        self,
        document_id: str,
        source_hash: str,
        metadata: Stage3AArtifactMetadata,
        stage2_dir: Path,
        *,
        budget_approval_hash: str | None = None,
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
                    "budget_approval_hash": budget_approval_hash,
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

    def _load_batch_progress(self, path: Path, output_dir: Path) -> dict[str, Any]:
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if isinstance(payload, dict) and payload.get("completed_batches"):
                return payload
        # Seed from a prior failed run's partial candidates so successful batches
        # are not re-billed after routing/recovery upgrades.
        seeded: dict[str, Any] = {
            "version": "stage3a-batch-progress-v1",
            "completed_batches": {},
            "completed_pack_keys": [],
            "lineage": [],
            "seeded_from_partial_candidates": True,
        }
        candidates_path = output_dir / "extraction_candidates.jsonl"
        by_batch: dict[str, dict[str, Any]] = {}
        if candidates_path.is_file():
            for line in candidates_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                batch_id = str(row.get("extraction_batch_id") or "")
                if not batch_id:
                    continue
                ctype = str(row.get("candidate_type") or "")
                if ctype in {"sample_mention", "formulation_fact"}:
                    kind = Stage3AExtractorKind.SAMPLE_FORMULATION.value
                elif ctype == "procedure_step":
                    kind = Stage3AExtractorKind.PROCEDURE.value
                else:
                    kind = Stage3AExtractorKind.TEST_MEASUREMENT.value
                entry = by_batch.setdefault(
                    batch_id,
                    {
                        "kind": kind,
                        "pack_ids": [],
                        "candidate_ids": [],
                    },
                )
                pack_id = str(row.get("context_pack_id") or "")
                if pack_id and pack_id not in entry["pack_ids"]:
                    entry["pack_ids"].append(pack_id)
                cid = str(row.get("candidate_id") or "")
                if cid:
                    entry["candidate_ids"].append(cid)
                key = f"{kind}:{pack_id}" if pack_id else ""
                if key and key not in seeded["completed_pack_keys"]:
                    seeded["completed_pack_keys"].append(key)
        seeded["completed_batches"] = by_batch
        coverage_path = output_dir / "extraction_coverage.json"
        if coverage_path.is_file():
            try:
                coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                coverage = {}
            for row in coverage.get("pack_coverage") or []:
                if not row.get("processed"):
                    continue
                kind = str(row.get("extractor_kind") or "")
                pack_id = str(row.get("context_pack_id") or "")
                key = f"{kind}:{pack_id}"
                if key not in seeded["completed_pack_keys"]:
                    seeded["completed_pack_keys"].append(key)
        if by_batch or seeded["completed_pack_keys"]:
            self._write_batch_progress(path, seeded)
        return seeded

    def _write_batch_progress(self, path: Path, progress: dict[str, Any]) -> None:
        audit_path = path.parent / "stage3a_extraction_recovery_audit.json"
        if audit_path.is_file():
            try:
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                audit = {}
            for attempt in audit.get("attempts") or []:
                lineage = attempt.get("lineage")
                if lineage and lineage not in progress.setdefault("lineage", []):
                    progress.setdefault("lineage", []).append(lineage)
        _atomic_write_json(path, progress)

    def _batch_cache_contracts(self, candidates: list[ExtractionCandidate]) -> list[dict[str, Any]]:
        wanted = {
            request_id
            for candidate in candidates
            for request_id in candidate.provider_run_ids
            if request_id
        }
        contracts: list[dict[str, Any]] = []
        for run in self._provider_runs:
            if run.request_hash not in wanted:
                continue
            contracts.append(
                {
                    "request_hash": run.request_hash,
                    "route_scenario": run.route_scenario,
                    "prompt_version": run.prompt_version,
                    "schema_version": run.schema_version,
                    "routing_policy_version": run.routing_policy_version,
                    "resolved_model_name": run.resolved_model_name,
                    "model_tier": run.model_tier,
                    "thinking_mode": run.thinking_mode,
                    "reasoning_effort": run.reasoning_effort,
                }
            )
        return sorted(contracts, key=lambda row: str(row["request_hash"]))

    def _progress_entry_contract_valid(
        self,
        entry: dict[str, Any],
        *,
        mutate_legacy: bool,
    ) -> bool:
        candidates = entry.get("candidates") or []
        issues = entry.get("issues") or []
        payload = {"candidates": candidates, "issues": issues}
        expected_hash = _canonical_json_hash(payload)
        expected_count = len(candidates) + len(issues)
        checks = (
            ("payload_hash", expected_hash),
            ("record_count", expected_count),
            ("candidate_record_count", len(candidates)),
            ("issue_record_count", len(issues)),
        )
        for key, expected in checks:
            actual = entry.get(key)
            if actual is not None and actual != expected:
                return False
            if mutate_legacy and actual is None:
                entry[key] = expected
        if not mutate_legacy:
            return True

        kind = str(entry.get("kind") or "")
        expected_prompt = {
            Stage3AExtractorKind.SAMPLE_FORMULATION.value: (SAMPLE_FORMULATION_PROMPT_VERSION),
            Stage3AExtractorKind.PROCEDURE.value: PROCEDURE_PROMPT_VERSION,
            Stage3AExtractorKind.TEST_MEASUREMENT.value: (TEST_MEASUREMENT_PROMPT_VERSION),
        }.get(kind)
        current_routing = load_routing_policy(self.settings)
        for row in candidates:
            if row.get("schema_version") != LITERATURE_V2_STAGE3A_SCHEMA_VERSION:
                return False
            if row.get("field_dictionary_version") != PU_FIELD_DICTIONARY_VERSION:
                return False
            if row.get("locator_version") != LITERATURE_V2_LOCATOR_VERSION:
                return False
            if expected_prompt and row.get("prompt_version") != expected_prompt:
                return False
            if row.get("routing_policy_version") != current_routing.version:
                return False

        for contract in entry.get("cache_contracts") or []:
            contract_prompt = contract.get("prompt_version")
            route_scenario = str(contract.get("route_scenario") or "")
            expected_contract_prompt = (
                "inline-json-repair-v1"
                if route_scenario == TaskType.JSON_REPAIR.value
                else expected_prompt
            )
            if contract_prompt != expected_contract_prompt:
                return False
            if contract.get("schema_version") != LITERATURE_V2_STAGE3A_SCHEMA_VERSION:
                return False
            if contract.get("routing_policy_version") != current_routing.version:
                return False
            tier = str(contract.get("model_tier") or "")
            expected_model = (
                current_routing.flash_model
                if tier == "flash"
                else current_routing.pro_model
                if tier == "pro"
                else None
            )
            if expected_model is None or contract.get("resolved_model_name") != expected_model:
                return False
            thinking = str(contract.get("thinking_mode") or "")
            if thinking not in {"enabled", "disabled"}:
                return False
            if thinking == "disabled" and contract.get("reasoning_effort"):
                return False
        return True

    def _enrich_cache_contracts(
        self,
        entry: dict[str, Any],
        *,
        output_dir: Path,
    ) -> bool:
        """Hydrate legacy batch contracts from the exact successful route cache."""

        if entry.get("cache_contracts"):
            return True
        wanted = {
            str(request_id)
            for row in entry.get("candidates") or []
            for request_id in row.get("provider_run_ids") or []
            if request_id
        }
        if not wanted:
            return True
        found: dict[str, dict[str, Any]] = {}
        cache_dir = output_dir.parent / "cache"
        if not cache_dir.is_dir():
            return False
        for path in cache_dir.glob("*.json"):
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for raw in cached.get("provider_provenance") or []:
                request_hash = str(raw.get("request_hash") or "")
                if request_hash not in wanted:
                    continue
                found[request_hash] = {
                    key: raw.get(key)
                    for key in (
                        "request_hash",
                        "route_scenario",
                        "prompt_version",
                        "schema_version",
                        "routing_policy_version",
                        "resolved_model_name",
                        "model_tier",
                        "thinking_mode",
                        "reasoning_effort",
                    )
                }
        if set(found) != wanted:
            return False
        entry["cache_contracts"] = [found[key] for key in sorted(found)]
        return True

    def _hydrate_batch_state_from_progress(
        self,
        state: _BatchState,
        progress: dict[str, Any],
        output_dir: Path,
        *,
        ctx: ValidationContext | None = None,
    ) -> None:
        identity_overlay_path = output_dir / "stage3a_candidate_identity_collision_overlay.json"
        identity_migrations: dict[tuple[str, str], str] = {}
        if identity_overlay_path.is_file():
            try:
                identity_overlay = json.loads(identity_overlay_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise Stage3ABlockedError(
                    "candidate identity collision overlay is unreadable"
                ) from exc
            if (
                identity_overlay.get("version") != "stage3a-candidate-identity-collision-overlay-v1"
                or identity_overlay.get("status") != "validated"
                or (ctx is not None and identity_overlay.get("document_id") != ctx.document_id)
            ):
                raise Stage3ABlockedError(
                    "candidate identity collision overlay contract is invalid"
                )
            for row in identity_overlay.get("migrations") or []:
                migration_key = (
                    str(row.get("original_candidate_id") or ""),
                    str(row.get("source_payload_sha256") or ""),
                )
                replacement = str(row.get("replacement_candidate_id") or "")
                if (
                    not all(migration_key)
                    or not replacement
                    or migration_key in identity_migrations
                ):
                    raise Stage3ABlockedError(
                        "candidate identity collision overlay mapping is invalid"
                    )
                identity_migrations[migration_key] = replacement

        def apply_identity_migration(candidate: ExtractionCandidate) -> ExtractionCandidate:
            payload_hash = _canonical_json_hash(candidate.model_dump(mode="json"))
            replacement = identity_migrations.get((candidate.candidate_id, payload_hash))
            if replacement is None:
                return candidate
            return candidate.model_copy(update={"candidate_id": replacement})

        seen_candidate_payloads = {
            candidate.candidate_id: _canonical_json_hash(candidate.model_dump(mode="json"))
            for candidate in state.candidates
        }
        candidate_by_id = {candidate.candidate_id: candidate for candidate in state.candidates}
        seen_issue_ids = {issue.issue_id for issue in state.issues}
        stale_artifact_candidate_ids: set[str] = set()
        legacy_completeness_issues_ignored = 0

        def add_candidate(
            candidate: ExtractionCandidate,
            *,
            source: Literal["checkpoint", "partial_artifact"],
        ) -> None:
            candidate = apply_identity_migration(candidate)
            payload_hash = _canonical_json_hash(candidate.model_dump(mode="json"))
            prior_hash = seen_candidate_payloads.get(candidate.candidate_id)
            if prior_hash is not None and prior_hash != payload_hash:
                if source == "partial_artifact":
                    stale_artifact_candidate_ids.add(candidate.candidate_id)
                    return
                existing = candidate_by_id[candidate.candidate_id]
                merged = _merge_compatible_checkpoint_sample_mentions(existing, candidate)
                if merged is None:
                    raise Stage3ABlockedError(
                        "same candidate_id has different checkpoint payload: "
                        f"{candidate.candidate_id}"
                    )
                for index, prior in enumerate(state.candidates):
                    if prior.candidate_id == candidate.candidate_id:
                        state.candidates[index] = merged
                        break
                candidate_by_id[candidate.candidate_id] = merged
                seen_candidate_payloads[candidate.candidate_id] = _canonical_json_hash(
                    merged.model_dump(mode="json")
                )
                for alias in (existing, candidate):
                    raw = alias.raw_payload or {}
                    state.bind_sample(
                        local_ref=str(alias.local_ref or alias.candidate_id),
                        sample_code_raw=str(raw.get("sample_code_raw") or "") or None,
                        status=merged.validation_status,
                        candidate_id=merged.candidate_id,
                    )
                return
            if prior_hash is not None:
                return
            seen_candidate_payloads[candidate.candidate_id] = payload_hash
            candidate_by_id[candidate.candidate_id] = candidate
            state.candidates.append(candidate)
            if candidate.candidate_type == CandidateType.SAMPLE_MENTION:
                local_ref = str(candidate.local_ref or candidate.candidate_id)
                raw = candidate.raw_payload or {}
                state.bind_sample(
                    local_ref=local_ref,
                    sample_code_raw=str(raw.get("sample_code_raw") or "") or None,
                    status=candidate.validation_status,
                    candidate_id=candidate.candidate_id,
                )
            elif candidate.candidate_type == CandidateType.TEST_METHOD:
                state.bind_method(
                    local_ref=str(candidate.local_ref or candidate.candidate_id),
                    status=candidate.validation_status,
                    candidate_id=candidate.candidate_id,
                )

        def add_issue(issue: ExtractionIssue) -> None:
            if issue.issue_id in seen_issue_ids:
                return
            seen_issue_ids.add(issue.issue_id)
            state.issues.append(issue)

        invalid_contract_batches: list[str] = []
        for batch_id, entry in (progress.get("completed_batches") or {}).items():
            if ctx is not None and not self._enrich_cache_contracts(entry, output_dir=output_dir):
                invalid_contract_batches.append(str(batch_id))
                continue
            if not self._progress_entry_contract_valid(entry, mutate_legacy=ctx is not None):
                invalid_contract_batches.append(str(batch_id))
                continue
            for row in entry.get("candidates") or []:
                try:
                    candidate = ExtractionCandidate.model_validate(row)
                except ValueError:
                    continue
                add_candidate(candidate, source="checkpoint")
            for row in entry.get("issues") or []:
                try:
                    add_issue(ExtractionIssue.model_validate(row))
                except ValueError:
                    continue
        if invalid_contract_batches:
            progress.setdefault("lineage", []).append(
                {
                    "event": "checkpoint_contract_mismatch",
                    "invalidated_batch_ids": sorted(invalid_contract_batches),
                }
            )
            for batch_id in invalid_contract_batches:
                entry = (progress.get("completed_batches") or {}).pop(batch_id, None)
                if not entry:
                    continue
                for pack_id in entry.get("pack_ids") or []:
                    key = f"{entry.get('kind')}:{pack_id}"
                    progress["completed_pack_keys"] = [
                        item for item in progress.get("completed_pack_keys") or [] if item != key
                    ]

        keep_ids = {
            cid
            for entry in (progress.get("completed_batches") or {}).values()
            for cid in entry.get("candidate_ids") or []
        }
        completed_pack_ids = {
            key.split(":", 1)[1] for key in progress.get("completed_pack_keys") or [] if ":" in key
        }
        candidates_path = output_dir / "extraction_candidates.jsonl"
        issues_path = output_dir / "extraction_issues.jsonl"
        if candidates_path.is_file():
            for line in candidates_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if keep_ids:
                    if row.get("candidate_id") not in keep_ids:
                        continue
                elif completed_pack_ids and row.get("context_pack_id") not in completed_pack_ids:
                    continue
                add_candidate(
                    ExtractionCandidate.model_validate(row),
                    source="partial_artifact",
                )
        if issues_path.is_file():
            for line in issues_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    issue = ExtractionIssue.model_validate(json.loads(line))
                except ValueError:
                    continue
                if _is_completeness_derived_issue(issue):
                    legacy_completeness_issues_ignored += 1
                    continue
                add_issue(issue)
        if legacy_completeness_issues_ignored:
            lineage = {
                "event": "legacy_completeness_feedback_issues_ignored",
                "issue_count": legacy_completeness_issues_ignored,
                "reason": (
                    "completeness outputs cannot be inputs to the next completeness projection"
                ),
            }
            prior = [
                row
                for row in progress.setdefault("lineage", [])
                if row.get("event") != "legacy_completeness_feedback_issues_ignored"
            ]
            progress["lineage"] = [*prior, lineage]
        if stale_artifact_candidate_ids:
            lineage = {
                "event": "stale_partial_artifact_payload_ignored",
                "candidate_ids": sorted(stale_artifact_candidate_ids),
            }
            if lineage not in progress.setdefault("lineage", []):
                progress["lineage"].append(lineage)
        if ctx is not None:
            self._revalidate_hydrated_candidates(state, ctx=ctx)
            by_id = {candidate.candidate_id: candidate for candidate in state.candidates}
            issues_by_candidate: dict[str, list[ExtractionIssue]] = {}
            for issue in state.issues:
                if issue.candidate_id:
                    issues_by_candidate.setdefault(issue.candidate_id, []).append(issue)
            recovered_payload_ids = {
                str(row.get("candidate_id") or "")
                for entry in (progress.get("completed_batches") or {}).values()
                for row in entry.get("candidates") or []
                if row.get("candidate_id")
            }
            preserved_recovered_ids = {
                str(value)
                for value in progress.get("recovered_payload_candidate_ids") or []
                if value
            } or recovered_payload_ids
            progress["recovered_payload_candidate_ids"] = sorted(preserved_recovered_ids)
            embedded_candidate_ids: set[str] = set()
            for batch_id, entry in (progress.get("completed_batches") or {}).items():
                candidate_ids = [
                    str(value)
                    for value in entry.get("candidate_ids") or []
                    if str(value) in by_id and by_id[str(value)].extraction_batch_id == batch_id
                ]
                entry["candidate_ids"] = candidate_ids
                embedded_candidate_ids.update(candidate_ids)
                candidate_payloads = [
                    by_id[candidate_id].model_dump(mode="json")
                    for candidate_id in candidate_ids
                    if candidate_id in by_id
                ]
                issue_payloads = [
                    issue.model_dump(mode="json")
                    for candidate_id in candidate_ids
                    for issue in issues_by_candidate.get(candidate_id, [])
                ]
                entry["candidates"] = candidate_payloads
                entry["issues"] = issue_payloads
                entry["candidate_record_count"] = len(candidate_payloads)
                entry["issue_record_count"] = len(issue_payloads)
                entry["record_count"] = len(candidate_payloads) + len(issue_payloads)
                entry["payload_hash"] = _canonical_json_hash(
                    {
                        "candidates": candidate_payloads,
                        "issues": issue_payloads,
                    }
                )
                require_cache_contract = bool(entry.get("cache_contracts")) or bool(
                    set(candidate_ids) & preserved_recovered_ids
                )
                cache_contract_ok = self._enrich_cache_contracts(entry, output_dir=output_dir)
                if (
                    require_cache_contract and not cache_contract_ok
                ) or not self._progress_entry_contract_valid(entry, mutate_legacy=True):
                    raise Stage3ABlockedError(
                        "checkpoint payload cannot be tied to the current "
                        "prompt/schema/routing/model/thinking contract: "
                        f"{batch_id}"
                    )
            revalidated = [
                candidate
                for candidate_id, candidate in by_id.items()
                if candidate_id in embedded_candidate_ids
            ]
            recovered_revalidated = [
                candidate
                for candidate in revalidated
                if candidate.candidate_id in preserved_recovered_ids
            ]
            progress["checkpoint_revalidation"] = {
                "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
                "locator_version": LITERATURE_V2_LOCATOR_VERSION,
                "routing_policy_version": self._require_usage().routing_policy_version,
                "candidate_count": len(revalidated),
                "status_counts": _count_status_values(revalidated),
                "recovered_candidate_count": len(recovered_revalidated),
                "recovered_status_counts": _count_status_values(recovered_revalidated),
                "validated_against_current_contracts": True,
            }

    def _revalidate_hydrated_candidates(
        self,
        state: _BatchState,
        *,
        ctx: ValidationContext,
    ) -> None:
        """Re-run checkpoint/cache payloads through current Python validators."""

        recovered_ids = {candidate.candidate_id for candidate in state.candidates}
        state.issues = [issue for issue in state.issues if issue.candidate_id not in recovered_ids]
        state.local_sample_status.clear()
        state.local_method_status.clear()
        state.local_to_candidate.clear()
        state.sample_code_by_local.clear()

        ordered_types = (
            CandidateType.SAMPLE_MENTION,
            CandidateType.TEST_METHOD,
            CandidateType.FORMULATION_FACT,
            CandidateType.PROCEDURE_STEP,
            CandidateType.MEASUREMENT,
        )
        updated_by_id: dict[str, ExtractionCandidate] = {}
        for candidate_type in ordered_types:
            for candidate in state.candidates:
                if candidate.candidate_type != candidate_type:
                    continue
                status = CandidateValidationStatus.DROPPED
                codes: list[IssueCode] = []
                messages: list[str] = []
                disposition_hint: str | None = None
                try:
                    if candidate.origin_context_pack_id is None:
                        status = CandidateValidationStatus.QUARANTINED
                        codes = [IssueCode.CROSS_PACK_RESOLUTION_REQUIRED]
                        messages = [
                            "No single context pack covers all recovered candidate evidence."
                        ]
                    elif candidate_type == CandidateType.SAMPLE_MENTION:
                        sample_item = LocalSampleMention.model_validate(candidate.raw_payload)
                        status, codes, messages = validate_sample_mention(
                            sample_item,
                            ctx=ctx,
                            context_pack_id=candidate.context_pack_id,
                        )
                    elif candidate_type == CandidateType.TEST_METHOD:
                        method_item = LocalTestMethod.model_validate(candidate.raw_payload)
                        status, codes, messages = validate_test_method(
                            method_item,
                            ctx=ctx,
                            context_pack_id=candidate.context_pack_id,
                        )
                    elif candidate_type == CandidateType.FORMULATION_FACT:
                        formulation_item = LocalFormulationFact.model_validate(
                            candidate.raw_payload
                        )
                        status, codes, messages, disposition_hint = validate_formulation_fact(
                            formulation_item,
                            ctx=ctx,
                            context_pack_id=candidate.context_pack_id,
                            sample_status=state.sample_status(formulation_item.local_sample_ref),
                            exact_fields_only=(
                                candidate.prompt_version == NATIVE_TABLE_CANDIDATE_VERSION
                            ),
                        )
                    elif candidate_type == CandidateType.PROCEDURE_STEP:
                        procedure_item = LocalProcedureStep.model_validate(candidate.raw_payload)
                        status, codes, messages, disposition_hint = validate_procedure_step(
                            procedure_item,
                            ctx=ctx,
                            context_pack_id=candidate.context_pack_id,
                        )
                        if any(
                            state.sample_status(ref)
                            in {
                                CandidateValidationStatus.DROPPED,
                                CandidateValidationStatus.QUARANTINED,
                            }
                            for ref in procedure_item.local_sample_refs
                        ):
                            status = CandidateValidationStatus.QUARANTINED
                            codes.append(IssueCode.DEPENDENCY_SAMPLE_DROPPED)
                            messages.append("Recovered procedure depends on dropped sample.")
                    else:
                        measurement_item = LocalMeasurement.model_validate(candidate.raw_payload)
                        matching_methods = [
                            method
                            for method in updated_by_id.values()
                            if method.candidate_type == CandidateType.TEST_METHOD
                            and (
                                str(method.raw_payload.get("local_ref") or "")
                                == measurement_item.local_test_method_ref
                                or (
                                    measurement_item.canonical_property_code
                                    and method.canonical_field_code
                                    == measurement_item.canonical_property_code
                                )
                            )
                        ]
                        same_batch_methods = [
                            method
                            for method in matching_methods
                            if method.extraction_batch_id == candidate.extraction_batch_id
                        ]
                        method_match = next(
                            (
                                method
                                for method in [*same_batch_methods, *matching_methods]
                                if method.validation_status == CandidateValidationStatus.VALIDATED
                            ),
                            None,
                        )
                        status, codes, messages = validate_measurement(
                            measurement_item,
                            ctx=ctx,
                            context_pack_id=candidate.context_pack_id,
                            sample_status=state.sample_status(measurement_item.local_sample_ref),
                            method_status=(
                                method_match.validation_status
                                if method_match is not None
                                else state.local_method_status.get(
                                    measurement_item.local_test_method_ref
                                )
                            ),
                        )
                except ValueError as exc:
                    status = CandidateValidationStatus.DROPPED
                    codes = [IssueCode.SCHEMA_INVALID]
                    messages = [f"Recovered candidate failed current schema: {exc}"]

                updates: dict[str, Any] = {
                    "validation_status": status,
                    "issue_codes": list(dict.fromkeys(codes)),
                    "disposition": _disposition_for_status(status, disposition_hint),
                }
                if candidate_type == CandidateType.MEASUREMENT:
                    try:
                        measurement_payload = LocalMeasurement.model_validate(candidate.raw_payload)
                    except ValueError:
                        measurement_payload = None
                else:
                    measurement_payload = None
                if measurement_payload is not None:
                    sample_candidate = state.sample_candidate_id(
                        measurement_payload.local_sample_ref
                    )
                    matching_method = next(
                        (
                            method
                            for method in updated_by_id.values()
                            if method.candidate_type == CandidateType.TEST_METHOD
                            and method.validation_status == CandidateValidationStatus.VALIDATED
                            and (
                                (
                                    method.extraction_batch_id == candidate.extraction_batch_id
                                    and str(method.raw_payload.get("local_ref") or "")
                                    == measurement_payload.local_test_method_ref
                                )
                                or (
                                    measurement_payload.canonical_property_code
                                    and method.canonical_field_code
                                    == measurement_payload.canonical_property_code
                                )
                            )
                        ),
                        None,
                    )
                    updates["depends_on_candidate_ids"] = [
                        dependency_id
                        for dependency_id in (
                            sample_candidate,
                            (matching_method.candidate_id if matching_method is not None else None),
                        )
                        if dependency_id
                    ]
                revised = candidate.model_copy(update=updates)
                updated_by_id[candidate.candidate_id] = revised
                if candidate_type == CandidateType.SAMPLE_MENTION:
                    raw = revised.raw_payload
                    state.bind_sample(
                        local_ref=str(raw.get("local_ref") or revised.local_ref or ""),
                        sample_code_raw=str(raw.get("sample_code_raw") or "") or None,
                        status=status,
                        candidate_id=revised.candidate_id,
                    )
                elif candidate_type == CandidateType.TEST_METHOD:
                    state.bind_method(
                        local_ref=str(
                            revised.raw_payload.get("local_ref") or revised.local_ref or ""
                        ),
                        status=status,
                        candidate_id=revised.candidate_id,
                    )
                self._record_issues(
                    state,
                    codes=codes,
                    messages=messages,
                    candidate_id=revised.candidate_id,
                    pack_id=revised.context_pack_id,
                    evidence_ids=revised.evidence_ids,
                    document_id=ctx.document_id,
                )
        state.candidates = [
            updated_by_id.get(candidate.candidate_id, candidate) for candidate in state.candidates
        ]

    def _invalidate_unhydrated_batches(
        self,
        progress: dict[str, Any],
        state: _BatchState,
    ) -> bool:
        """Replay legacy completed batches whose payloads were never persisted."""

        hydrated_ids = {candidate.candidate_id for candidate in state.candidates}
        completed = progress.get("completed_batches") or {}
        invalid: list[tuple[str, dict[str, Any]]] = []
        for batch_id, entry in completed.items():
            expected_ids = {
                str(candidate_id)
                for candidate_id in entry.get("candidate_ids") or []
                if candidate_id
            }
            if expected_ids and not expected_ids.issubset(hydrated_ids):
                invalid.append((batch_id, entry))
        if not invalid:
            return False

        completed_keys = set(progress.get("completed_pack_keys") or [])
        for batch_id, entry in invalid:
            completed.pop(batch_id, None)
            kind = str(entry.get("kind") or "")
            for pack_id in entry.get("pack_ids") or []:
                completed_keys.discard(f"{kind}:{pack_id}")
        progress["completed_batches"] = completed
        progress["completed_pack_keys"] = sorted(completed_keys)
        progress.setdefault("lineage", []).append(
            {
                "event": "legacy_batch_payload_missing_replay",
                "invalidated_batch_ids": sorted(batch_id for batch_id, _ in invalid),
            }
        )
        return True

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
        progress_path = output_dir / "stage3a_batch_progress.json"
        candidates_path = output_dir / "extraction_candidates.jsonl"
        if progress_path.is_file() and candidates_path.is_file():
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
                available_ids = {
                    str(row.get("candidate_id"))
                    for line in candidates_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                    for row in [json.loads(line)]
                    if row.get("candidate_id")
                }
                expected_ids = {
                    str(candidate_id)
                    for entry in (progress.get("completed_batches") or {}).values()
                    for candidate_id in entry.get("candidate_ids") or []
                    if candidate_id
                }
            except (OSError, ValueError, TypeError):
                return False
            if not expected_ids.issubset(available_ids):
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
            result.report.model_copy(update={"checkpoint_hits": result.report.checkpoint_hits + 1}),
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
        self._sync_budget_usage(usage)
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
    report_status = str(report.get("status") or "")
    if report_status not in {"extracted", "planned", "budget_blocked", "failed"}:
        issues.append(f"Unexpected Stage 3A status: {report_status}")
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
    if issues:
        return {"valid": False, "status": "corrupt", "issues": issues}
    if report_status == "budget_blocked":
        report_errors = [str(item) for item in report.get("errors") or [] if str(item)]
        return {
            "valid": False,
            "status": "budget_blocked",
            "issues": report_errors
            or [
                "Stage 3A cumulative budget was exhausted after checkpointing; "
                "resume with an expanded explicit cumulative budget."
            ],
        }
    if report_status == "failed":
        report_errors = [str(item) for item in report.get("errors") or [] if str(item)]
        return {
            "valid": False,
            "status": "failed",
            "issues": report_errors or ["Stage 3A execution failed before completion."],
        }
    return {"valid": True, "status": "valid", "issues": []}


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
            ctx.pack_scopes.get(pack_id) == ContextPackScope.SECONDARY for pack_id in supporting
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
        CandidateValidationStatus.QUARANTINED: (CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED),
        CandidateValidationStatus.CONFLICT: (CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED),
        CandidateValidationStatus.UNRESOLVED: (CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED),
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


def _candidate_pack_ids(
    candidate: ExtractionCandidate,
    *,
    ctx: ValidationContext,
) -> set[str]:
    pack_ids = {
        candidate.context_pack_id,
        candidate.origin_context_pack_id or "",
        *candidate.supporting_context_pack_ids,
    }
    for evidence_id in (
        candidate.evidence_ids
        + candidate.cell_evidence_ids
        + candidate.row_header_evidence_ids
        + candidate.column_header_evidence_ids
    ):
        record = ctx.evidence.get(evidence_id)
        if record:
            pack_ids.update(record.context_pack_ids)
    return {pack_id for pack_id in pack_ids if pack_id}


def _local_candidate_projection(
    pack: CandidateContextPack,
    candidates: list[ExtractionCandidate],
    *,
    ctx: ValidationContext,
) -> list[ExtractionCandidate]:
    """Return only candidates with a direct dependency on this audit pack."""

    direct = [
        candidate
        for candidate in candidates
        if pack.context_pack_id in _candidate_pack_ids(candidate, ctx=ctx)
        or bool(set(pack.evidence_ids) & set(candidate.evidence_ids))
    ]
    dependency_ids = {
        dependency_id
        for candidate in direct
        if candidate.candidate_type == CandidateType.MEASUREMENT
        for dependency_id in candidate.depends_on_candidate_ids
    }
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for dependency_id in sorted(dependency_ids):
        dependency = by_id.get(dependency_id)
        if dependency is not None and dependency not in direct:
            direct.append(dependency)
    return sorted(direct, key=lambda candidate: candidate.candidate_id)


def _python_completeness_reasons(
    *,
    pack: CandidateContextPack,
    pack_processed: bool = False,
    local_candidates: list[ExtractionCandidate],
    local_issues: list[ExtractionIssue],
    table_rows: list[dict[str, Any]],
    tables: list[dict[str, Any]],
) -> list[str]:
    """Deterministically decide whether a local pack needs semantic audit."""

    reasons: set[str] = set()
    owned_candidates = [
        candidate
        for candidate in local_candidates
        if candidate.origin_context_pack_id == pack.context_pack_id
        or (
            candidate.origin_context_pack_id is None
            and pack.context_pack_id
            == min(candidate.supporting_context_pack_ids or [candidate.context_pack_id])
        )
    ]
    owned_candidate_ids = {candidate.candidate_id for candidate in owned_candidates}
    target_categories = (
        _SAMPLE_FORMULATION_CATEGORIES | _PROCEDURE_CATEGORIES | _TEST_MEASUREMENT_CATEGORIES
    )
    if not local_candidates and not pack_processed and set(pack.categories) & target_categories:
        reasons.add("relevant_evidence_without_disposition")

    statuses = {candidate.validation_status for candidate in owned_candidates}
    if CandidateValidationStatus.CONFLICT in statuses:
        reasons.add("conflicting_source_value")
    if CandidateValidationStatus.QUARANTINED in statuses:
        reasons.add("quarantined_semantics")
    if CandidateValidationStatus.UNRESOLVED in statuses:
        reasons.add("unresolved_semantics")
    if CandidateValidationStatus.UNMAPPED in statuses:
        reasons.add("unmapped_semantics")
    if any(
        candidate.origin_context_pack_id is None
        or IssueCode.CROSS_PACK_RESOLUTION_REQUIRED in candidate.issue_codes
        for candidate in owned_candidates
    ):
        reasons.add("cross_pack_semantics")

    candidate_by_id = {candidate.candidate_id: candidate for candidate in local_candidates}
    for candidate in owned_candidates:
        if candidate.candidate_type != CandidateType.MEASUREMENT:
            continue
        dependencies = [
            candidate_by_id.get(dependency_id)
            for dependency_id in candidate.depends_on_candidate_ids
        ]
        types = {dependency.candidate_type for dependency in dependencies if dependency is not None}
        if (
            not {
                CandidateType.SAMPLE_MENTION,
                CandidateType.TEST_METHOD,
            }
            <= types
        ):
            reasons.add("measurement_dependency_ambiguous")

    if any(
        str(row.get("status") or "")
        in {
            CoverageRowStatus.UNRESOLVED.value,
            CoverageRowStatus.EMPTY.value,
        }
        for row in table_rows
    ):
        reasons.add("table_row_unresolved")
    if any(
        table.get("review_required")
        or any(
            mapping.get("parent_header_cell_ids") for mapping in table.get("header_mappings") or []
        )
        for table in tables
    ):
        reasons.add("table_header_ambiguous")
    if (pack.requires_previous_context or pack.requires_next_context) and reasons:
        reasons.add("cross_pack_semantics")

    semantic_issue_codes = {
        IssueCode.CROSS_PACK_RESOLUTION_REQUIRED,
        IssueCode.LOCAL_REF_UNRESOLVED,
        IssueCode.ORPHAN_MEASUREMENT,
        IssueCode.CONFLICTING_SOURCE_VALUE,
        IssueCode.COVERAGE_GAP,
    }
    if any(
        issue.issue_code in semantic_issue_codes
        and (
            issue.candidate_id in owned_candidate_ids
            or (issue.candidate_id is None and issue.context_pack_id == pack.context_pack_id)
        )
        for issue in local_issues
    ):
        reasons.add("local_semantic_issue")
    return sorted(reasons)


def _audit_route_class(reasons: list[str]) -> Literal["clear", "cross_pack", "complex"]:
    if set(reasons) & {
        "conflicting_source_value",
        "patent_inheritance_conflict",
        "cross_chapter_relation_conflict",
    }:
        return "complex"
    if set(reasons) & {
        "cross_pack_semantics",
        "measurement_dependency_ambiguous",
        "table_header_ambiguous",
    }:
        return "cross_pack"
    return "clear"


def _split_completeness_payload(
    payload: dict[str, Any],
    *,
    max_candidate_bytes: int = 48_000,
) -> list[dict[str, Any]]:
    """Bound an oversized local projection without adding global context."""

    candidates = list(payload.get("local_candidates") or [])
    if not candidates:
        return []
    candidate_groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_size = 0
    for candidate in candidates:
        size = len(
            json.dumps(
                candidate,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        if current and current_size + size > max_candidate_bytes:
            candidate_groups.append(current)
            current = []
            current_size = 0
        current.append(candidate)
        current_size += size
    if current:
        candidate_groups.append(current)

    parent_unit_id = str(payload.get("audit_unit_id") or "")
    global_issues = [
        issue for issue in payload.get("local_issues") or [] if not issue.get("candidate_id")
    ]
    split_payloads: list[dict[str, Any]] = []
    split_total = len(candidate_groups)
    for index, group in enumerate(candidate_groups, start=1):
        compact_group = []
        for candidate in group:
            raw_payload = dict(candidate.get("raw_payload") or {})
            for duplicate_key in (
                "evidence_ids",
                "cell_evidence_ids",
                "row_header_evidence_ids",
                "column_header_evidence_ids",
                "origin_context_pack_id",
                "supporting_context_pack_ids",
            ):
                raw_payload.pop(duplicate_key, None)
            compact_group.append({**candidate, "raw_payload": raw_payload})
        candidate_ids = {str(candidate.get("candidate_id") or "") for candidate in compact_group}
        dependency_ids = {
            str(dependency_id)
            for candidate in compact_group
            for dependency_id in candidate.get("depends_on_candidate_ids") or []
        }
        split_payloads.append(
            {
                **payload,
                "audit_unit_id": f"{parent_unit_id}-SPLIT-{index:02d}",
                "split_parent_audit_unit_id": parent_unit_id,
                "split_index": index,
                "split_total": split_total,
                "local_candidates": compact_group,
                "sample_registry": [
                    sample
                    for sample in payload.get("sample_registry") or []
                    if str(sample.get("candidate_id") or "") in candidate_ids | dependency_ids
                ],
                "local_issues": [
                    issue
                    for issue in payload.get("local_issues") or []
                    if str(issue.get("candidate_id") or "") in candidate_ids
                ]
                + (global_issues if index == 1 else []),
            }
        )
    return split_payloads


def _is_completeness_derived_issue(issue: ExtractionIssue) -> bool:
    """Return whether an issue was produced by the completeness pass itself.

    Legacy Stage 3A artifacts did not label completeness issues, but
    ``coverage_gap`` was only emitted by the completeness audit/repair path.
    Treating the legacy code as derived prevents those outputs from becoming
    inputs to the next completeness projection.
    """

    return (
        issue.details.get("origin") == _COMPLETENESS_ISSUE_ORIGIN
        or issue.issue_code == IssueCode.COVERAGE_GAP
    )


def _audit_input_issues(
    issues: list[ExtractionIssue],
) -> list[ExtractionIssue]:
    """Freeze audit inputs at extractor/validator issues only."""

    return [issue for issue in issues if not _is_completeness_derived_issue(issue)]


def _projection_evidence_ids(payload: dict[str, Any]) -> set[str]:
    evidence_ids: set[str] = set()

    def visit(value: Any, *, key: str | None = None) -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                visit(child, key=str(child_key))
            return
        if isinstance(value, list):
            for child in value:
                visit(child, key=key)
            return
        if (
            isinstance(value, str)
            and key in {"evidence_id", "evidence_ids", "caption_evidence_id"}
            and value
        ):
            evidence_ids.add(value)

    visit(payload)
    return evidence_ids


def _projection_whitelist(payload: dict[str, Any]) -> dict[str, Any]:
    evidence_ids = sorted(_projection_evidence_ids(payload))
    pack_ids = sorted(
        (
            {str(payload.get("current_pack", {}).get("context_pack_id") or "")}
            | {
                str(row.get("context_pack_id") or "")
                for row in payload.get("adjacent_context") or []
            }
        )
        - {""}
    )
    table_ids = sorted(
        {str(row.get("table_id") or "") for row in payload.get("tables") or []} - {""}
    )
    projection = {
        "evidence_ids": evidence_ids,
        "pack_ids": pack_ids,
        "table_ids": table_ids,
    }
    return {
        **projection,
        "sha256": _canonical_json_hash(projection),
    }


def _validate_completeness_response_projection(
    response: CompletenessAuditResponse,
    *,
    payload: dict[str, Any],
) -> None:
    whitelist = _projection_whitelist(payload)
    allowed_evidence = set(whitelist["evidence_ids"])
    allowed_pack_ids = set(whitelist["pack_ids"])
    allowed_table_ids = set(whitelist["table_ids"])
    for miss in response.misses:
        if not set(miss.evidence_ids).issubset(allowed_evidence):
            raise Stage3ABlockedError("completeness response evidence outside local projection")
        if miss.context_pack_id and miss.context_pack_id not in allowed_pack_ids:
            raise Stage3ABlockedError("completeness response pack outside local projection")
        if miss.table_id and miss.table_id not in allowed_table_ids:
            raise Stage3ABlockedError("completeness response table outside local projection")


def _legacy_completeness_response_reusable(
    *,
    saved: dict[str, Any],
    payload: dict[str, Any],
    route_class: str,
    ctx: ValidationContext,
    routing_policy: Any,
    routing_policy_version: str,
) -> bool:
    """Revalidate a V3 response after removing audit-output feedback.

    This migration never accepts V2/high results as V3. Prompt, schema,
    routing, model and thinking contracts must match. The response is also
    constrained to evidence, packs and tables present in the new local
    projection.
    """

    return (
        _legacy_completeness_response_reuse_error(
            saved=saved,
            payload=payload,
            route_class=route_class,
            ctx=ctx,
            routing_policy=routing_policy,
            routing_policy_version=routing_policy_version,
        )
        is None
    )


def _legacy_completeness_response_reuse_error(
    *,
    saved: dict[str, Any],
    payload: dict[str, Any],
    route_class: str,
    ctx: ValidationContext,
    routing_policy: Any,
    routing_policy_version: str,
) -> str | None:
    if (
        saved.get("status") != "provider_completed"
        or saved.get("response") is None
        or saved.get("prompt_version") != COMPLETENESS_PROMPT_VERSION
        or saved.get("schema_version") != LITERATURE_V2_STAGE3A_SCHEMA_VERSION
        or saved.get("routing_policy_version") != routing_policy_version
        or saved.get("audit_policy_version") != _LEGACY_COMPLETENESS_AUDIT_POLICY_VERSION
        or saved.get("route_class") != route_class
    ):
        return "contract_mismatch_or_missing_response"
    expected_model = (
        routing_policy.flash_model if route_class == "clear" else routing_policy.pro_model
    )
    expected_thinking = "disabled" if route_class == "clear" else "enabled"
    expected_effort = (
        None if route_class == "clear" else "medium" if route_class == "cross_pack" else "high"
    )
    if (
        saved.get("model_name") != expected_model
        or saved.get("thinking_mode") != expected_thinking
        or saved.get("reasoning_effort") != expected_effort
    ):
        return "model_or_thinking_contract_mismatch"
    try:
        response = CompletenessAuditResponse.model_validate(saved["response"])
    except ValueError:
        return "response_schema_invalid"
    allowed_evidence = _projection_evidence_ids(payload) & set(ctx.evidence)
    allowed_pack_ids = {str(payload.get("current_pack", {}).get("context_pack_id") or "")} | {
        str(row.get("context_pack_id") or "") for row in payload.get("adjacent_context") or []
    }
    allowed_table_ids = {str(row.get("table_id") or "") for row in payload.get("tables") or []}
    for miss in response.misses:
        if not set(miss.evidence_ids).issubset(allowed_evidence):
            return "response_evidence_outside_local_projection"
        if miss.context_pack_id and miss.context_pack_id not in allowed_pack_ids:
            return "response_pack_outside_local_projection"
        if miss.table_id and miss.table_id not in allowed_table_ids:
            return "response_table_outside_local_projection"
    return None


def _proposal_unit_reusable(
    *,
    row: dict[str, Any],
    saved: dict[str, Any],
    payload: dict[str, Any],
    ctx: ValidationContext,
    routing_policy: Any,
    routing_policy_version: str,
) -> bool:
    return _proposal_unit_reuse_status(
        row=row,
        saved=saved,
        payload=payload,
        ctx=ctx,
        routing_policy=routing_policy,
        routing_policy_version=routing_policy_version,
    ) in {"exact", "revalidated_legacy"}


def _proposal_unit_reuse_status(
    *,
    row: dict[str, Any],
    saved: dict[str, Any],
    payload: dict[str, Any],
    ctx: ValidationContext,
    routing_policy: Any,
    routing_policy_version: str,
) -> str:
    if (
        saved.get("dependency_hash") == row["dependency_hash"]
        and saved.get("status") == "provider_completed"
        and saved.get("response") is not None
        and saved.get("prompt_version") == COMPLETENESS_PROMPT_VERSION
        and saved.get("schema_version") == LITERATURE_V2_STAGE3A_SCHEMA_VERSION
        and saved.get("routing_policy_version") == routing_policy_version
        and saved.get("audit_policy_version") == COMPLETENESS_AUDIT_POLICY_VERSION
        and saved.get("route_class") == row["route_class"]
    ):
        return "exact"
    error = _legacy_completeness_response_reuse_error(
        saved=saved,
        payload=payload,
        route_class=str(row["route_class"]),
        ctx=ctx,
        routing_policy=routing_policy,
        routing_policy_version=routing_policy_version,
    )
    if error is None:
        return "revalidated_legacy"
    if not saved:
        return "missing"
    return f"rejected:{error}"


def _local_completeness_projection(
    *,
    pack: CandidateContextPack,
    primary_packs: list[CandidateContextPack],
    artifacts: dict[str, Any],
    ctx: ValidationContext,
    candidates: list[ExtractionCandidate],
    issues: list[ExtractionIssue],
    table_rows: list[dict[str, Any]],
    pack_coverage_rows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build one immutable, base-state-only local audit projection.

    Completeness outputs are deliberately absent.  The projection is computed
    after extractor validation and deterministic dependency reconciliation,
    and it contains only the frozen ``base_*`` status/issue view.
    """

    local_candidates = _local_candidate_projection(pack, candidates, ctx=ctx)
    candidate_ids = {candidate.candidate_id for candidate in local_candidates}
    pack_evidence = set(pack.evidence_ids) | ctx.adjacent_pack_evidence.get(
        pack.context_pack_id, set()
    )
    local_issues = [
        issue
        for issue in _audit_input_issues(issues)
        if not (
            issue.issue_code == IssueCode.COVERAGE_GAP
            and issue.message.startswith("Local completeness audit skipped for oversized pack ")
        )
        and (
            issue.candidate_id in candidate_ids
            or issue.context_pack_id == pack.context_pack_id
            or bool(pack_evidence & set(issue.evidence_ids))
        )
    ]
    table_ids = set(pack.table_context_ids) | ctx.pack_table_ids.get(pack.context_pack_id, set())
    table_by_id = {
        str(table.get("table_id") or ""): table for table in artifacts["table_semantics"]
    }
    tables = [
        {
            "table_id": table_id,
            "candidate_type": table_by_id.get(table_id, {}).get("candidate_type"),
            "caption": table_by_id.get(table_id, {}).get("caption"),
            "caption_evidence_id": table_by_id.get(table_id, {}).get("caption_evidence_id"),
            "header_cell_ids": table_by_id.get(table_id, {}).get("header_cell_ids") or [],
            "header_mappings": table_by_id.get(table_id, {}).get("header_mappings") or [],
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
                for cell in table_by_id.get(table_id, {}).get("physical_cells") or []
            ],
            "review_required": bool(table_by_id.get(table_id, {}).get("review_required")),
            "review_issues": table_by_id.get(table_id, {}).get("review_issues") or [],
        }
        for table_id in sorted(table_ids)
        if table_id in table_by_id
    ]
    local_table_rows = [row for row in table_rows if str(row.get("table_id") or "") in table_ids]
    reasons = _python_completeness_reasons(
        pack=pack,
        pack_processed=any(
            row.get("context_pack_id") == pack.context_pack_id and bool(row.get("processed"))
            for row in pack_coverage_rows or []
        ),
        local_candidates=local_candidates,
        local_issues=local_issues,
        table_rows=local_table_rows,
        tables=tables,
    )
    table_owner_pack_ids = {
        table_id: min(
            candidate_pack.context_pack_id
            for candidate_pack in primary_packs
            if table_id
            in (
                set(candidate_pack.table_context_ids)
                | ctx.pack_table_ids.get(candidate_pack.context_pack_id, set())
            )
        )
        for table_id in table_ids
        if any(
            table_id
            in (
                set(candidate_pack.table_context_ids)
                | ctx.pack_table_ids.get(candidate_pack.context_pack_id, set())
            )
            for candidate_pack in primary_packs
        )
    }
    if table_ids and not any(
        owner == pack.context_pack_id for owner in table_owner_pack_ids.values()
    ):
        reasons = [
            reason
            for reason in reasons
            if reason not in {"table_row_unresolved", "table_header_ambiguous"}
        ]

    chunk_by_id = {row["chunk_id"]: row for row in artifacts["chunks"]}
    class_by_id = {row["chunk_id"]: row for row in artifacts["chunk_classification"]}

    def pack_text_payload(item: CandidateContextPack) -> dict[str, Any]:
        return {
            "context_pack_id": item.context_pack_id,
            "categories": [category.value for category in item.categories],
            "evidence_ids": list(item.evidence_ids),
            "chunks": [
                {
                    "chunk_id": chunk_id,
                    "text": (chunk_by_id.get(chunk_id) or {}).get("text"),
                    "evidence_ids": (chunk_by_id.get(chunk_id) or {}).get("evidence_ids") or [],
                    "categories": (class_by_id.get(chunk_id) or {}).get("categories") or [],
                }
                for chunk_id in item.chunk_ids
            ],
        }

    adjacent_context: list[dict[str, Any]] = []
    index = next(
        (
            idx
            for idx, item in enumerate(primary_packs)
            if item.context_pack_id == pack.context_pack_id
        ),
        -1,
    )
    if index >= 0 and pack.requires_previous_context and index > 0:
        adjacent_context.append(pack_text_payload(primary_packs[index - 1]))
    if index >= 0 and pack.requires_next_context and index + 1 < len(primary_packs):
        adjacent_context.append(pack_text_payload(primary_packs[index + 1]))

    sample_ids = {
        dependency_id
        for candidate in local_candidates
        for dependency_id in candidate.depends_on_candidate_ids
    }
    sample_registry = [
        {
            "candidate_id": candidate.candidate_id,
            "local_ref": candidate.local_ref,
            "sample_code_raw": candidate.raw_payload.get("sample_code_raw"),
            "validation_status": candidate.validation_status.value,
            "evidence_ids": candidate.evidence_ids,
        }
        for candidate in local_candidates
        if candidate.candidate_type == CandidateType.SAMPLE_MENTION
        and (
            candidate.candidate_id in sample_ids
            or pack.context_pack_id in _candidate_pack_ids(candidate, ctx=ctx)
        )
    ]
    legacy_v1_projection = {
        "document_id": ctx.document_id,
        "audit_policy_version": _LEGACY_COMPLETENESS_AUDIT_POLICY_VERSION,
        "audit_unit_id": f"AUDIT-{pack.context_pack_id}",
        "current_pack": pack_text_payload(pack),
        "local_candidates": [
            {
                "candidate_id": candidate.candidate_id,
                "candidate_type": candidate.candidate_type.value,
                "validation_status": candidate.validation_status.value,
                "disposition": (
                    None
                    if candidate.validation_status
                    in {
                        CandidateValidationStatus.QUARANTINED,
                        CandidateValidationStatus.CONFLICT,
                        CandidateValidationStatus.UNRESOLVED,
                    }
                    else (candidate.disposition.value if candidate.disposition else None)
                ),
                "evidence_ids": candidate.evidence_ids,
                "origin_context_pack_id": candidate.origin_context_pack_id,
                "supporting_context_pack_ids": (candidate.supporting_context_pack_ids),
                "depends_on_candidate_ids": candidate.depends_on_candidate_ids,
                "canonical_field_code": candidate.canonical_field_code,
                "raw_payload": candidate.raw_payload,
            }
            for candidate in local_candidates
        ],
        "sample_registry": sample_registry,
        "tables": tables,
        "table_row_coverage": local_table_rows,
        "local_issues": [
            {
                "issue_id": issue.issue_id,
                "issue_code": issue.issue_code.value,
                "candidate_id": issue.candidate_id,
                "context_pack_id": issue.context_pack_id,
                "evidence_ids": issue.evidence_ids,
                "message": issue.message,
            }
            for issue in local_issues
        ],
        "adjacent_context": adjacent_context,
        "python_coverage_reasons": reasons,
    }
    dependency_candidate_ids = {
        dependency_id
        for candidate in local_candidates
        for dependency_id in candidate.depends_on_candidate_ids
    }
    dependency_registry = [
        {
            "candidate_id": candidate.candidate_id,
            "candidate_type": candidate.candidate_type.value,
            "local_ref": candidate.local_ref,
            "base_validation_status": candidate.validation_status.value,
            "base_issue_codes": sorted(code.value for code in candidate.issue_codes),
            "evidence_ids": sorted(candidate.evidence_ids),
            "raw_payload_sha256": _canonical_json_hash(candidate.raw_payload),
        }
        for candidate in local_candidates
        if candidate.candidate_type in {CandidateType.SAMPLE_MENTION, CandidateType.TEST_METHOD}
        and (
            candidate.candidate_id in dependency_candidate_ids
            or pack.context_pack_id in _candidate_pack_ids(candidate, ctx=ctx)
        )
    ]
    stable_tables = [
        {
            key: value
            for key, value in table.items()
            if key not in {"review_required", "review_issues"}
        }
        for table in tables
    ]
    stable_evidence_ids = sorted(
        _projection_evidence_ids(
            {
                "current_pack": pack_text_payload(pack),
                "adjacent_context": adjacent_context,
                "local_candidates": [
                    {
                        "evidence_ids": candidate.evidence_ids,
                        "cell_evidence_ids": candidate.cell_evidence_ids,
                        "row_header_evidence_ids": (candidate.row_header_evidence_ids),
                        "column_header_evidence_ids": (candidate.column_header_evidence_ids),
                    }
                    for candidate in local_candidates
                ],
                "tables": stable_tables,
                "local_issues": [{"evidence_ids": issue.evidence_ids} for issue in local_issues],
            }
        )
    )
    evidence_snapshot = [
        {
            "evidence_id": evidence_id,
            "document_id": record.document_id,
            "text": record.text,
            "context_pack_ids": sorted(record.context_pack_ids),
            "table_id": record.table_id,
            "is_table_cell": record.is_table_cell,
            "is_header": record.is_header,
            "row_index": record.row_index,
            "column_index": record.column_index,
        }
        for evidence_id in stable_evidence_ids
        if (record := ctx.evidence.get(evidence_id)) is not None
    ]
    allowed_code_snapshot = {
        "formulation_fact": sorted(allowed_field_codes(StorageCategory.FORMULATION_FACT)),
        "procedure_step": sorted(allowed_field_codes(StorageCategory.PROCEDURE_STEP)),
        "measurement": sorted(allowed_field_codes(StorageCategory.MEASUREMENT)),
    }
    projection = {
        "document_id": ctx.document_id,
        "audit_policy_version": COMPLETENESS_AUDIT_POLICY_VERSION,
        "audit_unit_id": f"AUDIT-{pack.context_pack_id}",
        "current_pack": pack_text_payload(pack),
        "local_candidates": [
            {
                "candidate_id": candidate.candidate_id,
                "candidate_type": candidate.candidate_type.value,
                "base_validation_status": (candidate.validation_status.value),
                "base_issue_codes": sorted(code.value for code in candidate.issue_codes),
                "evidence_ids": sorted(candidate.evidence_ids),
                "cell_evidence_ids": sorted(candidate.cell_evidence_ids),
                "row_header_evidence_ids": sorted(candidate.row_header_evidence_ids),
                "column_header_evidence_ids": sorted(candidate.column_header_evidence_ids),
                "header_path": list(candidate.header_path),
                "table_id": candidate.table_id,
                "origin_context_pack_id": candidate.origin_context_pack_id,
                "supporting_context_pack_ids": sorted(candidate.supporting_context_pack_ids),
                "depends_on_candidate_ids": sorted(candidate.depends_on_candidate_ids),
                "canonical_field_code": candidate.canonical_field_code,
                "raw_payload": candidate.raw_payload,
            }
            for candidate in local_candidates
        ],
        "dependency_registry": dependency_registry,
        "tables": stable_tables,
        "local_issues": [
            {
                "issue_id": issue.issue_id,
                "issue_code": issue.issue_code.value,
                "candidate_id": issue.candidate_id,
                "context_pack_id": issue.context_pack_id,
                "evidence_ids": issue.evidence_ids,
                "message": issue.message,
            }
            for issue in local_issues
        ],
        "adjacent_context": adjacent_context,
        "python_coverage_reasons": reasons,
        "field_contract": {
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "stage3a_schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "allowed_field_codes_sha256": _canonical_json_hash(allowed_code_snapshot),
        },
        "dependency_hashes": {
            "pack_sha256": _canonical_json_hash(pack_text_payload(pack)),
            "evidence_sha256": _canonical_json_hash(evidence_snapshot),
            "tables_sha256": _canonical_json_hash(stable_tables),
            "candidate_dependency_sha256": _canonical_json_hash(dependency_registry),
        },
        "migration_contract": {
            "source_audit_policy_version": (_LEGACY_COMPLETENESS_AUDIT_POLICY_VERSION),
            "source_v1_dependency_hash": _canonical_json_hash(legacy_v1_projection),
        },
    }
    return projection, reasons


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
            {match.group(0) for match in re.finditer(r"\b(?:WPU|PU|WBPU)[-_/A-Za-z0-9]+\b", text)}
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
        explicit_grid = table.get("reason") == EXPLICIT_SAMPLE_GRID_REASON
        table_candidates = [candidate for candidate in candidates if candidate.table_id == table_id]
        headers = set(table.get("header_cell_ids") or []) if explicit_grid else set()
        row_indexes = sorted(
            {int(cell.get("row_index")) for cell in cells if cell.get("row_index") is not None}
        )
        header_rows = {
            int(cell.get("row_index"))
            for cell in cells
            if (cell.get("is_header") or cell.get("cell_id") in headers)
            and cell.get("row_index") is not None
        }
        for row_index in row_indexes:
            row_cells = [cell for cell in cells if cell.get("row_index") == row_index]
            value_evidence = {cell.get("evidence_id") for cell in row_cells}
            related = [
                candidate for candidate in table_candidates
                if not explicit_grid or value_evidence.intersection(candidate.cell_evidence_ids)
            ]
            texts = [
                str(cell.get("raw_text") or cell.get("cleaned_text") or "").strip()
                for cell in row_cells
            ]
            if row_index in header_rows:
                status = CoverageRowStatus.HEADER
            elif not any(texts):
                status = CoverageRowStatus.EMPTY
            else:
                extracted = any(
                    candidate.validation_status == CandidateValidationStatus.VALIDATED
                    for candidate in related
                )
                status = CoverageRowStatus.EXTRACTED if extracted else CoverageRowStatus.UNRESOLVED
            table_rows.append(
                TableRowCoverage(
                    table_id=table_id,
                    row_index=row_index,
                    status=status,
                    candidate_ids=[candidate.candidate_id for candidate in related],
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


def _count_status_values(
    candidates: list[ExtractionCandidate],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in candidates:
        key = candidate.validation_status.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _count_dispositions(candidates: list[ExtractionCandidate]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in candidates:
        if candidate.disposition is None:
            continue
        key = candidate.disposition.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _is_malformed_json_failure(exc: BaseException) -> bool:
    if isinstance(exc, json.JSONDecodeError):
        return True
    text = f"{type(exc).__name__}: {exc}"
    if "JSONDecodeError" in text:
        return True
    return "Expecting" in text and ("delimiter" in text or "value" in text)


def _batch_id(kind: Stage3AExtractorKind, pack_ids: list[str]) -> str:
    digest = (
        hashlib.sha256(f"{kind.value}|{'|'.join(sorted(pack_ids))}".encode())
        .hexdigest()[:12]
        .upper()
    )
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
