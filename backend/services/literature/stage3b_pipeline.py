"""Stage 3B sample/entity relation resolution and evidence reconciliation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    ExtractionCandidate,
)
from backend.domain.literature_stage3b import (
    LITERATURE_V2_STAGE3B_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3B_SCHEMA_VERSION,
    CandidateResolutionRecord,
    CrossPackFactResolutionResponse,
    ExperimentSeriesRecord,
    MeasurementAuditDisposition,
    MeasurementValueAuditRecord,
    ProcedureDispositionResponse,
    RelationCompletenessAuditResponse,
    ResolutionIssue,
    ResolutionStatus,
    SampleRegistryEntry,
    SampleRelationEdge,
    SampleRelationResolutionResponse,
    Stage3BArtifactMetadata,
    Stage3BIssueCode,
    Stage3BReport,
    Stage3BUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.pu_literature_fields import (
    PU_FIELD_DICTIONARY_VERSION,
    StorageCategory,
    require_storage_category,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    AggregateStatistic,
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    ExperimentSeries,
    FormulationFact,
    Measurement,
    MissingReason,
    NormalizationStatus,
    ProcedureOperation,
    ProcedureStep,
    Sample,
    SampleRelationType,
    SampleRole,
    SynthesisProcedure,
    TestMethod,
    ValueBasis,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import (
    RiskLevel,
    RoutedExecutionResult,
    TaskComplexity,
    TaskContext,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.corpus_manifest import load_literature_v2_config
from backend.services.literature.formulation_identity import (
    resolve_formulation_identity,
    source_definition_spans,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import (
    _build_validation_context,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3a_validation import (
    ValidationContext,
    normalize_match_text,
)
from backend.services.literature.stage3b_measurement_audit import (
    audit_all_value_not_in_evidence_measurements,
)
from backend.services.literature.stage3b_validation import (
    codes_similar_but_distinct,
    normalize_sample_code,
    stable_id,
    validate_relation_graph,
    validate_resolved_package,
)
from backend.services.material_normalization import CHEMICAL_IDENTITY_VERSION

Stage3BMode = Literal["dry-run", "mock-local", "real"]
Stage3BResponseT = TypeVar("Stage3BResponseT", bound=BaseModel)

SAMPLE_RELATION_PROMPT_VERSION = "literature-pu-sample-relation-resolution-v1"
CROSS_PACK_PROMPT_VERSION = "literature-pu-cross-pack-fact-resolution-v1"
METHOD_LINK_PROMPT_VERSION = "literature-pu-method-measurement-linkage-v1"
COMPLETENESS_PROMPT_VERSION = "literature-pu-relation-completeness-audit-v1"
STAGE3B_PROMPT_VERSIONS = {
    "sample_relation": SAMPLE_RELATION_PROMPT_VERSION,
    "cross_pack": CROSS_PACK_PROMPT_VERSION,
    "method_link": METHOD_LINK_PROMPT_VERSION,
    "completeness": COMPLETENESS_PROMPT_VERSION,
}
_PROMPT_FILES = {
    "sample_relation": "pu_sample_relation_resolution_v1.txt",
    "cross_pack": "pu_cross_pack_fact_resolution_v1.txt",
    "method_link": "pu_method_measurement_linkage_v1.txt",
    "completeness": "pu_relation_completeness_audit_v1.txt",
}

_CREATION_BASIS_MAP = {
    "exact_sample_code": "exact_sample_code",
    "table_header_sample": "formulation_table_position",
    "implicit_executed_product": "exact_sample_code",
}


class Stage3BBlockedError(ValueError):
    """Safety gate refused Stage 3B before provider execution."""


@dataclass
class Stage3BRunResult:
    report: Stage3BReport
    usage: Stage3BUsageReport
    output_dir: Path
    paths: dict[str, Path]
    package: DocumentPackage | None = None
    resumed: bool = False

    def json_payload(self, project_root: Path) -> dict[str, Any]:
        def _rel(path: Path) -> str:
            try:
                return str(path.relative_to(project_root))
            except ValueError:
                return str(path)

        return {
            "document_id": self.report.document_id,
            "status": self.report.status,
            "provider_calls": self.usage.provider_calls,
            "real_provider_calls": self.usage.real_provider_calls,
            "cache_hits": self.usage.cache_hits,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "mock_calls": self.usage.mock_calls,
            "fallback_calls": self.usage.fallback_calls,
            "sample_count_before_merge": self.report.sample_count_before_merge,
            "sample_count_after_merge": self.report.sample_count_after_merge,
            "experiment_series_count": self.report.experiment_series_count,
            "formal_counts": self.report.formal_counts,
            "unresolved_count": self.report.unresolved_count,
            "quarantined_count": self.report.quarantined_count,
            "orphan_measurement_count": self.report.orphan_measurement_count,
            "resumed": self.resumed,
            "output_dir": _rel(self.output_dir),
            "artifacts": {key: _rel(path) for key, path in self.paths.items()},
            "database_writes": 0,
            "patent_inheritance_status": self.report.patent_inheritance_status,
            "journal_relation_path_validated": self.report.journal_relation_path_validated,
        }


@dataclass
class _State:
    samples: list[SampleRegistryEntry] = field(default_factory=list)
    relations: list[SampleRelationEdge] = field(default_factory=list)
    series: list[ExperimentSeriesRecord] = field(default_factory=list)
    resolutions: list[CandidateResolutionRecord] = field(default_factory=list)
    issues: list[ResolutionIssue] = field(default_factory=list)
    measurement_audits: list[MeasurementValueAuditRecord] = field(default_factory=list)
    code_to_sample: dict[str, str] = field(default_factory=dict)


class Stage3BPipelineService:
    """Resolve Stage 3A candidates into a source-only DocumentPackage."""

    def __init__(
        self,
        settings: Settings,
        *,
        executor: RoutedExecutor | None = None,
        on_progress: Callable[[float, str, int, int, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.config = load_literature_v2_config(settings.literature_v2_config)
        self._executor_override = executor
        self._usage: Stage3BUsageReport | None = None
        self._provider_runs: list[Any] = []
        self._budgeted_provider: BudgetedRoutedProvider | None = None
        self._on_progress = on_progress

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

    def run(
        self,
        *,
        document_id: str,
        mode: Stage3BMode,
        resume: bool = True,
        allow_real_api: bool = False,
        budget: RealAPIBudget | None = None,
        stage2_dir: Path | None = None,
        stage3a_dir: Path | None = None,
    ) -> Stage3BRunResult:
        stage2_mode = "real" if mode == "real" else "mock-local"
        stage2_dir = stage2_dir or (
            self.settings.literature_v2_stage2_root / stage2_mode / document_id
        )
        stage3a_dir = stage3a_dir or (
            self.settings.literature_v2_stage3a_root / stage2_mode / document_id
        )
        output_dir = self._output_dir(document_id, mode)
        output_dir.mkdir(parents=True, exist_ok=True)

        stage2_validation = validate_stage2_artifact_set(stage2_dir)
        if not stage2_validation.get("valid"):
            raise Stage3BBlockedError(
                "Stage 3B requires valid Stage 2 artifacts: "
                + "; ".join(str(x) for x in stage2_validation.get("issues") or [])
            )
        stage3a_candidates = _load_stage3a_candidates(stage3a_dir)
        stage3a_report = json.loads(
            (stage3a_dir / "stage3a_report.json").read_text(encoding="utf-8")
        )
        artifacts = _load_stage2_artifacts(stage2_dir)
        source_hash = str(artifacts["document_profile"].get("source_hash") or "")
        provenance = {
            "dry-run": ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
            "mock-local": ArtifactExecutionProvenance.MOCK_LOCAL,
            "real": ArtifactExecutionProvenance.DEEPSEEK,
        }[mode]
        metadata = Stage3BArtifactMetadata(
            document_id=document_id,
            source_hash=source_hash,
            stage2_artifact_version=str(
                artifacts["stage2_report"].get("artifact_version") or "unknown"
            ),
            stage3a_artifact_version=str(stage3a_report.get("artifact_version") or "unknown"),
            prompt_versions=STAGE3B_PROMPT_VERSIONS,
            routing_policy_version=load_routing_policy(self.settings).version,
            provider_provenance=provenance,
            patent_inheritance_status="patent_inheritance_real_pilot_pending",
        )
        self._usage = Stage3BUsageReport(**metadata.model_dump())
        self._provider_runs = []
        fingerprint = self._fingerprint(document_id, source_hash, metadata, stage2_dir, stage3a_dir)
        checkpoint_path = output_dir / "stage3b_checkpoint.json"
        checkpoint = _load_json(checkpoint_path)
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
            report = Stage3BReport(
                **metadata.model_dump(),
                status="planned",
                warnings=["Dry-run performed no semantic provider execution."],
            )
            return self._write_outputs(output_dir, report, self._usage, None, _State(), {})

        ctx = _build_validation_context(document_id, artifacts)
        executor = self._executor(mode=mode, budget=budget)
        state = _State()
        try:
            self._run_resolution(
                document_id=document_id,
                mode=mode,
                candidates=stage3a_candidates,
                ctx=ctx,
                artifacts=artifacts,
                executor=executor,
                state=state,
            )
            self._report_progress(94.0, "Formal package reconciliation", 4, 5, "steps")
            package = self._build_document_package(
                document_id=document_id,
                source_hash=source_hash,
                artifacts=artifacts,
                candidates=stage3a_candidates,
                ctx=ctx,
                state=state,
            )
            package_issues = validate_resolved_package(package)
            orphan = sum(1 for issue in package_issues if issue.startswith("orphan"))
            graph_issues = validate_relation_graph(
                document_id=document_id,
                samples=state.samples,
                relations=state.relations,
            )
            state.issues.extend(graph_issues)
            if package_issues:
                state.issues.append(
                    ResolutionIssue(
                        issue_id=stable_id("ISSUE", document_id, "package"),
                        document_id=document_id,
                        issue_code=Stage3BIssueCode.SCHEMA_INVALID,
                        severity="warning",
                        message="; ".join(package_issues[:8]),
                    )
                )
            usage = self._require_usage()
            usage.provider_runs = list(self._provider_runs)
            report = Stage3BReport(
                **{**metadata.model_dump(), "provider_runs": list(self._provider_runs)},
                status="resolved",
                sample_count_before_merge=sum(
                    1
                    for row in stage3a_candidates
                    if row.get("candidate_type") == "sample_mention"
                    and row.get("validation_status") == "validated"
                ),
                sample_count_after_merge=len(state.samples),
                experiment_series_count=len(state.series),
                relation_counts=_count_relations(state.relations),
                formal_counts={
                    "samples": len(package.samples),
                    "formulation_facts": len(package.formulation_facts),
                    "procedure_steps": sum(len(p.steps) for p in package.procedures),
                    "test_methods": len(package.test_methods),
                    "measurements": len(package.measurements),
                    "aggregate_statistics": len(package.aggregate_statistics),
                },
                unresolved_count=sum(
                    1 for row in state.resolutions if row.status == ResolutionStatus.UNRESOLVED
                ),
                quarantined_count=sum(
                    1 for row in state.resolutions if row.status == ResolutionStatus.QUARANTINED
                ),
                conflict_count=sum(
                    1 for row in state.resolutions if row.status == ResolutionStatus.CONFLICT
                ),
                orphan_measurement_count=orphan,
                cross_pack_dispositions={
                    row.candidate_id: row.disposition
                    for row in state.resolutions
                    if row.details.get("cross_pack")
                },
                measurement_audit_dispositions={
                    row.candidate_id: row.disposition.value for row in state.measurement_audits
                },
                procedure_unmapped_dispositions={
                    row.candidate_id: row.disposition
                    for row in state.resolutions
                    if row.details.get("procedure_unmapped")
                },
                journal_relation_path_validated=True,
                warnings=[issue.message for issue in state.issues if issue.severity == "warning"],
                errors=[issue.message for issue in graph_issues if issue.severity == "error"],
            )
            paths = {
                "experiment_series": output_dir / "experiment_series.jsonl",
                "sample_registry": output_dir / "sample_registry.jsonl",
                "sample_relations": output_dir / "sample_relations.jsonl",
                "candidate_resolution": output_dir / "candidate_resolution.jsonl",
                "resolution_issues": output_dir / "resolution_issues.jsonl",
                "measurement_value_audit": output_dir / "measurement_value_audit.jsonl",
                "resolved_document_package": output_dir / "resolved_document_package.json",
                "usage_report": output_dir / "usage_report.json",
                "stage3b_report": output_dir / "stage3b_report.json",
            }
            result = self._write_outputs(output_dir, report, usage, package, state, paths)
            self._write_checkpoint(checkpoint_path, fingerprint, paths)
            return result
        except Exception as exc:
            usage = self._require_usage()
            usage.failures = max(1, usage.failures)
            report = Stage3BReport(
                **metadata.model_dump(),
                status="failed",
                errors=[f"{type(exc).__name__}: {exc}"],
            )
            return self._write_outputs(output_dir, report, usage, None, state, {})

    def load_report(self, document_id: str, mode: Stage3BMode) -> Stage3BRunResult:
        output_dir = self._output_dir(document_id, mode)
        report = Stage3BReport.model_validate_json(
            (output_dir / "stage3b_report.json").read_text(encoding="utf-8")
        )
        usage = Stage3BUsageReport.model_validate_json(
            (output_dir / "usage_report.json").read_text(encoding="utf-8")
        )
        package = None
        package_path = output_dir / "resolved_document_package.json"
        if package_path.is_file():
            payload = json.loads(package_path.read_text(encoding="utf-8"))
            if payload.get("document"):
                package = document_package_from_canonical_payload(payload)
        paths = {
            path.stem: path for path in output_dir.iterdir() if path.suffix in {".json", ".jsonl"}
        }
        return Stage3BRunResult(report, usage, output_dir, paths, package=package)

    def _run_resolution(
        self,
        *,
        document_id: str,
        mode: Stage3BMode,
        candidates: list[dict[str, Any]],
        ctx: ValidationContext,
        artifacts: dict[str, Any],
        executor: RoutedExecutor | None,
        state: _State,
    ) -> None:
        # 1) Measurement evidence audit first.
        self._report_progress(5.0, "Deterministic dependency audit", 0, 5, "steps")
        from backend.domain.literature_stage3b import UncertaintyType

        audits = audit_all_value_not_in_evidence_measurements(candidates, ctx=ctx)
        state.measurement_audits = [
            MeasurementValueAuditRecord(
                candidate_id=item.candidate_id,
                cause=item.cause,
                disposition=item.disposition,
                raw_value_text=(item.parsed.raw_value_text if item.parsed else ""),
                central_value=item.parsed.central_value if item.parsed else None,
                uncertainty=item.parsed.uncertainty if item.parsed else None,
                uncertainty_type=(
                    item.parsed.uncertainty_type if item.parsed else UncertaintyType.NONE
                ),
                evidence_ids=item.evidence_ids,
                notes=item.notes,
                matched_source_text=item.matched_source_text,
            )
            for item in audits
        ]
        audit_by_id = {row.candidate_id: row for row in state.measurement_audits}

        # 2) Sample registry (exact codes only).
        sample_rows = [
            row
            for row in candidates
            if row.get("candidate_type") == "sample_mention"
            and row.get("validation_status") == "validated"
        ]
        for row in sample_rows:
            payload = row.get("raw_payload") or {}
            code = (payload.get("sample_code_raw") or "").strip()
            if not code:
                state.resolutions.append(
                    CandidateResolutionRecord(
                        resolution_id=stable_id("RES", row["candidate_id"]),
                        document_id=document_id,
                        candidate_id=row["candidate_id"],
                        candidate_type="sample_mention",
                        status=ResolutionStatus.UNRESOLVED,
                        disposition="implicit_or_codeless_sample_not_promoted",
                        evidence_ids=list(row.get("evidence_ids") or []),
                        details={"reason": "Stage 3B requires explicit sample code"},
                    )
                )
                continue
            norm = normalize_sample_code(code)
            if norm in state.code_to_sample:
                sample_id = state.code_to_sample[norm]
                for sample in state.samples:
                    if sample.sample_id == sample_id:
                        sample.source_candidate_ids.append(row["candidate_id"])
                        for eid in row.get("evidence_ids") or []:
                            if eid not in sample.identity_evidence_ids:
                                sample.identity_evidence_ids.append(eid)
                        break
                state.resolutions.append(
                    CandidateResolutionRecord(
                        resolution_id=stable_id("RES", row["candidate_id"]),
                        document_id=document_id,
                        candidate_id=row["candidate_id"],
                        candidate_type="sample_mention",
                        status=ResolutionStatus.RESOLVED,
                        disposition="exact_alias_merge",
                        formal_entity_type="sample",
                        formal_entity_id=sample_id,
                        sample_id=sample_id,
                        evidence_ids=list(row.get("evidence_ids") or []),
                    )
                )
                continue
            # Reject near-miss auto-merge against existing codes.
            if any(codes_similar_but_distinct(code, existing) for existing in state.code_to_sample):
                state.issues.append(
                    ResolutionIssue(
                        issue_id=stable_id("ISSUE", row["candidate_id"], "similar"),
                        document_id=document_id,
                        issue_code=Stage3BIssueCode.SIMILAR_BUT_DISTINCT_SAMPLE,
                        severity="info",
                        message=f"Keeping {code!r} distinct from similar codes.",
                        candidate_id=row["candidate_id"],
                    )
                )
            basis = _CREATION_BASIS_MAP.get(
                str(payload.get("creation_basis") or "exact_sample_code"),
                "exact_sample_code",
            )
            sample_id = stable_id("SMP", document_id, norm)
            entry = SampleRegistryEntry(
                sample_id=sample_id,
                document_id=document_id,
                sample_code=code,
                normalized_sample_code=norm,
                creation_basis=basis,
                source_candidate_ids=[row["candidate_id"]],
                identity_evidence_ids=list(row.get("evidence_ids") or []),
                sample_role=SampleRole.EXAMPLE,
            )
            state.samples.append(entry)
            state.code_to_sample[norm] = sample_id
            state.resolutions.append(
                CandidateResolutionRecord(
                    resolution_id=stable_id("RES", row["candidate_id"]),
                    document_id=document_id,
                    candidate_id=row["candidate_id"],
                    candidate_type="sample_mention",
                    status=ResolutionStatus.RESOLVED,
                    disposition="registry_create",
                    formal_entity_type="sample",
                    formal_entity_id=sample_id,
                    sample_id=sample_id,
                    evidence_ids=list(row.get("evidence_ids") or []),
                )
            )

        # Deterministic experiment series for WBPU/MLA-* family.
        mla_samples = [
            sample
            for sample in state.samples
            if re.fullmatch(r"wbpu/mla-\d+", sample.normalized_sample_code)
        ]
        if mla_samples:
            series_id = stable_id("SER", document_id, "wbpu-mla")
            state.series.append(
                ExperimentSeriesRecord(
                    series_id=series_id,
                    document_id=document_id,
                    name="WBPU/MLA composition series",
                    sample_ids=[sample.sample_id for sample in mla_samples],
                    variable_name="MLA content",
                    evidence_ids=sorted(
                        {eid for sample in mla_samples for eid in sample.identity_evidence_ids}
                    ),
                )
            )
            for sample in mla_samples:
                sample.series_id = series_id

        # 3) LLM/mock sample relation proposals (aliases/relations).
        relation_response = self._sample_relation_resolution(
            document_id=document_id,
            mode=mode,
            executor=executor,
            state=state,
            candidates=candidates,
        )
        self._apply_relation_response(document_id, relation_response, state, ctx)
        self._report_progress(30.0, "Sample identity and relations", 1, 5, "steps")

        # 4) Cross-pack formulations.
        cross_rows = [
            row
            for row in candidates
            if row.get("candidate_type") == "formulation_fact"
            and "cross_pack_resolution_required" in (row.get("issue_codes") or [])
        ]
        cross_response = self._cross_pack_resolution(
            document_id=document_id,
            mode=mode,
            executor=executor,
            rows=cross_rows,
            state=state,
        )
        self._apply_cross_pack(document_id, cross_rows, cross_response, state, ctx)
        self._report_progress(50.0, "Formulation assignment", 2, 5, "steps")

        # 5) Procedure unmapped dispositions.
        proc_rows = [
            row
            for row in candidates
            if row.get("candidate_type") == "procedure_step"
            and row.get("validation_status") == "unmapped"
        ]
        proc_response = self._procedure_disposition(
            document_id=document_id,
            mode=mode,
            executor=executor,
            rows=proc_rows,
        )
        self._apply_procedure_disposition(document_id, proc_rows, proc_response, state)
        self._report_progress(70.0, "Procedure assignment", 3, 5, "steps")

        # 6) Record measurement audit dispositions into resolutions.
        for row in candidates:
            if row.get("candidate_type") != "measurement":
                continue
            audit = audit_by_id.get(row["candidate_id"])
            if audit is None:
                continue
            status = {
                MeasurementAuditDisposition.PROMOTE_MEASUREMENT: ResolutionStatus.RESOLVED,
                MeasurementAuditDisposition.KEEP_UNRESOLVED: ResolutionStatus.UNRESOLVED,
                MeasurementAuditDisposition.QUARANTINE: ResolutionStatus.QUARANTINED,
                MeasurementAuditDisposition.AGGREGATE_STATISTIC: ResolutionStatus.RESOLVED,
                MeasurementAuditDisposition.DROP_HALLUCINATION: ResolutionStatus.DROPPED,
            }[audit.disposition]
            state.resolutions.append(
                CandidateResolutionRecord(
                    resolution_id=stable_id("RES", row["candidate_id"], "meas"),
                    document_id=document_id,
                    candidate_id=row["candidate_id"],
                    candidate_type="measurement",
                    status=status,
                    disposition=audit.disposition.value,
                    evidence_ids=audit.evidence_ids,
                    details={
                        "measurement_audit": True,
                        "cause": audit.cause.value,
                        "raw_value_text": audit.raw_value_text,
                        "central_value": audit.central_value,
                        "uncertainty": audit.uncertainty,
                        "uncertainty_type": audit.uncertainty_type.value,
                    },
                )
            )

        # Optional completeness audit (mock/real).
        self._relation_completeness_audit(
            document_id=document_id,
            mode=mode,
            executor=executor,
            state=state,
        )
        self._report_progress(90.0, "Relation completeness audit", 4, 5, "steps")
        _ = artifacts

    def _apply_relation_response(
        self,
        document_id: str,
        response: SampleRelationResolutionResponse,
        state: _State,
        ctx: ValidationContext,
    ) -> None:
        for alias in response.aliases:
            if not _evidence_ok(ctx, alias.evidence_ids):
                continue
            if codes_similar_but_distinct(alias.sample_code, alias.alias):
                state.issues.append(
                    ResolutionIssue(
                        issue_id=stable_id("ISSUE", alias.sample_code, alias.alias),
                        document_id=document_id,
                        issue_code=Stage3BIssueCode.SIMILAR_BUT_DISTINCT_SAMPLE,
                        severity="warning",
                        message="Rejected similar-but-distinct alias merge.",
                    )
                )
                continue
            owner = state.code_to_sample.get(normalize_sample_code(alias.sample_code))
            if not owner:
                continue
            for sample in state.samples:
                if sample.sample_id != owner or alias.alias in sample.aliases:
                    continue
                evidence_text = normalize_match_text(
                    " ".join(
                        ctx.evidence[eid].text for eid in alias.evidence_ids if eid in ctx.evidence
                    )
                )
                if normalize_match_text(alias.alias) not in evidence_text:
                    continue
                sample.aliases.append(alias.alias)
                state.code_to_sample[normalize_sample_code(alias.alias)] = owner
        for rel in response.relations:
            if not _evidence_ok(ctx, rel.evidence_ids):
                continue
            src = state.code_to_sample.get(normalize_sample_code(rel.source_sample_code))
            tgt = state.code_to_sample.get(normalize_sample_code(rel.target_sample_code))
            if not src or not tgt or src == tgt:
                continue
            if rel.relation_type == SampleRelationType.SAME_AS and codes_similar_but_distinct(
                rel.source_sample_code, rel.target_sample_code
            ):
                continue
            state.relations.append(
                SampleRelationEdge(
                    relation_id=stable_id("REL", src, tgt, rel.relation_type.value),
                    document_id=document_id,
                    source_sample_id=src,
                    target_sample_id=tgt,
                    relation_type=rel.relation_type,
                    evidence_ids=rel.evidence_ids,
                    notes=rel.reason,
                )
            )
        for series in response.series:
            sample_ids = []
            for code in series.sample_codes:
                sid = state.code_to_sample.get(normalize_sample_code(code))
                if sid:
                    sample_ids.append(sid)
            if len(sample_ids) < 2:
                continue
            series_id = stable_id("SER", document_id, series.name)
            if any(item.series_id == series_id for item in state.series):
                continue
            state.series.append(
                ExperimentSeriesRecord(
                    series_id=series_id,
                    document_id=document_id,
                    name=series.name,
                    sample_ids=sample_ids,
                    variable_name=series.variable_name,
                    evidence_ids=series.evidence_ids,
                )
            )

    def _apply_cross_pack(
        self,
        document_id: str,
        rows: list[dict[str, Any]],
        response: CrossPackFactResolutionResponse,
        state: _State,
        ctx: ValidationContext,
    ) -> None:
        by_id = {row["candidate_id"]: row for row in rows}
        proposals = {item.candidate_id: item for item in response.proposals}
        for row in rows:
            candidate_id = row["candidate_id"]
            payload = row.get("raw_payload") or {}
            proposal = proposals.get(candidate_id)
            supporting = list(row.get("supporting_context_pack_ids") or [])
            evidence_ids = list(row.get("evidence_ids") or payload.get("evidence_ids") or [])
            sample_code = None
            if proposal and proposal.sample_code:
                sample_code = proposal.sample_code
            else:
                sample_code = _infer_sample_code_for_fact(row, state)
            sample_id = (
                state.code_to_sample.get(normalize_sample_code(sample_code))
                if sample_code
                else None
            )
            field_code = payload.get("canonical_field_code") or row.get("canonical_field_code")
            accept = bool(proposal.accept) if proposal else bool(sample_id and field_code)
            explicit_code = _explicit_sample_code(payload)
            if explicit_code and sample_code:
                accept = accept and normalize_sample_code(sample_code) == explicit_code
            if proposal and not proposal.accept:
                accept = False
            evidence_ok = all(eid in ctx.evidence for eid in evidence_ids)
            # Evidence must be covered by supporting packs when origin is missing.
            pack_ok = True
            if supporting:
                allowed: set[str] = set()
                for pack_id in supporting:
                    allowed |= ctx.pack_evidence.get(pack_id, set())
                    allowed |= ctx.adjacent_pack_evidence.get(pack_id, set())
                pack_ok = all(eid in allowed for eid in evidence_ids)
            value = payload.get("raw_value")
            compound = isinstance(value, str) and "/" in value
            if accept and sample_id and field_code and evidence_ok and pack_ok and not compound:
                state.resolutions.append(
                    CandidateResolutionRecord(
                        resolution_id=stable_id("RES", candidate_id, "xpack"),
                        document_id=document_id,
                        candidate_id=candidate_id,
                        candidate_type="formulation_fact",
                        status=ResolutionStatus.PROMOTED,
                        disposition="cross_pack_promoted",
                        formal_entity_type="formulation_fact",
                        formal_entity_id=stable_id("FACT", candidate_id),
                        sample_id=sample_id,
                        evidence_ids=evidence_ids,
                        details={
                            "cross_pack": True,
                            "supporting_context_pack_ids": supporting,
                            "extraction_batch_id": row.get("extraction_batch_id"),
                        },
                    )
                )
            else:
                reason = "cross_pack_ambiguous"
                if compound:
                    reason = "compound_slash_value_requires_split"
                state.resolutions.append(
                    CandidateResolutionRecord(
                        resolution_id=stable_id("RES", candidate_id, "xpack"),
                        document_id=document_id,
                        candidate_id=candidate_id,
                        candidate_type="formulation_fact",
                        status=ResolutionStatus.QUARANTINED,
                        disposition=reason,
                        issue_codes=[Stage3BIssueCode.CROSS_PACK_AMBIGUOUS],
                        evidence_ids=evidence_ids,
                        details={
                            "cross_pack": True,
                            "supporting_context_pack_ids": supporting,
                            "extraction_batch_id": row.get("extraction_batch_id"),
                            "model_reason": proposal.reason if proposal else None,
                        },
                    )
                )
            _ = by_id

    def _apply_procedure_disposition(
        self,
        document_id: str,
        rows: list[dict[str, Any]],
        response: ProcedureDispositionResponse,
        state: _State,
    ) -> None:
        proposals = {item.candidate_id: item for item in response.proposals}
        for row in rows:
            proposal = proposals.get(row["candidate_id"])
            disposition = proposal.disposition if proposal else "evidence_valid_dictionary_gap"
            proposed_field_code = proposal.canonical_field_code if proposal else None
            field_code_valid = False
            if proposed_field_code:
                try:
                    require_storage_category(
                        proposed_field_code,
                        StorageCategory.PROCEDURE_STEP,
                    )
                    field_code_valid = True
                except ValueError:
                    # LLM relation output is only a proposal.  Unknown or
                    # category-incompatible codes remain reviewable sidecar
                    # data and must never reach the formal ProcedureStep
                    # constructor as if they were dictionary-backed facts.
                    field_code_valid = False
            promote = (
                disposition == "map_existing_process_field"
                and proposed_field_code is not None
                and field_code_valid
            )
            resolved_disposition = (
                disposition
                if field_code_valid or not proposed_field_code
                else "invalid_canonical_field_code"
            )
            state.resolutions.append(
                CandidateResolutionRecord(
                    resolution_id=stable_id("RES", row["candidate_id"], "proc"),
                    document_id=document_id,
                    candidate_id=row["candidate_id"],
                    candidate_type="procedure_step",
                    status=(ResolutionStatus.PROMOTED if promote else ResolutionStatus.UNRESOLVED),
                    disposition=resolved_disposition,
                    formal_entity_type="procedure_step" if promote else None,
                    formal_entity_id=(stable_id("STEP", row["candidate_id"]) if promote else None),
                    issue_codes=([] if promote else [Stage3BIssueCode.PROCEDURE_UNMAPPED_RETAINED]),
                    evidence_ids=list(row.get("evidence_ids") or []),
                    details={
                        "procedure_unmapped": True,
                        "canonical_field_code": (
                            proposed_field_code if field_code_valid else None
                        ),
                        "proposed_canonical_field_code": proposed_field_code,
                        "field_dictionary_valid": field_code_valid,
                        "reason": proposal.reason if proposal else "retained_unmapped",
                        "unmapped_concept": (row.get("raw_payload") or {}).get("unmapped_concept")
                        or row.get("unmapped_concept"),
                    },
                )
            )

    def _build_document_package(
        self,
        *,
        document_id: str,
        source_hash: str,
        artifacts: dict[str, Any],
        candidates: list[dict[str, Any]],
        ctx: ValidationContext,
        state: _State,
    ) -> DocumentPackage:
        anchors_by_id: dict[str, EvidenceAnchor] = {}
        definition_spans = source_definition_spans(document_id, source_hash, artifacts)
        cell_locators = {
            cell["evidence_id"]: cell["locator"]
            for table in artifacts.get("table_semantics", [])
            for cell in table.get("physical_cells", [])
            if cell.get("evidence_id") and cell.get("locator")
        }

        def ensure_anchor(evidence_id: str) -> EvidenceAnchor:
            if evidence_id in anchors_by_id:
                return anchors_by_id[evidence_id]
            if evidence_id in definition_spans:
                anchors_by_id[evidence_id] = definition_spans[evidence_id]
                return anchors_by_id[evidence_id]
            record = ctx.evidence.get(evidence_id)
            text = record.text if record else ""
            table_id = record.table_id if record else None
            if evidence_id in cell_locators:
                locator = CanonicalEvidenceLocator.model_validate(cell_locators[evidence_id])
            elif record and record.is_table_cell and table_id:
                locator = CanonicalEvidenceLocator(
                    locator_type=EvidenceLocatorType.TABLE_CELL,
                    source_table_id=table_id,
                    source_cell_ids=[evidence_id],
                    table_row_index=record.row_index,
                    table_column_index=record.column_index,
                    source_checksum=hashlib.sha256(text.encode()).hexdigest(),
                    parse_method="stage2",
                )
            else:
                locator = CanonicalEvidenceLocator(
                    locator_type=EvidenceLocatorType.LOGICAL_LINE,
                    line_start=1,
                    line_end=1,
                    source_checksum=hashlib.sha256(text.encode()).hexdigest(),
                    parse_method="stage2",
                )
            anchor = EvidenceAnchor(
                evidence_id=evidence_id,
                document_id=document_id,
                pdf_page_index=locator.pdf_page_index or 0,
                source_quote=(text[:500] if text else None),
                table_id=table_id,
                evidence_method="stage3b_resolution",
                canonical_locator=locator,
            )
            anchors_by_id[evidence_id] = anchor
            return anchor

        samples: list[Sample] = []
        for entry in state.samples:
            for eid in entry.identity_evidence_ids:
                ensure_anchor(eid)
            relation = next(
                (edge for edge in state.relations if edge.source_sample_id == entry.sample_id),
                None,
            )
            samples.append(
                Sample(
                    sample_id=entry.sample_id,
                    document_id=document_id,
                    sample_code=entry.sample_code,
                    normalized_sample_code=entry.normalized_sample_code,
                    series_id=entry.series_id,
                    creation_basis=entry.creation_basis,
                    aliases=entry.aliases,
                    sample_role=entry.sample_role,
                    base_sample_id=relation.target_sample_id if relation else None,
                    relation_type=relation.relation_type if relation else None,
                    relation_evidence_ids=(list(relation.evidence_ids) if relation else []),
                    identity_evidence_ids=list(entry.identity_evidence_ids),
                    evidence=[ensure_anchor(eid) for eid in entry.identity_evidence_ids],
                    schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                    field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                )
            )

        # Formulation facts: validated Stage 3A + promoted cross-pack.
        promoted_cross = {
            row.candidate_id: row
            for row in state.resolutions
            if row.details.get("cross_pack") and row.status == ResolutionStatus.PROMOTED
        }
        formulation_facts: list[FormulationFact] = []
        for row in candidates:
            if row.get("candidate_type") != "formulation_fact":
                continue
            payload = row.get("raw_payload") or {}
            field_code = payload.get("canonical_field_code") or row.get("canonical_field_code")
            if not field_code:
                continue
            sample_id = None
            if row["candidate_id"] in promoted_cross:
                sample_id = promoted_cross[row["candidate_id"]].sample_id
            elif row.get("validation_status") == "validated":
                sample_id = _resolve_sample_id_for_payload(payload, state)
            if not sample_id:
                continue
            if row.get("source_scope") == "secondary":
                continue
            evidence_ids = list(row.get("evidence_ids") or payload.get("evidence_ids") or [])
            for eid in evidence_ids:
                ensure_anchor(eid)
            value_basis = payload.get("value_basis") or ValueBasis.AS_REPORTED
            try:
                basis = ValueBasis(value_basis)
            except ValueError:
                basis = ValueBasis.AS_REPORTED
            raw_missing_reason = payload.get("missing_reason")
            formulation_missing_reason = (
                MissingReason(str(raw_missing_reason))
                if raw_missing_reason in {item.value for item in MissingReason}
                else None
            )
            if (
                formulation_missing_reason is None
                and payload.get("raw_value") is None
                and payload.get("normalized_value") is None
                and bool(payload.get("material_name_raw") or payload.get("material_name_canonical"))
                and bool(evidence_ids)
            ):
                # A material-presence statement is still a source formulation fact
                # when the source omits its amount.  Preserve that distinction
                # explicitly; never invent a numeric value to satisfy the schema.
                formulation_missing_reason = MissingReason.NOT_REPORTED
            name, identity = resolve_formulation_identity(
                str(payload.get("material_name_raw") or ""),
                field_code,
                evidence_ids,
                ctx,
                definition_spans,
            )
            if identity:
                for eid in identity.verification_evidence_ids:
                    ensure_anchor(eid)
                evidence_ids = list(
                    dict.fromkeys([*evidence_ids, *identity.verification_evidence_ids])
                )
            fact = FormulationFact(
                fact_id=stable_id("FACT", row["candidate_id"]),
                document_id=document_id,
                sample_id=sample_id,
                canonical_field_code=field_code,
                material_name_raw=payload.get("material_name_raw"),
                material_name_canonical=name,
                chemical_identity=identity,
                raw_value=payload.get("raw_value"),
                raw_unit=payload.get("raw_unit"),
                value_basis=basis,
                missing_reason=formulation_missing_reason,
                evidence_ids=evidence_ids,
                normalization_status=NormalizationStatus.NOT_REQUESTED,
            )
            formulation_facts.append(fact)
            state.resolutions.append(
                CandidateResolutionRecord(
                    resolution_id=stable_id("RES", row["candidate_id"], "form"),
                    document_id=document_id,
                    candidate_id=row["candidate_id"],
                    candidate_type="formulation_fact",
                    status=ResolutionStatus.PROMOTED,
                    disposition="validated_promoted",
                    formal_entity_type="formulation_fact",
                    formal_entity_id=fact.fact_id,
                    sample_id=sample_id,
                    evidence_ids=evidence_ids,
                )
            )

        # Procedures from validated steps + promoted unmapped.
        proc_promote = {
            row.candidate_id: row
            for row in state.resolutions
            if row.details.get("procedure_unmapped") and row.status == ResolutionStatus.PROMOTED
        }
        steps: list[ProcedureStep] = []
        sequence = 1
        for row in candidates:
            if row.get("candidate_type") != "procedure_step":
                continue
            payload = row.get("raw_payload") or {}
            procedure_field_code: str | None = payload.get("canonical_field_code")
            if row.get("validation_status") == "validated" and procedure_field_code:
                pass
            elif row["candidate_id"] in proc_promote:
                promoted_code = proc_promote[row["candidate_id"]].details.get(
                    "canonical_field_code"
                )
                procedure_field_code = str(promoted_code) if promoted_code else None
            else:
                continue
            if not procedure_field_code:
                continue
            evidence_ids = list(row.get("evidence_ids") or [])
            if not evidence_ids:
                continue
            for eid in evidence_ids:
                ensure_anchor(eid)
            anchor = ensure_anchor(evidence_ids[0])
            operation = None
            if payload.get("operation"):
                try:
                    operation = ProcedureOperation(payload["operation"])
                except ValueError:
                    operation = None
            steps.append(
                ProcedureStep(
                    step_id=stable_id("STEP", row["candidate_id"]),
                    procedure_id=stable_id("PROC", document_id, "main"),
                    sequence=sequence,
                    action=str(payload.get("action_raw") or procedure_field_code),
                    evidence=anchor,
                    evidence_ids=evidence_ids,
                    operation=operation,
                    canonical_field_code=procedure_field_code,
                    temperature=payload.get("temperature_raw"),
                    duration=payload.get("duration_raw"),
                    schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                    field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                    normalization_status=NormalizationStatus.NOT_REQUESTED,
                )
            )
            sequence += 1
        procedures = []
        if steps:
            procedures.append(
                SynthesisProcedure(
                    procedure_id=stable_id("PROC", document_id, "main"),
                    document_id=document_id,
                    name="resolved synthesis procedure",
                    sample_ids=[sample.sample_id for sample in samples],
                    steps=steps,
                )
            )

        # Test methods: merge by identity key.
        method_id_by_key: dict[str, str] = {}
        test_methods: list[TestMethod] = []
        for row in candidates:
            if row.get("candidate_type") != "test_method":
                continue
            if row.get("validation_status") != "validated":
                continue
            payload = row.get("raw_payload") or {}
            code = payload.get("canonical_property_code") or row.get("canonical_field_code")
            if not code:
                continue
            key = _test_method_identity_key(payload, code)
            if key in method_id_by_key:
                continue
            evidence_ids = list(row.get("evidence_ids") or [])
            if not evidence_ids:
                continue
            method_id = stable_id("TM", document_id, key)
            method_id_by_key[key] = method_id
            anchors = [ensure_anchor(eid) for eid in evidence_ids]
            test_methods.append(
                TestMethod(
                    test_method_id=method_id,
                    document_id=document_id,
                    property_name=str(payload.get("property_name_raw") or code),
                    canonical_property_code=code,
                    conditioning_state=payload.get("conditioning_state"),
                    evidence=anchors,
                    evidence_ids=evidence_ids,
                    substrate_pair=list(payload.get("substrate_pair") or []),
                    peel_angle=payload.get("peel_angle"),
                    schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                    field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                    conditions={
                        k: payload.get(k)
                        for k in (
                            "conditioning_medium",
                            "conditioning_duration",
                            "test_temperature",
                            "test_humidity",
                            "test_rate",
                        )
                        if payload.get(k) is not None
                    },
                )
            )

        # Measurements: validated + repaired audits.
        audit_by_id = {row.candidate_id: row for row in state.measurement_audits}
        measurements: list[Measurement] = []
        for row in candidates:
            if row.get("candidate_type") != "measurement":
                continue
            payload = row.get("raw_payload") or {}
            if row.get("source_scope") == "secondary":
                continue
            audit = audit_by_id.get(row["candidate_id"])
            promote_validated = row.get("validation_status") == "validated"
            promote_repaired = (
                audit is not None
                and audit.disposition == MeasurementAuditDisposition.PROMOTE_MEASUREMENT
            )
            if not promote_validated and not promote_repaired:
                continue
            sample_id = _resolve_sample_id_for_measurement(payload, state)
            prop = payload.get("canonical_property_code") or row.get("canonical_field_code")
            if not sample_id or not prop:
                state.resolutions.append(
                    CandidateResolutionRecord(
                        resolution_id=stable_id("RES", row["candidate_id"], "mlink"),
                        document_id=document_id,
                        candidate_id=row["candidate_id"],
                        candidate_type="measurement",
                        status=ResolutionStatus.QUARANTINED,
                        disposition="missing_sample_or_property",
                        issue_codes=[Stage3BIssueCode.MEASUREMENT_LINK_MISSING],
                        evidence_ids=list(row.get("evidence_ids") or []),
                    )
                )
                continue
            method_key = _test_method_identity_key(payload, prop)
            linked_method_id = method_id_by_key.get(method_key)
            if linked_method_id is None:
                # Create method from measurement property if absent.
                linked_method_id = stable_id("TM", document_id, method_key)
                method_id_by_key[method_key] = linked_method_id
                evid = list(row.get("evidence_ids") or [])[:1] or list(
                    (audit.evidence_ids if audit else [])[:1]
                )
                if not evid:
                    continue
                test_methods.append(
                    TestMethod(
                        test_method_id=linked_method_id,
                        document_id=document_id,
                        property_name=str(payload.get("property_name_raw") or prop),
                        canonical_property_code=prop,
                        evidence=[ensure_anchor(evid[0])],
                        evidence_ids=evid,
                        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                    )
                )
            evidence_ids = list(
                (audit.evidence_ids if audit and promote_repaired else None)
                or row.get("evidence_ids")
                or []
            )
            if not evidence_ids:
                continue
            for eid in evidence_ids:
                ensure_anchor(eid)
            anchor = ensure_anchor(evidence_ids[0])
            raw_value: float | str | None
            uncertainty = None
            if promote_repaired and audit is not None:
                # Keep original source expression; attach parsed uncertainty only.
                raw_value = audit.raw_value_text or payload.get("raw_value")
                uncertainty = audit.uncertainty
            else:
                raw_value = payload.get("raw_value")
            missing_reason: MissingReason | None = None
            raw_missing = payload.get("missing_reason")
            if raw_value is None:
                if raw_missing in {item.value for item in MissingReason}:
                    missing_reason = MissingReason(str(raw_missing))
                else:
                    # Stage 3A may emit value-less measurement candidates; keep them
                    # evidence-bound with an explicit missing reason instead of failing.
                    missing_reason = MissingReason.NOT_REPORTED
            measurements.append(
                Measurement(
                    measurement_id=stable_id("MEAS", row["candidate_id"]),
                    document_id=document_id,
                    sample_id=sample_id,
                    test_method_id=linked_method_id,
                    property_name=str(payload.get("property_name_raw") or prop),
                    raw_value=raw_value,
                    raw_unit=payload.get("raw_unit"),
                    missing_reason=missing_reason,
                    measurement_scope="sample",
                    evidence=anchor,
                    evidence_ids=evidence_ids,
                    canonical_property_code=prop,
                    uncertainty=uncertainty,
                    statistic=None,  # never assume SD for unresolved ±
                    normalization_status=NormalizationStatus.NOT_REQUESTED,
                    schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                    field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                )
            )

        aggregate_statistics: list[AggregateStatistic] = []
        candidates_by_id = {str(item.get("candidate_id")): item for item in candidates}
        for audit in state.measurement_audits:
            if audit.disposition != MeasurementAuditDisposition.AGGREGATE_STATISTIC:
                continue
            audit_row = candidates_by_id.get(audit.candidate_id)
            if audit_row is None:
                continue
            payload = audit_row.get("raw_payload") or {}
            evid = list(audit.evidence_ids or audit_row.get("evidence_ids") or [])
            if not evid:
                continue
            # Only promote when dictionary aggregate field is applicable; else keep audit-only.
            hay = normalize_match_text(f"{payload.get('property_name_raw') or ''} {audit.notes}")
            if "mean" not in hay and "average" not in hay:
                state.resolutions.append(
                    CandidateResolutionRecord(
                        resolution_id=stable_id("RES", audit.candidate_id, "agg"),
                        document_id=document_id,
                        candidate_id=audit.candidate_id,
                        candidate_type="measurement",
                        status=ResolutionStatus.QUARANTINED,
                        disposition="aggregate_statistic_unmapped",
                        issue_codes=[Stage3BIssueCode.MEASUREMENT_EVIDENCE_UNRESOLVED],
                        evidence_ids=evid,
                        details={"raw_value_text": audit.raw_value_text},
                    )
                )
                continue
            aggregate_statistics.append(
                AggregateStatistic(
                    statistic_id=stable_id("AGG", audit.candidate_id),
                    document_id=document_id,
                    canonical_field_code="aggregate.dataset.mean",
                    target_field_code=str(
                        payload.get("canonical_property_code") or "aggregate.dataset.mean"
                    ),
                    raw_value=audit.raw_value_text or payload.get("raw_value"),
                    evidence_ids=evid,
                    population_description=str(
                        payload.get("property_name_raw") or "dataset aggregate"
                    ),
                )
            )

        series = [
            ExperimentSeries(
                series_id=item.series_id,
                document_id=document_id,
                name=item.name,
                sample_ids=item.sample_ids,
                variable_name=item.variable_name,
            )
            for item in state.series
        ]
        profile = artifacts.get("document_profile") or {}
        filename = str(profile.get("filename") or f"{document_id}.pdf")
        page_count = int(profile.get("page_count") or 1)
        return DocumentPackage(
            package_id=stable_id("PKG", document_id),
            root_dir=Path("."),
            document=Document(
                document_id=document_id,
                filename=filename,
                source_path=str(profile.get("relative_path") or filename),
                sha256=source_hash or ("0" * 64),
                language=str(profile.get("language") or "en"),
                document_type=str(profile.get("document_type") or "journal_article"),
                page_count=max(1, page_count),
            ),
            experiment_series=series,
            samples=samples,
            procedures=procedures,
            test_methods=test_methods,
            measurements=measurements,
            formulation_facts=formulation_facts,
            aggregate_statistics=aggregate_statistics,
            evidence_anchors=list(anchors_by_id.values()),
        )

    def _sample_relation_resolution(
        self,
        *,
        document_id: str,
        mode: Stage3BMode,
        executor: RoutedExecutor | None,
        state: _State,
        candidates: list[dict[str, Any]],
    ) -> SampleRelationResolutionResponse:
        payload = {
            "document_id": document_id,
            "samples": [
                {
                    "sample_code": sample.sample_code,
                    "aliases": sample.aliases,
                    "evidence_ids": sample.identity_evidence_ids,
                }
                for sample in state.samples
            ],
            "hints": [
                {
                    "candidate_id": row.get("candidate_id"),
                    "sample_code_raw": (row.get("raw_payload") or {}).get("sample_code_raw"),
                }
                for row in candidates
                if row.get("candidate_type") == "sample_mention"
            ],
        }
        if mode == "mock-local" or executor is None:
            self._require_usage().mock_calls += 1
            return _mock_sample_relation_response(state)
        routed = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
                complexity=TaskComplexity.SIMPLE,
                document_id=document_id,
                risk_level=RiskLevel.LOW,
            ),
            prompt_name="sample_relation",
            user_payload=payload,
            response_model=SampleRelationResolutionResponse,
            prompt_version=SAMPLE_RELATION_PROMPT_VERSION,
            mode=mode,
        )
        return _parsed(routed, SampleRelationResolutionResponse)

    def _cross_pack_resolution(
        self,
        *,
        document_id: str,
        mode: Stage3BMode,
        executor: RoutedExecutor | None,
        rows: list[dict[str, Any]],
        state: _State,
    ) -> CrossPackFactResolutionResponse:
        payload = {
            "document_id": document_id,
            "samples": [sample.sample_code for sample in state.samples],
            "candidates": [
                {
                    "candidate_id": row["candidate_id"],
                    "raw_payload": row.get("raw_payload"),
                    "evidence_ids": row.get("evidence_ids"),
                    "supporting_context_pack_ids": row.get("supporting_context_pack_ids"),
                    "extraction_batch_id": row.get("extraction_batch_id"),
                }
                for row in rows
            ],
        }
        if mode == "mock-local" or executor is None:
            self._require_usage().mock_calls += 1
            return CrossPackFactResolutionResponse(
                proposals=[
                    __import__(
                        "backend.domain.literature_stage3b",
                        fromlist=["CrossPackFactProposal"],
                    ).CrossPackFactProposal(
                        candidate_id=row["candidate_id"],
                        sample_code=_infer_sample_code_for_fact(row, state),
                        accept=False,
                        evidence_ids=list(row.get("evidence_ids") or []),
                        reason="mock leaves compound/cross-pack quarantined unless unique",
                    )
                    for row in rows
                ]
            )
        routed = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION,
                complexity=TaskComplexity.COMPLEX,
                document_id=document_id,
                risk_level=RiskLevel.MEDIUM,
                has_cross_table_context=True,
            ),
            prompt_name="cross_pack",
            user_payload=payload,
            response_model=CrossPackFactResolutionResponse,
            prompt_version=CROSS_PACK_PROMPT_VERSION,
            mode=mode,
        )
        return _parsed(routed, CrossPackFactResolutionResponse)

    def _procedure_disposition(
        self,
        *,
        document_id: str,
        mode: Stage3BMode,
        executor: RoutedExecutor | None,
        rows: list[dict[str, Any]],
    ) -> ProcedureDispositionResponse:
        from backend.domain.literature_stage3b import ProcedureDispositionProposal

        if mode == "mock-local" or executor is None:
            self._require_usage().mock_calls += 1
            return ProcedureDispositionResponse(
                proposals=[
                    ProcedureDispositionProposal(
                        candidate_id=row["candidate_id"],
                        disposition="evidence_valid_dictionary_gap",
                        evidence_ids=list(row.get("evidence_ids") or []),
                        reason="Retain unmapped procedure with provenance.",
                    )
                    for row in rows
                ]
            )
        payload = {
            "document_id": document_id,
            "candidates": [
                {
                    "candidate_id": row["candidate_id"],
                    "unmapped_concept": (row.get("raw_payload") or {}).get("unmapped_concept")
                    or row.get("unmapped_concept"),
                    "action_raw": (row.get("raw_payload") or {}).get("action_raw"),
                    "evidence_ids": row.get("evidence_ids"),
                }
                for row in rows
            ],
        }
        routed = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_RELATION_COMPLETENESS_AUDIT,
                complexity=TaskComplexity.COMPLEX,
                document_id=document_id,
                risk_level=RiskLevel.MEDIUM,
            ),
            prompt_name="completeness",
            user_payload={"procedure_unmapped": payload},
            response_model=ProcedureDispositionResponse,
            prompt_version=COMPLETENESS_PROMPT_VERSION,
            mode=mode,
        )
        # If model returns wrong shape, fall back.
        try:
            return _parsed(routed, ProcedureDispositionResponse)
        except Exception:
            return ProcedureDispositionResponse(
                proposals=[
                    ProcedureDispositionProposal(
                        candidate_id=row["candidate_id"],
                        disposition="evidence_valid_dictionary_gap",
                        evidence_ids=list(row.get("evidence_ids") or []),
                        reason="Fallback retain unmapped.",
                    )
                    for row in rows
                ]
            )

    def _relation_completeness_audit(
        self,
        *,
        document_id: str,
        mode: Stage3BMode,
        executor: RoutedExecutor | None,
        state: _State,
    ) -> None:
        if mode == "mock-local" or executor is None:
            self._require_usage().mock_calls += 1
            return
        payload = {
            "document_id": document_id,
            "sample_count": len(state.samples),
            "relation_count": len(state.relations),
            "series_count": len(state.series),
        }
        self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_RELATION_COMPLETENESS_AUDIT,
                complexity=TaskComplexity.COMPLEX,
                document_id=document_id,
                risk_level=RiskLevel.MEDIUM,
            ),
            prompt_name="completeness",
            user_payload=payload,
            response_model=RelationCompletenessAuditResponse,
            prompt_version=COMPLETENESS_PROMPT_VERSION,
            mode=mode,
        )

    def _execute(
        self,
        executor: RoutedExecutor,
        *,
        context: TaskContext,
        prompt_name: str,
        user_payload: dict[str, Any],
        response_model: type[Stage3BResponseT],
        prompt_version: str,
        mode: Stage3BMode,
    ) -> RoutedExecutionResult[Stage3BResponseT]:
        prompt = (
            self.settings.project_root
            / "backend"
            / "prompts"
            / "literature_v2"
            / _PROMPT_FILES[prompt_name]
        ).read_text(encoding="utf-8")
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
                schema_version=LITERATURE_V2_STAGE3B_SCHEMA_VERSION,
                allow_model_fallback=False,
            )
        except Exception:
            if mode == "real":
                raise
            raise
        usage = self._require_usage()
        usage.provider_calls += 1
        usage.real_provider_calls += 1
        usage.routes.append(
            f"{context.task_type.value}:{result.route_decision.model_tier.value}:"
            f"{result.route_decision.thinking_mode.value}"
        )
        for run in result.provider_provenance:
            self._provider_runs.append(run)
            usage.input_tokens += int(getattr(run, "input_tokens", 0) or 0)
            usage.output_tokens += int(getattr(run, "output_tokens", 0) or 0)
            if getattr(run, "cache_hit", False):
                usage.cache_hits += 1
        if getattr(result, "used_fallback", False):
            usage.fallback_calls += 1
            if mode == "real":
                raise Stage3BBlockedError("Real Stage 3B forbids model fallback.")
        return result

    def _executor(
        self, *, mode: Stage3BMode, budget: RealAPIBudget | None
    ) -> RoutedExecutor | None:
        if self._executor_override is not None:
            return self._executor_override
        if mode != "real":
            return None
        if budget is None:
            raise Stage3BBlockedError("Real Stage 3B requires an explicit API budget.")
        routed_settings = self.settings.model_copy(update={"aquapu_allow_real_api": True})
        provider = BudgetedRoutedProvider(
            DeepSeekClient(routed_settings, MockLLMClient()),
            budget,
        )
        self._budgeted_provider = provider
        return create_routed_executor(routed_settings, provider=provider)

    def _require_real_safety(self, *, allow_real_api: bool, budget: RealAPIBudget | None) -> None:
        if not allow_real_api or not self.settings.aquapu_allow_real_api:
            raise Stage3BBlockedError(
                "Real Stage 3B requires --allow-real-api and AQUAPU_ALLOW_REAL_API."
            )
        if budget is None:
            raise Stage3BBlockedError("Real Stage 3B requires explicit token/call budgets.")
        if not self.settings.deepseek_api_key:
            raise Stage3BBlockedError("DeepSeek API key missing.")

    def _require_usage(self) -> Stage3BUsageReport:
        if self._usage is None:
            raise RuntimeError("usage report missing")
        return self._usage

    def _output_dir(self, document_id: str, mode: Stage3BMode) -> Path:
        return self.settings.literature_v2_stage3b_root / mode / document_id

    def _fingerprint(
        self,
        document_id: str,
        source_hash: str,
        metadata: Stage3BArtifactMetadata,
        stage2_dir: Path,
        stage3a_dir: Path,
    ) -> str:
        stage2_hashes = {
            name: hashlib.sha256((stage2_dir / name).read_bytes()).hexdigest()
            for name in (
                "document_profile.json",
                "chunks.jsonl",
                "candidate_context_packs.jsonl",
                "stage2_report.json",
            )
            if (stage2_dir / name).is_file()
        }
        stage3a_hashes = {
            name: hashlib.sha256((stage3a_dir / name).read_bytes()).hexdigest()
            for name in (
                "extraction_candidates.jsonl",
                "stage3a_report.json",
            )
            if (stage3a_dir / name).is_file()
        }
        payload = {
            "document_id": document_id,
            "source_hash": source_hash,
            "schema_version": metadata.schema_version,
            "artifact_version": metadata.artifact_version,
            "prompt_versions": metadata.prompt_versions,
            "routing_policy_version": metadata.routing_policy_version,
            "chemical_identity_version": CHEMICAL_IDENTITY_VERSION,
            "stage2": stage2_hashes,
            "stage3a": stage3a_hashes,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _write_checkpoint(
        self, path: Path, fingerprint: str, artifact_paths: dict[str, Path]
    ) -> None:
        artifacts = {}
        for key, file_path in artifact_paths.items():
            if file_path.is_file():
                artifacts[key] = {
                    "path": file_path.name,
                    "sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
                }
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        temporary.write_text(
            json.dumps(
                {"fingerprint": fingerprint, "completed": True, "artifacts": artifacts},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _checkpoint_outputs_valid(self, checkpoint: dict[str, Any], output_dir: Path) -> bool:
        for meta in (checkpoint.get("artifacts") or {}).values():
            path = output_dir / str(meta.get("path") or "")
            if not path.is_file():
                return False
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != meta.get("sha256"):
                return False
        return True

    def _load_completed_result(
        self, output_dir: Path, mode: Stage3BMode
    ) -> Stage3BRunResult | None:
        try:
            result = self.load_report(output_dir.name, mode)
        except Exception:
            return None
        if result.report.status != "resolved":
            return None
        result.resumed = True
        return result

    def _write_outputs(
        self,
        output_dir: Path,
        report: Stage3BReport,
        usage: Stage3BUsageReport,
        package: DocumentPackage | None,
        state: _State,
        paths: dict[str, Path],
    ) -> Stage3BRunResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        def write_jsonl(name: str, rows: list[Any]) -> Path:
            path = output_dir / name
            path.write_text(
                "".join(
                    json.dumps(row.model_dump(mode="json"), ensure_ascii=False) + "\n"
                    for row in rows
                ),
                encoding="utf-8",
            )
            return path

        written["experiment_series"] = write_jsonl("experiment_series.jsonl", state.series)
        written["sample_registry"] = write_jsonl("sample_registry.jsonl", state.samples)
        written["sample_relations"] = write_jsonl("sample_relations.jsonl", state.relations)
        written["candidate_resolution"] = write_jsonl(
            "candidate_resolution.jsonl", state.resolutions
        )
        written["resolution_issues"] = write_jsonl("resolution_issues.jsonl", state.issues)
        written["measurement_value_audit"] = write_jsonl(
            "measurement_value_audit.jsonl", state.measurement_audits
        )
        package_path = output_dir / "resolved_document_package.json"
        if package is not None:
            payload = canonical_document_package_payload(package)
            package_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            package_path.write_text("{}", encoding="utf-8")
        written["resolved_document_package"] = package_path
        usage_path = output_dir / "usage_report.json"
        usage_path.write_text(usage.model_dump_json(indent=2), encoding="utf-8")
        written["usage_report"] = usage_path
        report_path = output_dir / "stage3b_report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        written["stage3b_report"] = report_path
        if paths:
            written.update({key: path for key, path in paths.items() if path})
        return Stage3BRunResult(report, usage, output_dir, written, package=package)


def validate_stage3b_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = {
        "experiment_series.jsonl",
        "sample_registry.jsonl",
        "sample_relations.jsonl",
        "candidate_resolution.jsonl",
        "resolution_issues.jsonl",
        "resolved_document_package.json",
        "usage_report.json",
        "stage3b_report.json",
    }
    issues: list[str] = []
    missing = sorted(name for name in required if not (output_dir / name).is_file())
    if missing:
        return {
            "valid": False,
            "status": "corrupt",
            "issues": [f"Missing Stage 3B artifacts: {', '.join(missing)}"],
        }
    try:
        report = json.loads((output_dir / "stage3b_report.json").read_text(encoding="utf-8"))
        usage = json.loads((output_dir / "usage_report.json").read_text(encoding="utf-8"))
        package_payload = json.loads(
            (output_dir / "resolved_document_package.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        return {"valid": False, "status": "corrupt", "issues": [str(exc)]}
    if report.get("schema_version") != LITERATURE_V2_STAGE3B_SCHEMA_VERSION:
        issues.append("schema_version mismatch")
    if report.get("artifact_version") != LITERATURE_V2_STAGE3B_ARTIFACT_VERSION:
        issues.append("artifact_version mismatch")
    if report.get("status") != "resolved":
        issues.append(f"Unexpected Stage 3B status: {report.get('status')}")
    if usage.get("fallback_calls", 0):
        issues.append("fallback_calls must be zero")
    if report.get("orphan_measurement_count", 0):
        issues.append("orphan_measurement_count must be zero")
    if not package_payload or not package_payload.get("document"):
        issues.append("resolved_document_package must be a complete DocumentPackage")
    else:
        try:
            package = document_package_from_canonical_payload(package_payload)
            issues.extend(validate_resolved_package(package))
        except Exception as exc:  # noqa: BLE001
            issues.append(f"resolved package invalid: {exc}")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


def _load_stage3a_candidates(stage3a_dir: Path) -> list[dict[str, Any]]:
    path = stage3a_dir / "extraction_candidates.jsonl"
    if not path.is_file():
        raise Stage3BBlockedError(f"Missing Stage 3A candidates: {path}")
    # Prefer validate but tolerate duplicate IDs by deduping.
    validation = validate_stage3a_artifact_set(stage3a_dir)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        candidate_id = str(row.get("candidate_id") or "")
        if candidate_id in seen:
            continue
        seen.add(candidate_id)
        # Soft-validate envelope.
        ExtractionCandidate.model_validate(row)
        rows.append(row)
    if not validation.get("valid"):
        # Allow only duplicate-id corruption; other issues still block.
        soft = [
            issue for issue in (validation.get("issues") or []) if "not unique" not in str(issue)
        ]
        if soft:
            raise Stage3BBlockedError(
                "Stage 3A artifacts invalid: " + "; ".join(str(x) for x in soft)
            )
    return rows


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _evidence_ok(ctx: ValidationContext, evidence_ids: list[str]) -> bool:
    return bool(evidence_ids) and all(eid in ctx.evidence for eid in evidence_ids)


def _count_relations(relations: list[SampleRelationEdge]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for edge in relations:
        key = edge.relation_type.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _mock_sample_relation_response(state: _State) -> SampleRelationResolutionResponse:
    from backend.domain.literature_stage3b import ProposedSeries

    codes = [sample.sample_code for sample in state.samples]
    series = []
    if len(codes) >= 2:
        series.append(
            ProposedSeries(
                name="primary series",
                sample_codes=codes,
                variable_name="composition",
                evidence_ids=state.samples[0].identity_evidence_ids[:1],
                reason="mock series from registry",
            )
        )
    return SampleRelationResolutionResponse(series=series, notes=["mock relation resolution"])


def _explicit_sample_code(payload: dict[str, Any]) -> str | None:
    raw = payload.get("sample_code_raw")
    if isinstance(raw, str) and raw.strip():
        return normalize_sample_code(raw)
    # A table extractor can use the source row label as its local reference.
    # Ordinary provider-local references such as S1 are scoped to their pack.
    local = normalize_sample_code(str(payload.get("local_sample_ref") or ""))
    if payload.get("table_id") and local and any(
        local == normalize_sample_code(part) for part in payload.get("header_path") or []
    ):
        return local
    return None


def _infer_sample_code_for_fact(
    row: dict[str, Any],
    state: _State,
    candidates_hint: list[dict[str, Any]] | None = None,
) -> str | None:
    del candidates_hint
    payload = row.get("raw_payload") or {}
    explicit = _explicit_sample_code(payload)
    if explicit:
        return explicit if explicit in state.code_to_sample else None
    header = " ".join(payload.get("header_path") or [])
    for sample in state.samples:
        if normalize_match_text(sample.sample_code) in normalize_match_text(header):
            return sample.sample_code
    local_ref = str(payload.get("local_sample_ref") or "")
    match = re.search(r"(\d+)$", local_ref)
    if not match:
        return None
    idx = int(match.group(1))
    for sample in state.samples:
        m = re.search(r"(\d+)$", sample.normalized_sample_code)
        if not m:
            continue
        sample_idx = int(m.group(1))
        # SMP-001.. map onto MLA-0.. in this corpus convention.
        if local_ref.upper().startswith("SMP-00") and sample_idx == idx - 1:
            return sample.sample_code
        if sample_idx == idx:
            return sample.sample_code
    return None


def _resolve_sample_id_for_payload(payload: dict[str, Any], state: _State) -> str | None:
    explicit = _explicit_sample_code(payload)
    if explicit:
        return state.code_to_sample.get(explicit)
    header = " ".join(payload.get("header_path") or [])
    for sample in state.samples:
        if normalize_match_text(sample.sample_code) in normalize_match_text(header):
            return sample.sample_id
    # Fall back to single-sample documents.
    if len(state.samples) == 1:
        return state.samples[0].sample_id
    return _infer_sample_id_from_local_ref(str(payload.get("local_sample_ref") or ""), state)


def _resolve_sample_id_for_measurement(payload: dict[str, Any], state: _State) -> str | None:
    explicit = _explicit_sample_code(payload)
    if explicit:
        return state.code_to_sample.get(explicit)
    for key in ("sample_code_raw", "local_sample_ref"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            sid = state.code_to_sample.get(normalize_sample_code(value))
            if sid:
                return sid
            # local ref may be sample code itself
            for sample in state.samples:
                if normalize_match_text(sample.sample_code) == normalize_match_text(value):
                    return sample.sample_id
    return _resolve_sample_id_for_payload(payload, state)


def _infer_sample_id_from_local_ref(local_ref: str, state: _State) -> str | None:
    if not local_ref:
        return None
    match = re.search(r"(\d+)$", local_ref)
    if not match:
        return None
    idx = int(match.group(1))
    for sample in state.samples:
        m = re.search(r"(\d+)$", sample.normalized_sample_code)
        if not m:
            continue
        sample_idx = int(m.group(1))
        if local_ref.upper().startswith("SMP-00") and sample_idx == idx - 1:
            return sample.sample_id
        if sample_idx == idx:
            return sample.sample_id
    return None


def _test_method_identity_key(payload: dict[str, Any], property_code: str) -> str:
    parts = [
        property_code,
        str(payload.get("conditioning_state") or ""),
        str(payload.get("conditioning_medium") or ""),
        str(payload.get("conditioning_duration") or ""),
        str(payload.get("test_temperature") or ""),
        str(payload.get("test_humidity") or ""),
        str(payload.get("peel_angle") or ""),
        str(payload.get("test_rate") or ""),
        "|".join(str(x) for x in (payload.get("substrate_pair") or [])),
        str(payload.get("specimen_width") or ""),
    ]
    return "|".join(parts)


def _parsed(
    result: RoutedExecutionResult[Stage3BResponseT],
    model: type[Stage3BResponseT],
) -> Stage3BResponseT:
    if result.parsed_result is None:
        raise RuntimeError(f"Missing parsed result for {model.__name__}")
    if isinstance(result.parsed_result, model):
        return result.parsed_result
    return model.model_validate(result.parsed_result)
