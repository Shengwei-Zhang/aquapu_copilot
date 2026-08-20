"""Stage 3C normalization and DerivedFeature pipeline."""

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
from backend.domain.literature_stage3c import (
    LITERATURE_V2_STAGE3C_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3C_SCHEMA_VERSION,
    ChemistryDerivationAuditResponse,
    NormalizationRecord,
    SlashExpressionClassificationResponse,
    Stage3CArtifactMetadata,
    Stage3CIssue,
    Stage3CReport,
    Stage3CUsageReport,
    UnitBasisNormalizationResponse,
    UnitBasisProposal,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.domain.unified_extraction_schemas import (
    CalculationStatus,
    CanonicalEvidenceLocator,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    FormulationFact,
    NormalizationStatus,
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
from backend.services.artifact_io import read_jsonl as _read_jsonl
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3b_validation import (
    normalize_sample_code,
    stable_id,
)
from backend.services.literature.stage3c_derived import compute_all_derived_features
from backend.services.literature.stage3c_measurement_dedupe import (
    audit_and_dedupe_measurements,
    audit_summary,
)
from backend.services.literature.stage3c_slash import (
    apply_slash_dispositions,
    classify_slash_deterministic,
)
from backend.services.literature.stage3c_units import convert_unit, decimal_to_number

Stage3CMode = Literal["dry-run", "mock-local", "real", "deterministic"]
Stage3CResponseT = TypeVar("Stage3CResponseT", bound=BaseModel)

UNIT_PROMPT_VERSION = "literature-pu-unit-basis-normalization-v1"
SLASH_PROMPT_VERSION = "literature-pu-slash-expression-classification-v1"
CHEM_PROMPT_VERSION = "literature-pu-chemistry-derivation-audit-v1"
STAGE3C_PROMPT_VERSIONS = {
    "unit_basis": UNIT_PROMPT_VERSION,
    "slash": SLASH_PROMPT_VERSION,
    "chemistry": CHEM_PROMPT_VERSION,
}
_PROMPT_FILES = {
    "unit_basis": "pu_unit_basis_normalization_v1.txt",
    "slash": "pu_slash_expression_classification_v1.txt",
    "chemistry": "pu_chemistry_derivation_audit_v1.txt",
}


class Stage3CBlockedError(ValueError):
    """Raised when Stage 3C cannot safely proceed."""


@dataclass
class Stage3CRunResult:
    report: Stage3CReport
    usage: Stage3CUsageReport
    output_dir: Path
    paths: dict[str, Path]
    package: DocumentPackage | None = None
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
            "mock_calls": self.usage.mock_calls,
            "fallback_calls": self.usage.fallback_calls,
            "measurement_count_before_dedupe": self.report.measurement_count_before_dedupe,
            "measurement_count_after_dedupe": self.report.measurement_count_after_dedupe,
            "plus_minus_pairs_merged": self.report.plus_minus_pairs_merged,
            "slash_dispositions": self.report.slash_dispositions,
            "derived_feature_counts": self.report.derived_feature_counts,
            "not_computable_counts": self.report.not_computable_counts,
            "formal_counts": self.report.formal_counts,
            "resumed": self.resumed,
            "output_dir": str(self.output_dir.relative_to(project_root))
            if self.output_dir.is_relative_to(project_root)
            else str(self.output_dir),
            "database_writes": 0,
            "patent_inheritance_status": self.report.patent_inheritance_status,
            "journal_relation_path_validated": self.report.journal_relation_path_validated,
        }


@dataclass
class _State:
    issues: list[Stage3CIssue] = field(default_factory=list)
    normalization_records: list[NormalizationRecord] = field(default_factory=list)


class Stage3CPipelineService:
    def __init__(
        self,
        settings: Settings,
        executor: RoutedExecutor | None = None,
        *,
        strict_evidence_bound_derived: bool = False,
        on_progress: Callable[[float, str, int, int, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self._executor_override = executor
        self._usage: Stage3CUsageReport | None = None
        self._provider_runs: list[Any] = []
        self._budgeted_provider: BudgetedRoutedProvider | None = None
        self._strict_evidence_bound_derived = strict_evidence_bound_derived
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
        mode: Stage3CMode,
        resume: bool = True,
        allow_real_api: bool = False,
        budget: RealAPIBudget | None = None,
        stage3b_dir: Path | None = None,
        stage3a_dir: Path | None = None,
    ) -> Stage3CRunResult:
        stage_mode = "real" if mode in {"real", "deterministic"} else "mock-local"
        stage3b_dir = stage3b_dir or (
            self.settings.literature_v2_stage3b_root / stage_mode / document_id
        )
        stage3a_dir = stage3a_dir or (
            self.settings.literature_v2_stage3a_root / stage_mode / document_id
        )
        output_dir = self._output_dir(document_id, mode)
        output_dir.mkdir(parents=True, exist_ok=True)

        validation = validate_stage3b_artifact_set(stage3b_dir)
        if not validation.get("valid"):
            raise Stage3CBlockedError(
                "Stage 3C requires valid Stage 3B artifacts: "
                + "; ".join(str(x) for x in validation.get("issues") or [])
            )
        stage3b_report = json.loads(
            (stage3b_dir / "stage3b_report.json").read_text(encoding="utf-8")
        )
        package = document_package_from_canonical_payload(
            json.loads(
                (stage3b_dir / "resolved_document_package.json").read_text(
                    encoding="utf-8"
                )
            )
        )
        self._report_progress(8.0, "Loading validated formal entities", 0, 7, "steps")
        source_hash = str(stage3b_report.get("source_hash") or package.document.sha256)
        provenance = {
            "dry-run": ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
            "mock-local": ArtifactExecutionProvenance.MOCK_LOCAL,
            "real": ArtifactExecutionProvenance.DEEPSEEK,
            "deterministic": ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
        }[mode]
        metadata = Stage3CArtifactMetadata(
            document_id=document_id,
            source_hash=source_hash,
            stage3b_artifact_version=str(
                stage3b_report.get("artifact_version") or "unknown"
            ),
            prompt_versions=STAGE3C_PROMPT_VERSIONS,
            routing_policy_version=load_routing_policy(self.settings).version,
            provider_provenance=provenance,
            patent_inheritance_status=str(
                stage3b_report.get("patent_inheritance_status")
                or "patent_inheritance_real_pilot_pending"
            ),
        )
        self._usage = Stage3CUsageReport(**metadata.model_dump())
        self._provider_runs = []
        fingerprint = self._fingerprint(document_id, source_hash, metadata, stage3b_dir)
        checkpoint_path = output_dir / "stage3c_checkpoint.json"
        checkpoint = _load_json(checkpoint_path)
        if (
            resume
            and checkpoint
            and checkpoint.get("fingerprint") == fingerprint
            and self._checkpoint_outputs_valid(checkpoint, output_dir)
        ):
            resumed = self._load_completed_result(output_dir, mode)
            if resumed is not None:
                self._report_progress(100.0, "Completed from checkpoint", 7, 7, "steps")
                return resumed

        if mode == "real":
            self._require_real_safety(allow_real_api=allow_real_api, budget=budget)
        if mode == "dry-run":
            report = Stage3CReport(
                **metadata.model_dump(),
                status="planned",
                warnings=["Dry-run performed no normalization execution."],
            )
            return self._write_outputs(
                output_dir, report, self._usage, None, _State(), [], [], [], {}
            )

        state = _State()
        executor = self._executor(mode=mode, budget=budget)
        try:
            before = len(package.measurements)
            measurements, unc_audits = audit_and_dedupe_measurements(
                document_id=document_id,
                measurements=list(package.measurements),
            )
            summary = audit_summary(unc_audits)
            self._report_progress(20.0, "Measurement uncertainty audit", 1, 7, "steps")

            sample_code_to_id = {
                normalize_sample_code(sample.sample_code): sample.sample_id
                for sample in package.samples
            }
            for sample in package.samples:
                sample_code_to_id[normalize_sample_code(sample.normalized_sample_code)] = (
                    sample.sample_id
                )

            slash_rows = _load_slash_rows(stage3a_dir, stage3b_dir, sample_code_to_id)
            slash_response = self._slash_classification(
                document_id=document_id,
                mode=mode,
                executor=executor,
                rows=slash_rows,
            )
            slash_dispositions, split_facts = apply_slash_dispositions(
                document_id=document_id,
                rows=slash_rows,
                proposals=slash_response.proposals,
                sample_code_to_id=sample_code_to_id,
            )
            self._report_progress(35.0, "Slash-expression classification", 2, 7, "steps")

            unit_response = self._unit_basis_normalization(
                document_id=document_id,
                mode=mode,
                executor=executor,
                package=package,
            )
            normalized_facts, norm_records = _apply_unit_normalization(
                document_id=document_id,
                facts=list(package.formulation_facts) + split_facts,
                proposals=unit_response.proposals,
            )
            state.normalization_records.extend(norm_records)
            self._report_progress(55.0, "Formulation unit normalization", 3, 7, "steps")
            normalized_measurements, meas_records = _normalize_measurements(
                document_id=document_id,
                measurements=measurements,
            )
            state.normalization_records.extend(meas_records)
            self._report_progress(68.0, "Measurement normalization", 4, 7, "steps")

            unresolved_proc_ids = _unresolved_procedure_candidate_ids(stage3b_dir)
            steps = [
                step
                for procedure in package.procedures
                for step in procedure.steps
            ]
            # Explicitly exclude unresolved Stage 3B procedure candidates from Tr*.
            derived = compute_all_derived_features(
                document_id=document_id,
                samples=list(package.samples),
                facts=normalized_facts,
                steps=steps,
                unresolved_procedure_candidate_ids=unresolved_proc_ids,
            )
            derived_assessment = list(derived)
            if self._strict_evidence_bound_derived:
                derived = _strict_evidence_bound_derived_features(
                    derived=derived,
                    package=package,
                )
            self._report_progress(82.0, "Derived-feature assessment", 5, 7, "steps")
            self._chemistry_audit(
                document_id=document_id,
                mode=mode,
                executor=executor,
                derived_count=len(derived),
            )
            self._report_progress(92.0, "Chemistry trace audit", 6, 7, "steps")

            # Preserve source raw values: copies already have normalized_* set.
            # Ensure original Stage 3B raw fields on non-split facts stay identical.
            source_raw = {
                fact.fact_id: (fact.raw_value, fact.raw_unit)
                for fact in package.formulation_facts
            }
            for fact in normalized_facts:
                if fact.fact_id in source_raw:
                    raw_value, raw_unit = source_raw[fact.fact_id]
                    if fact.raw_value != raw_value or fact.raw_unit != raw_unit:
                        raise Stage3CBlockedError(
                            f"Raw source fact mutated: {fact.fact_id}"
                        )

            anchors = list(package.evidence_anchors)
            anchor_ids = {anchor.evidence_id for anchor in anchors}
            for fact in split_facts:
                for evidence_id in fact.evidence_ids:
                    if evidence_id in anchor_ids:
                        continue
                    anchors.append(
                        EvidenceAnchor(
                            evidence_id=evidence_id,
                            document_id=document_id,
                            pdf_page_index=0,
                            source_quote=None,
                            evidence_method="stage3c_slash_split",
                            canonical_locator=CanonicalEvidenceLocator(
                                locator_type=EvidenceLocatorType.LOGICAL_LINE,
                                line_start=1,
                                line_end=1,
                                source_checksum=hashlib.sha256(
                                    evidence_id.encode("utf-8")
                                ).hexdigest(),
                                parse_method="stage3c",
                            ),
                        )
                    )
                    anchor_ids.add(evidence_id)
            normalized_package = package.model_copy(
                deep=True,
                update={
                    "measurements": normalized_measurements,
                    "formulation_facts": normalized_facts,
                    "derived_features": derived,
                    "evidence_anchors": anchors,
                },
            )
            self._report_progress(96.0, "Artifact reconciliation", 6, 7, "steps")

            usage = self._require_usage()
            usage.provider_runs = list(self._provider_runs)
            not_computable = [
                f for f in derived if f.calculation_status == CalculationStatus.NOT_COMPUTABLE
            ]
            computed = [
                f for f in derived if f.calculation_status == CalculationStatus.COMPUTED
            ]
            report = Stage3CReport(
                **{**metadata.model_dump(), "provider_runs": list(self._provider_runs)},
                status="normalized",
                measurement_count_before_dedupe=before,
                measurement_count_after_dedupe=len(normalized_measurements),
                plus_minus_pairs_merged=int(summary["pairs_merged"]),
                slash_dispositions={
                    row.candidate_id: row.status.value for row in slash_dispositions
                },
                normalization_counts={
                    "records": len(state.normalization_records),
                    "identity": sum(
                        1
                        for row in state.normalization_records
                        if row.status == "identity"
                    ),
                    "normalized": sum(
                        1
                        for row in state.normalization_records
                        if row.status == "normalized"
                    ),
                    "not_normalizable": sum(
                        1
                        for row in state.normalization_records
                        if row.status == "not_normalizable"
                    ),
                },
                derived_feature_counts={
                    "total": len(derived),
                    "computed": len(computed),
                    "not_computable": len(not_computable),
                },
                not_computable_counts=_count_by_code(not_computable),
                formal_counts={
                    "samples": len(normalized_package.samples),
                    "formulation_facts": len(normalized_package.formulation_facts),
                    "procedure_steps": sum(
                        len(p.steps) for p in normalized_package.procedures
                    ),
                    "test_methods": len(normalized_package.test_methods),
                    "measurements": len(normalized_package.measurements),
                    "derived_features": len(normalized_package.derived_features),
                },
                journal_relation_path_validated=bool(
                    stage3b_report.get("journal_relation_path_validated")
                ),
                warnings=[issue.message for issue in state.issues],
                errors=[],
            )
            paths = {
                "measurement_uncertainty_audit": output_dir
                / "measurement_uncertainty_audit.jsonl",
                "slash_expression_disposition": output_dir
                / "slash_expression_disposition.jsonl",
                "normalization_records": output_dir / "normalization_records.jsonl",
                "derived_features": output_dir / "derived_features.jsonl",
                **(
                    {
                        "derived_feature_assessment": output_dir
                        / "derived_feature_assessment.jsonl"
                    }
                    if self._strict_evidence_bound_derived
                    else {}
                ),
                "normalization_issues": output_dir / "normalization_issues.jsonl",
                "normalized_document_package": output_dir
                / "normalized_document_package.json",
                "usage_report": output_dir / "usage_report.json",
                "stage3c_report": output_dir / "stage3c_report.json",
            }
            result = self._write_outputs(
                output_dir,
                report,
                usage,
                normalized_package,
                state,
                unc_audits,
                slash_dispositions,
                derived,
                paths,
            )
            if self._strict_evidence_bound_derived:
                _write_jsonl_file(
                    output_dir / "derived_feature_assessment.jsonl",
                    [item.model_dump(mode="json") for item in derived_assessment],
                )
            self._write_checkpoint(checkpoint_path, fingerprint, paths)
            return result
        except Exception as exc:
            usage = self._require_usage()
            usage.failures = max(1, usage.failures)
            report = Stage3CReport(
                **metadata.model_dump(),
                status="failed",
                errors=[f"{type(exc).__name__}: {exc}"],
            )
            return self._write_outputs(
                output_dir, report, usage, None, state, [], [], [], {}
            )

    def load_report(self, document_id: str, mode: Stage3CMode) -> Stage3CRunResult:
        output_dir = self._output_dir(document_id, mode)
        report = Stage3CReport.model_validate_json(
            (output_dir / "stage3c_report.json").read_text(encoding="utf-8")
        )
        usage = Stage3CUsageReport.model_validate_json(
            (output_dir / "usage_report.json").read_text(encoding="utf-8")
        )
        package = None
        package_path = output_dir / "normalized_document_package.json"
        if package_path.is_file():
            payload = json.loads(package_path.read_text(encoding="utf-8"))
            if payload.get("document"):
                package = document_package_from_canonical_payload(payload)
        paths = {
            path.stem: path
            for path in output_dir.iterdir()
            if path.suffix in {".json", ".jsonl"}
        }
        return Stage3CRunResult(report, usage, output_dir, paths, package=package)

    def _slash_classification(
        self,
        *,
        document_id: str,
        mode: Stage3CMode,
        executor: RoutedExecutor | None,
        rows: list[dict[str, Any]],
    ) -> SlashExpressionClassificationResponse:
        if mode == "mock-local" or executor is None:
            if mode == "mock-local":
                self._require_usage().mock_calls += 1
            elif mode != "deterministic":
                raise Stage3CBlockedError("Missing Stage 3C executor.")
            return SlashExpressionClassificationResponse(
                proposals=[classify_slash_deterministic(row) for row in rows]
            )
        payload = {
            "document_id": document_id,
            "candidates": [
                {
                    "candidate_id": row["candidate_id"],
                    "raw_payload": row.get("raw_payload"),
                    "evidence_ids": row.get("evidence_ids"),
                    "stage3b_disposition": row.get("stage3b_disposition"),
                }
                for row in rows
            ],
        }
        routed = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_SLASH_EXPRESSION_CLASSIFICATION,
                complexity=TaskComplexity.COMPLEX,
                document_id=document_id,
                risk_level=RiskLevel.MEDIUM,
            ),
            prompt_name="slash",
            user_payload=payload,
            response_model=SlashExpressionClassificationResponse,
            prompt_version=SLASH_PROMPT_VERSION,
            mode=mode,
        )
        return _parsed(routed, SlashExpressionClassificationResponse)

    def _unit_basis_normalization(
        self,
        *,
        document_id: str,
        mode: Stage3CMode,
        executor: RoutedExecutor | None,
        package: DocumentPackage,
    ) -> UnitBasisNormalizationResponse:
        if mode == "mock-local" or executor is None:
            if mode == "mock-local":
                self._require_usage().mock_calls += 1
            elif mode != "deterministic":
                raise Stage3CBlockedError("Missing Stage 3C executor.")
            proposals = [
                UnitBasisProposal(
                    entity_id=fact.fact_id,
                    entity_type="formulation_fact",
                    target_unit=fact.raw_unit,
                    target_basis=ValueBasis.MOLAR
                    if fact.value_basis == ValueBasis.MOLAR
                    else fact.value_basis,
                    convertible=True,
                    reason=(
                        "mock molar/identity normalization"
                        if mode == "mock-local"
                        else "deterministic allowlist identity normalization"
                    ),
                    evidence_ids=list(fact.evidence_ids),
                )
                for fact in package.formulation_facts
            ]
            return UnitBasisNormalizationResponse(proposals=proposals)
        payload = {
            "document_id": document_id,
            "formulation_facts": [
                {
                    "fact_id": fact.fact_id,
                    "canonical_field_code": fact.canonical_field_code,
                    "raw_value": fact.raw_value,
                    "raw_unit": fact.raw_unit,
                    "value_basis": fact.value_basis.value
                    if fact.value_basis
                    else None,
                    "evidence_ids": fact.evidence_ids,
                }
                for fact in package.formulation_facts
            ],
            "measurements": [
                {
                    "measurement_id": item.measurement_id,
                    "raw_value": item.raw_value,
                    "raw_unit": item.raw_unit,
                    "canonical_property_code": item.canonical_property_code,
                    "evidence_ids": item.evidence_ids,
                }
                for item in package.measurements
            ],
        }
        routed = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_UNIT_BASIS_NORMALIZATION,
                complexity=TaskComplexity.SIMPLE,
                document_id=document_id,
                risk_level=RiskLevel.LOW,
            ),
            prompt_name="unit_basis",
            user_payload=payload,
            response_model=UnitBasisNormalizationResponse,
            prompt_version=UNIT_PROMPT_VERSION,
            mode=mode,
        )
        return _parsed(routed, UnitBasisNormalizationResponse)

    def _chemistry_audit(
        self,
        *,
        document_id: str,
        mode: Stage3CMode,
        executor: RoutedExecutor | None,
        derived_count: int,
    ) -> ChemistryDerivationAuditResponse:
        if mode == "mock-local" or executor is None:
            if mode == "mock-local":
                self._require_usage().mock_calls += 1
            elif mode != "deterministic":
                raise Stage3CBlockedError("Missing Stage 3C executor.")
            label = "mock" if mode == "mock-local" else "deterministic trace"
            return ChemistryDerivationAuditResponse(
                notes=[f"{label} audit for {derived_count} derived features"]
            )
        routed = self._execute(
            executor,
            context=TaskContext(
                task_type=TaskType.LITERATURE_CHEMISTRY_DERIVATION_AUDIT,
                complexity=TaskComplexity.COMPLEX,
                document_id=document_id,
                risk_level=RiskLevel.MEDIUM,
            ),
            prompt_name="chemistry",
            user_payload={
                "document_id": document_id,
                "derived_feature_count": derived_count,
            },
            response_model=ChemistryDerivationAuditResponse,
            prompt_version=CHEM_PROMPT_VERSION,
            mode=mode,
        )
        return _parsed(routed, ChemistryDerivationAuditResponse)

    def _execute(
        self,
        executor: RoutedExecutor,
        *,
        context: TaskContext,
        prompt_name: str,
        user_payload: dict[str, Any],
        response_model: type[Stage3CResponseT],
        prompt_version: str,
        mode: Stage3CMode,
    ) -> RoutedExecutionResult[Stage3CResponseT]:
        prompt = (
            self.settings.project_root
            / "backend"
            / "prompts"
            / "literature_v2"
            / _PROMPT_FILES[prompt_name]
        ).read_text(encoding="utf-8")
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
            schema_version=LITERATURE_V2_STAGE3C_SCHEMA_VERSION,
            allow_model_fallback=False,
        )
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
                raise Stage3CBlockedError("Real Stage 3C forbids model fallback.")
        return result

    def _executor(
        self, *, mode: Stage3CMode, budget: RealAPIBudget | None
    ) -> RoutedExecutor | None:
        if self._executor_override is not None:
            return self._executor_override
        if mode != "real":
            return None
        if budget is None:
            raise Stage3CBlockedError("Real Stage 3C requires an explicit API budget.")
        routed_settings = self.settings.model_copy(
            update={"aquapu_allow_real_api": True}
        )
        provider = BudgetedRoutedProvider(
            DeepSeekClient(routed_settings, MockLLMClient()),
            budget,
        )
        self._budgeted_provider = provider
        return create_routed_executor(routed_settings, provider=provider)

    def _require_real_safety(
        self, *, allow_real_api: bool, budget: RealAPIBudget | None
    ) -> None:
        if not allow_real_api or not self.settings.aquapu_allow_real_api:
            raise Stage3CBlockedError(
                "Real Stage 3C requires --allow-real-api and AQUAPU_ALLOW_REAL_API."
            )
        if budget is None:
            raise Stage3CBlockedError(
                "Real Stage 3C requires explicit token/call budgets."
            )
        if not self.settings.deepseek_api_key:
            raise Stage3CBlockedError("DeepSeek API key missing.")

    def _require_usage(self) -> Stage3CUsageReport:
        if self._usage is None:
            raise RuntimeError("usage report missing")
        return self._usage

    def _output_dir(self, document_id: str, mode: Stage3CMode) -> Path:
        directory = "real" if mode == "deterministic" else mode
        return self.settings.literature_v2_stage3c_root / directory / document_id

    def _fingerprint(
        self,
        document_id: str,
        source_hash: str,
        metadata: Stage3CArtifactMetadata,
        stage3b_dir: Path,
    ) -> str:
        package_hash = hashlib.sha256(
            (stage3b_dir / "resolved_document_package.json").read_bytes()
        ).hexdigest()
        payload = {
            "document_id": document_id,
            "source_hash": source_hash,
            "package_hash": package_hash,
            "schema_version": metadata.schema_version,
            "artifact_version": metadata.artifact_version,
            "prompt_versions": metadata.prompt_versions,
            "routing_policy_version": metadata.routing_policy_version,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _write_checkpoint(
        self, path: Path, fingerprint: str, artifacts: dict[str, Path]
    ) -> None:
        meta = {}
        for key, artifact in artifacts.items():
            if artifact.is_file():
                meta[key] = {
                    "path": artifact.name,
                    "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                }
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        temporary.write_text(
            json.dumps(
                {"fingerprint": fingerprint, "completed": True, "artifacts": meta},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _checkpoint_outputs_valid(
        self, checkpoint: dict[str, Any], output_dir: Path
    ) -> bool:
        for meta in (checkpoint.get("artifacts") or {}).values():
            path = output_dir / str(meta.get("path") or "")
            if not path.is_file():
                return False
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != meta.get("sha256"):
                return False
        return True

    def _load_completed_result(
        self, output_dir: Path, mode: Stage3CMode
    ) -> Stage3CRunResult | None:
        try:
            result = self.load_report(output_dir.name, mode)
        except Exception:
            return None
        if result.report.status != "normalized":
            return None
        result.resumed = True
        return result

    def _write_outputs(
        self,
        output_dir: Path,
        report: Stage3CReport,
        usage: Stage3CUsageReport,
        package: DocumentPackage | None,
        state: _State,
        unc_audits: list[Any],
        slash_dispositions: list[Any],
        derived: list[Any],
        paths: dict[str, Path],
    ) -> Stage3CRunResult:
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

        written["measurement_uncertainty_audit"] = write_jsonl(
            "measurement_uncertainty_audit.jsonl", unc_audits
        )
        written["slash_expression_disposition"] = write_jsonl(
            "slash_expression_disposition.jsonl", slash_dispositions
        )
        written["normalization_records"] = write_jsonl(
            "normalization_records.jsonl", state.normalization_records
        )
        written["derived_features"] = write_jsonl("derived_features.jsonl", derived)
        written["normalization_issues"] = write_jsonl(
            "normalization_issues.jsonl", state.issues
        )
        package_path = output_dir / "normalized_document_package.json"
        if package is not None:
            payload = canonical_document_package_payload(package)
            package_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            package_path.write_text("{}", encoding="utf-8")
        written["normalized_document_package"] = package_path
        usage_path = output_dir / "usage_report.json"
        usage_path.write_text(usage.model_dump_json(indent=2), encoding="utf-8")
        written["usage_report"] = usage_path
        report_path = output_dir / "stage3c_report.json"
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        written["stage3c_report"] = report_path
        if paths:
            written.update({key: path for key, path in paths.items() if path})
        return Stage3CRunResult(report, usage, output_dir, written, package=package)


def validate_stage3c_artifact_set(output_dir: Path) -> dict[str, Any]:
    required = {
        "measurement_uncertainty_audit.jsonl",
        "slash_expression_disposition.jsonl",
        "normalization_records.jsonl",
        "derived_features.jsonl",
        "normalized_document_package.json",
        "usage_report.json",
        "stage3c_report.json",
    }
    missing = sorted(name for name in required if not (output_dir / name).is_file())
    if missing:
        return {
            "valid": False,
            "status": "corrupt",
            "issues": [f"Missing Stage 3C artifacts: {', '.join(missing)}"],
        }
    issues: list[str] = []
    try:
        report = json.loads((output_dir / "stage3c_report.json").read_text(encoding="utf-8"))
        usage = json.loads((output_dir / "usage_report.json").read_text(encoding="utf-8"))
        package_payload = json.loads(
            (output_dir / "normalized_document_package.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        return {"valid": False, "status": "corrupt", "issues": [str(exc)]}
    if report.get("schema_version") != LITERATURE_V2_STAGE3C_SCHEMA_VERSION:
        issues.append("schema_version mismatch")
    if report.get("artifact_version") != LITERATURE_V2_STAGE3C_ARTIFACT_VERSION:
        issues.append("artifact_version mismatch")
    if usage.get("fallback_calls", 0):
        issues.append("fallback_calls must be zero")
    if package_payload and package_payload.get("document"):
        try:
            package = document_package_from_canonical_payload(package_payload)
            # No standalone ± uncertainty measurements.
            for measurement in package.measurements:
                if (
                    isinstance(measurement.raw_value, str)
                    and measurement.raw_value.strip().startswith("±")
                ):
                    issues.append(
                        f"standalone uncertainty measurement: {measurement.measurement_id}"
                    )
            first = canonical_document_package_payload(package)
            second = canonical_document_package_payload(
                document_package_from_canonical_payload(first)
            )
            if first != second:
                issues.append("canonical package round-trip mismatch")
        except Exception as exc:  # noqa: BLE001
            issues.append(f"normalized package invalid: {exc}")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _load_slash_rows(
    stage3a_dir: Path,
    stage3b_dir: Path,
    sample_code_to_id: dict[str, str],
) -> list[dict[str, Any]]:
    del sample_code_to_id
    resolutions = {
        row["candidate_id"]: row
        for row in _read_jsonl(stage3b_dir / "candidate_resolution.jsonl")
        if row.get("details", {}).get("cross_pack")
    }
    rows: list[dict[str, Any]] = []
    for row in _read_jsonl(stage3a_dir / "extraction_candidates.jsonl"):
        if row.get("candidate_id") not in resolutions:
            continue
        enriched = dict(row)
        res = resolutions[row["candidate_id"]]
        enriched["stage3b_disposition"] = res.get("disposition")
        sample_id = res.get("sample_id")
        if isinstance(sample_id, str) and sample_id:
            enriched["resolved_sample_id"] = sample_id
        # Map local_sample_ref SMP-N → WBPU/MLA-(N-1)
        local_ref = str((row.get("raw_payload") or {}).get("local_sample_ref") or "")
        match = re.search(r"(\d+)$", local_ref)
        if match and not enriched.get("resolved_sample_id"):
            idx = int(match.group(1))
            target_idx = idx - 1 if local_ref.upper().startswith("SMP-") else idx
            enriched["inferred_sample_code"] = f"WBPU/MLA-{target_idx}"
            enriched["resolved_sample_hint"] = f"WBPU/MLA-{target_idx}"
        rows.append(enriched)
    registry = {
        normalize_sample_code(str(row["sample_code"])): str(row["sample_id"])
        for row in _read_jsonl(stage3b_dir / "sample_registry.jsonl")
    }
    for row in rows:
        hint = row.get("resolved_sample_hint") or row.get("inferred_sample_code")
        if hint and not row.get("resolved_sample_id"):
            resolved = registry.get(normalize_sample_code(str(hint)))
            if resolved:
                row["resolved_sample_id"] = resolved
    return rows


def _unresolved_procedure_candidate_ids(stage3b_dir: Path) -> set[str]:
    ids: set[str] = set()
    for row in _read_jsonl(stage3b_dir / "candidate_resolution.jsonl"):
        if row.get("details", {}).get("procedure_unmapped") and row.get("status") in {
            "unresolved",
            "quarantined",
        }:
            ids.add(str(row["candidate_id"]))
    return ids


def _apply_unit_normalization(
    *,
    document_id: str,
    facts: list[FormulationFact],
    proposals: list[UnitBasisProposal],
) -> tuple[list[FormulationFact], list[NormalizationRecord]]:
    by_id = {item.entity_id: item for item in proposals}
    out: list[FormulationFact] = []
    records: list[NormalizationRecord] = []
    for fact in facts:
        proposal = by_id.get(fact.fact_id)
        target_unit = proposal.target_unit if proposal else fact.raw_unit
        target_basis = proposal.target_basis if proposal else fact.value_basis
        result = convert_unit(
            raw_value=fact.raw_value,
            raw_unit=fact.raw_unit,
            target_unit=target_unit,
        )
        if result.ok:
            status: Literal["normalized", "identity", "not_normalizable", "failed"] = (
                "identity" if result.identity else "normalized"
            )
            updated = fact.model_copy(
                update={
                    "normalized_value": decimal_to_number(result.normalized_value),
                    "normalized_unit": result.normalized_unit,
                    "value_basis": target_basis or fact.value_basis,
                    "normalization_status": NormalizationStatus.NORMALIZED
                    if status == "normalized"
                    else (
                        NormalizationStatus.NORMALIZED
                        if status == "identity"
                        else NormalizationStatus.NOT_NORMALIZABLE
                    ),
                }
            )
            # Keep raw untouched explicitly.
            updated = updated.model_copy(
                update={"raw_value": fact.raw_value, "raw_unit": fact.raw_unit}
            )
            out.append(updated)
            records.append(
                NormalizationRecord(
                    normalization_id=stable_id("NRM", fact.fact_id),
                    document_id=document_id,
                    entity_type="formulation_fact",
                    entity_id=fact.fact_id,
                    sample_id=fact.sample_id,
                    canonical_field_code=fact.canonical_field_code,
                    raw_value=_scalar_or_none(fact.raw_value),
                    raw_unit=fact.raw_unit,
                    value_basis=fact.value_basis,
                    normalized_value=_scalar_or_none(updated.normalized_value),
                    normalized_unit=updated.normalized_unit,
                    normalized_basis=updated.value_basis,
                    rule_version=result.rule_version,
                    lineage_input_ids=[fact.fact_id],
                    warnings=list(result.warnings),
                    status=status,
                )
            )
        else:
            out.append(
                fact.model_copy(
                    update={
                        "normalization_status": NormalizationStatus.NOT_NORMALIZABLE
                    }
                )
            )
            records.append(
                NormalizationRecord(
                    normalization_id=stable_id("NRM", fact.fact_id, "fail"),
                    document_id=document_id,
                    entity_type="formulation_fact",
                    entity_id=fact.fact_id,
                    sample_id=fact.sample_id,
                    canonical_field_code=fact.canonical_field_code,
                    raw_value=_scalar_or_none(fact.raw_value),
                    raw_unit=fact.raw_unit,
                    value_basis=fact.value_basis,
                    rule_version=result.rule_version,
                    lineage_input_ids=[fact.fact_id],
                    warnings=list(result.warnings),
                    status="not_normalizable",
                )
            )
    return out, records


def _normalize_measurements(
    *,
    document_id: str,
    measurements: list[Any],
) -> tuple[list[Any], list[NormalizationRecord]]:
    out = []
    records: list[NormalizationRecord] = []
    for item in measurements:
        # Keep ± raw expression; normalize only clear numeric units when present.
        if isinstance(item.raw_value, str) and "±" in item.raw_value:
            updated = item.model_copy(
                update={
                    "normalization_status": NormalizationStatus.PARTIAL,
                    "statistic": None,
                }
            )
            out.append(updated)
            records.append(
                NormalizationRecord(
                    normalization_id=stable_id("NRM", item.measurement_id),
                    document_id=document_id,
                    entity_type="measurement",
                    entity_id=item.measurement_id,
                    sample_id=item.sample_id,
                    canonical_field_code=item.canonical_property_code,
                    raw_value=item.raw_value,
                    raw_unit=item.raw_unit,
                    rule_version="measurement-plus-minus-v1",
                    lineage_input_ids=[item.measurement_id],
                    warnings=["retained_raw_plus_minus_expression"],
                    status="identity",
                )
            )
            continue
        result = convert_unit(
            raw_value=item.raw_value,
            raw_unit=item.raw_unit,
            target_unit=item.raw_unit,
        )
        updated = item.model_copy(
            update={
                "normalized_value": decimal_to_number(result.normalized_value)
                if result.ok
                else None,
                "normalized_unit": result.normalized_unit if result.ok else None,
                "normalization_status": NormalizationStatus.NORMALIZED
                if result.ok
                else NormalizationStatus.NOT_NORMALIZABLE,
                "raw_value": item.raw_value,
                "raw_unit": item.raw_unit,
                "statistic": None
                if item.uncertainty is not None
                else item.statistic,
            }
        )
        out.append(updated)
        records.append(
            NormalizationRecord(
                normalization_id=stable_id("NRM", item.measurement_id),
                document_id=document_id,
                entity_type="measurement",
                entity_id=item.measurement_id,
                sample_id=item.sample_id,
                canonical_field_code=item.canonical_property_code,
                raw_value=item.raw_value
                if isinstance(item.raw_value, (int, float, str))
                else None,
                raw_unit=item.raw_unit,
                normalized_value=updated.normalized_value
                if isinstance(updated.normalized_value, (int, float, str))
                else None,
                normalized_unit=updated.normalized_unit,
                rule_version=result.rule_version,
                lineage_input_ids=[item.measurement_id],
                warnings=list(result.warnings),
                status="identity" if result.identity else (
                    "normalized" if result.ok else "not_normalizable"
                ),
            )
        )
    return out, records


def _scalar_or_none(value: Any) -> float | str | None:
    if isinstance(value, (int, float, str)):
        return value
    return None


def _count_by_code(features: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for feature in features:
        code = feature.canonical_field_code
        counts[code] = counts.get(code, 0) + 1
    return counts


def _strict_evidence_bound_derived_features(
    *,
    derived: list[Any],
    package: DocumentPackage,
) -> list[Any]:
    """Keep only computed features with sample-specific, evidence-backed inputs."""

    facts = {fact.fact_id: fact for fact in package.formulation_facts}
    steps = {
        step.step_id: step
        for procedure in package.procedures
        for step in procedure.steps
    }
    evidence_ids = {anchor.evidence_id for anchor in package.evidence_anchors}
    retained: list[Any] = []
    for feature in derived:
        if feature.calculation_status != CalculationStatus.COMPUTED:
            continue
        input_fact_ids = list(feature.input_fact_ids)
        input_step_ids = list(feature.input_procedure_step_ids)
        if not feature.formula_version or not (input_fact_ids or input_step_ids):
            continue
        if any(input_id not in facts for input_id in input_fact_ids):
            continue
        if any(input_id not in steps for input_id in input_step_ids):
            continue
        if any(facts[input_id].sample_id != feature.sample_id for input_id in input_fact_ids):
            continue
        if any(
            not facts[input_id].evidence_ids
            or not set(facts[input_id].evidence_ids) <= evidence_ids
            for input_id in input_fact_ids
        ):
            continue
        if any(
            feature.sample_id not in steps[input_id].applies_to_sample_ids
            or not steps[input_id].evidence_ids
            or not set(steps[input_id].evidence_ids) <= evidence_ids
            for input_id in input_step_ids
        ):
            continue
        retained.append(feature)
    return retained


def _write_jsonl_file(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _parsed(
    result: RoutedExecutionResult[Stage3CResponseT],
    model: type[Stage3CResponseT],
) -> Stage3CResponseT:
    if result.parsed_result is None:
        raise RuntimeError(f"Missing parsed result for {model.__name__}")
    if isinstance(result.parsed_result, model):
        return result.parsed_result
    return model.model_validate(result.parsed_result)
