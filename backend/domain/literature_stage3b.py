"""Stage 3B sample/entity relation resolution and evidence reconciliation contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.domain.literature_v2 import (
    LITERATURE_V2_LOCATOR_VERSION,
    ArtifactExecutionProvenance,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    SampleRelationType,
    SampleRole,
)
from backend.llm.routing.models import ProviderProvenance

LITERATURE_V2_STAGE3B_SCHEMA_VERSION = "literature-stage3b-v1.0"
LITERATURE_V2_STAGE3B_ARTIFACT_VERSION = "corpus-v2-stage3b-v1.0"


class MeasurementEvidenceCause(StrEnum):
    EXACT_VALUE_LOCATOR_MISMATCH = "exact_value_locator_mismatch"
    UNICODE_WHITESPACE_NORMALIZATION_MISMATCH = "unicode_whitespace_normalization_mismatch"
    COMPOUND_EXPRESSION_PLUS_MINUS = "compound_expression_plus_minus"
    RANGE = "range"
    INEQUALITY = "inequality"
    FOOTNOTE_SUPERSCRIPT_CONTAMINATION = "footnote_superscript_contamination"
    MULTIPLE_VALUES_IN_ONE_CELL = "multiple_values_in_one_cell"
    AGGREGATE_STATISTIC = "aggregate_statistic"
    MODEL_HALLUCINATION = "model_hallucination"
    WRONG_EVIDENCE_ANCHOR = "wrong_evidence_anchor"
    EVIDENCE_VALID_AFTER_REPAIR = "evidence_valid_after_repair"


class UncertaintyType(StrEnum):
    SD = "sd"
    SE = "se"
    CONFIDENCE_INTERVAL = "confidence_interval"
    UNRESOLVED = "unresolved"
    NONE = "none"


class MeasurementAuditDisposition(StrEnum):
    PROMOTE_MEASUREMENT = "promote_measurement"
    KEEP_UNRESOLVED = "keep_unresolved"
    QUARANTINE = "quarantine"
    AGGREGATE_STATISTIC = "aggregate_statistic"
    DROP_HALLUCINATION = "drop_hallucination"


class ResolutionStatus(StrEnum):
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    QUARANTINED = "quarantined"
    CONFLICT = "conflict"
    DROPPED = "dropped"
    PROMOTED = "promoted"


class Stage3BIssueCode(StrEnum):
    DANGLING_SAMPLE_ID = "dangling_sample_id"
    DANGLING_METHOD_ID = "dangling_method_id"
    SELF_RELATION = "self_relation"
    INHERITANCE_CYCLE = "inheritance_cycle"
    CONTRADICTORY_SAME_AS = "contradictory_same_as"
    ALIAS_COLLISION = "alias_collision"
    EXCLUSIVE_SAMPLE_ASSIGNMENT = "exclusive_sample_assignment"
    RELATION_EVIDENCE_MISSING = "relation_evidence_missing"
    MEASUREMENT_LINK_MISSING = "measurement_link_missing"
    ORPHAN_MEASUREMENT = "orphan_measurement"
    CROSS_PACK_AMBIGUOUS = "cross_pack_ambiguous"
    INHERITANCE_OVERRIDE_FORBIDDEN = "inheritance_override_forbidden"
    SECONDARY_ONLY_SOURCE = "secondary_only_source"
    PROCEDURE_UNMAPPED_RETAINED = "procedure_unmapped_retained"
    MEASUREMENT_EVIDENCE_UNRESOLVED = "measurement_evidence_unresolved"
    SCHEMA_INVALID = "schema_invalid"
    SIMILAR_BUT_DISTINCT_SAMPLE = "similar_but_distinct_sample"


class SampleRegistryEntry(BaseModel):
    sample_id: str
    document_id: str
    sample_code: str
    normalized_sample_code: str
    aliases: list[str] = Field(default_factory=list)
    series_id: str | None = None
    sample_role: SampleRole = SampleRole.UNKNOWN
    creation_basis: str
    source_candidate_ids: list[str] = Field(default_factory=list)
    identity_evidence_ids: list[str] = Field(min_length=1)
    status: ResolutionStatus = ResolutionStatus.RESOLVED


class SampleRelationEdge(BaseModel):
    relation_id: str
    document_id: str
    source_sample_id: str
    target_sample_id: str
    relation_type: SampleRelationType
    evidence_ids: list[str] = Field(min_length=1)
    source_candidate_ids: list[str] = Field(default_factory=list)
    status: ResolutionStatus = ResolutionStatus.RESOLVED
    notes: str | None = None

    @model_validator(mode="after")
    def reject_self_loop(self) -> SampleRelationEdge:
        if self.source_sample_id == self.target_sample_id:
            raise ValueError("Self relations are forbidden")
        return self


class ExperimentSeriesRecord(BaseModel):
    series_id: str
    document_id: str
    name: str
    sample_ids: list[str] = Field(default_factory=list)
    variable_name: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    source_candidate_ids: list[str] = Field(default_factory=list)


class CandidateResolutionRecord(BaseModel):
    resolution_id: str
    document_id: str
    candidate_id: str
    candidate_type: str
    status: ResolutionStatus
    disposition: str
    formal_entity_type: str | None = None
    formal_entity_id: str | None = None
    sample_id: str | None = None
    test_method_id: str | None = None
    issue_codes: list[Stage3BIssueCode] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ResolutionIssue(BaseModel):
    issue_id: str
    document_id: str
    issue_code: Stage3BIssueCode
    severity: Literal["error", "warning", "info"] = "error"
    message: str
    candidate_id: str | None = None
    sample_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class MeasurementValueAuditRecord(BaseModel):
    candidate_id: str
    cause: MeasurementEvidenceCause
    disposition: MeasurementAuditDisposition
    raw_value_text: str
    central_value: float | None = None
    uncertainty: float | None = None
    uncertainty_type: UncertaintyType = UncertaintyType.NONE
    evidence_ids: list[str] = Field(default_factory=list)
    notes: str = ""
    matched_source_text: str | None = None


class Stage3BArtifactMetadata(BaseModel):
    document_id: str
    source_hash: str
    stage2_artifact_version: str
    stage3a_artifact_version: str
    schema_version: str = LITERATURE_V2_STAGE3B_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_version: str = LITERATURE_V2_STAGE3B_ARTIFACT_VERSION
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    routing_policy_version: str
    provider_provenance: ArtifactExecutionProvenance
    provider_runs: list[ProviderProvenance] = Field(default_factory=list)
    patent_inheritance_status: str = "patent_inheritance_real_pilot_pending"


class Stage3BUsageReport(Stage3BArtifactMetadata):
    provider_calls: int = Field(default=0, ge=0)
    real_provider_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    routes: list[str] = Field(default_factory=list)
    mock_calls: int = Field(default=0, ge=0)
    fallback_calls: int = Field(default=0, ge=0)


class Stage3BReport(Stage3BArtifactMetadata):
    status: str
    sample_count_before_merge: int = Field(default=0, ge=0)
    sample_count_after_merge: int = Field(default=0, ge=0)
    experiment_series_count: int = Field(default=0, ge=0)
    relation_counts: dict[str, int] = Field(default_factory=dict)
    formal_counts: dict[str, int] = Field(default_factory=dict)
    unresolved_count: int = Field(default=0, ge=0)
    quarantined_count: int = Field(default=0, ge=0)
    conflict_count: int = Field(default=0, ge=0)
    orphan_measurement_count: int = Field(default=0, ge=0)
    cross_pack_dispositions: dict[str, str] = Field(default_factory=dict)
    measurement_audit_dispositions: dict[str, str] = Field(default_factory=dict)
    procedure_unmapped_dispositions: dict[str, str] = Field(default_factory=dict)
    journal_relation_path_validated: bool = False
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


# LLM response envelopes (model proposes; Python assigns IDs)


class ProposedAlias(BaseModel):
    sample_code: str
    alias: str
    evidence_ids: list[str] = Field(min_length=1)
    reason: str


class ProposedRelation(BaseModel):
    source_sample_code: str
    target_sample_code: str
    relation_type: SampleRelationType
    evidence_ids: list[str] = Field(min_length=1)
    reason: str


class ProposedSeries(BaseModel):
    name: str
    sample_codes: list[str] = Field(min_length=1)
    variable_name: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str


class SampleRelationResolutionResponse(BaseModel):
    aliases: list[ProposedAlias] = Field(default_factory=list)
    relations: list[ProposedRelation] = Field(default_factory=list)
    series: list[ProposedSeries] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CrossPackFactProposal(BaseModel):
    candidate_id: str
    sample_code: str | None = None
    accept: bool
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str
    split_materials: list[str] = Field(default_factory=list)


class CrossPackFactResolutionResponse(BaseModel):
    proposals: list[CrossPackFactProposal] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ProcedureDispositionProposal(BaseModel):
    candidate_id: str
    disposition: Literal[
        "map_existing_process_field",
        "process_condition_not_step",
        "test_specimen_prep",
        "not_executed_in_this_work",
        "evidence_valid_dictionary_gap",
    ]
    canonical_field_code: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str


class ProcedureDispositionResponse(BaseModel):
    proposals: list[ProcedureDispositionProposal] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class MethodMeasurementLinkProposal(BaseModel):
    measurement_candidate_id: str
    sample_code: str | None = None
    test_method_candidate_id: str | None = None
    accept: bool
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str


class MethodMeasurementLinkageResponse(BaseModel):
    proposals: list[MethodMeasurementLinkProposal] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RelationCompletenessAuditResponse(BaseModel):
    misses: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
