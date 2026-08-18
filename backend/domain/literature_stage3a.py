"""Stage 3A evidence-bound PU fact candidate contracts.

Formal Sample / FormulationFact / ProcedureStep / TestMethod / Measurement
schemas remain strict. Stage 3A persists candidates and issues only.
"""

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
    ConditioningState,
    MissingReason,
    NormalizationStatus,
    ProcedureOperation,
    SampleRole,
    ValueBasis,
)
from backend.llm.routing.models import ProviderProvenance

LITERATURE_V2_STAGE3A_SCHEMA_VERSION = "literature-stage3a-v1.1"
LITERATURE_V2_STAGE3A_ARTIFACT_VERSION = "corpus-v2-stage3a-v1.2"


class CandidateType(StrEnum):
    SAMPLE_MENTION = "sample_mention"
    FORMULATION_FACT = "formulation_fact"
    PROCEDURE_STEP = "procedure_step"
    TEST_METHOD = "test_method"
    MEASUREMENT = "measurement"


class CandidateValidationStatus(StrEnum):
    VALIDATED = "validated"
    UNMAPPED = "unmapped"
    DROPPED = "dropped"
    QUARANTINED = "quarantined"
    CONFLICT = "conflict"
    UNRESOLVED = "unresolved"
    DUPLICATE = "duplicate"


class CandidateDisposition(StrEnum):
    MAPPED_EXISTING_FIELD = "mapped_existing_field"
    VALUE_BASIS_OR_UNIT_NOT_FIELD_CODE = "value_basis_or_unit_not_field_code"
    GENUINE_DICTIONARY_GAP = "genuine_dictionary_gap"
    EVIDENCE_VALID_BUT_UNRESOLVED = "evidence_valid_but_unresolved"
    DUPLICATE = "duplicate"
    UNSUPPORTED_NON_TARGET_FACT = "unsupported_non_target_fact"
    HALLUCINATED_OR_EVIDENCE_INVALID = "hallucinated_or_evidence_invalid"


class CandidateSourceScope(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    MIXED = "mixed"


class SampleCreationBasis(StrEnum):
    EXACT_SAMPLE_CODE = "exact_sample_code"
    TABLE_HEADER_SAMPLE = "table_header_sample"
    IMPLICIT_EXECUTED_PRODUCT = "implicit_executed_product"


class IssueCode(StrEnum):
    MISSING_EVIDENCE = "missing_evidence"
    EVIDENCE_OUT_OF_SCOPE = "evidence_out_of_scope"
    EVIDENCE_WRONG_DOCUMENT = "evidence_wrong_document"
    UNKNOWN_FIELD_CODE = "unknown_field_code"
    FIELD_DICTIONARY_MAPPING_UNRESOLVED = "field_dictionary_mapping_unresolved"
    VALUE_BASIS_NOT_FIELD_CODE = "value_basis_not_field_code"
    VALUE_NOT_IN_EVIDENCE = "value_not_in_evidence"
    NA_TOKEN_AS_VALUE = "na_token_as_value"
    SECONDARY_ONLY_SOURCE_FACT = "secondary_only_source_fact"
    FIGURE_AXIS_SOURCE = "figure_axis_source"
    INVALID_TABLE_SOURCE = "invalid_table_source"
    SAMPLE_NAME_UNANCHORED = "sample_name_unanchored"
    SAMPLE_FROM_STAGE2_HALLUCINATION = "sample_from_stage2_hallucination"
    DEPENDENCY_SAMPLE_DROPPED = "dependency_sample_dropped"
    DEPENDENCY_METHOD_MISSING = "dependency_method_missing"
    ORPHAN_MEASUREMENT = "orphan_measurement"
    CONFLICTING_SOURCE_VALUE = "conflicting_source_value"
    NUMERIC_REWRITE = "numeric_rewrite"
    CAS_SMILES_UNVERIFIED = "cas_smiles_unverified"
    DERIVED_FEATURE_FORBIDDEN = "derived_feature_forbidden"
    UNIT_CONVERSION_FORBIDDEN = "unit_conversion_forbidden"
    AGGREGATE_AS_MEASUREMENT = "aggregate_as_measurement"
    MODEL_METADATA_AS_MEASUREMENT = "model_metadata_as_measurement"
    TABLE_CELL_PROVENANCE_MISSING = "table_cell_provenance_missing"
    COVERAGE_GAP = "coverage_gap"
    SCHEMA_INVALID = "schema_invalid"
    LOCAL_REF_UNRESOLVED = "local_ref_unresolved"
    CROSS_PACK_RESOLUTION_REQUIRED = "cross_pack_resolution_required"
    ORIGIN_PACK_NOT_IN_BATCH = "origin_pack_not_in_batch"


class CoverageRowStatus(StrEnum):
    EXTRACTED = "extracted"
    HEADER = "header"
    EMPTY = "empty"
    UNRELATED = "unrelated"
    UNRESOLVED = "unresolved"
    CONSIDERED = "considered"


class Stage3AExtractorKind(StrEnum):
    SAMPLE_FORMULATION = "sample_formulation"
    PROCEDURE = "procedure"
    TEST_MEASUREMENT = "test_measurement"
    COMPLETENESS_AUDIT = "completeness_audit"


class LocalSampleMention(BaseModel):
    local_ref: str
    sample_code_raw: str | None = None
    creation_basis: SampleCreationBasis
    sample_role: SampleRole = SampleRole.UNKNOWN
    evidence_ids: list[str] = Field(min_length=1)
    source_quote: str | None = None
    review_required: bool = False
    reason: str


class LocalFormulationFact(BaseModel):
    local_ref: str
    local_sample_ref: str
    canonical_field_code: str | None = None
    unmapped_concept: str | None = None
    unmapped_reason: str | None = None
    material_name_raw: str | None = None
    raw_value: float | str | None = None
    raw_unit: str | None = None
    value_basis: ValueBasis = ValueBasis.AS_REPORTED
    missing_reason: MissingReason | None = None
    evidence_ids: list[str] = Field(min_length=1)
    table_id: str | None = None
    cell_evidence_ids: list[str] = Field(default_factory=list)
    row_header_evidence_ids: list[str] = Field(default_factory=list)
    column_header_evidence_ids: list[str] = Field(default_factory=list)
    header_path: list[str] = Field(default_factory=list)
    reason: str

    @model_validator(mode="after")
    def require_code_or_unmapped(self) -> LocalFormulationFact:
        # Out-of-list codes are rejected here (coerced to null + unmapped_concept).
        # Allowed-list membership is enforced again in Stage 3A validation.
        if self.canonical_field_code is not None:
            code = self.canonical_field_code.strip()
            if "." not in code or code.startswith(("mole_", "mol_", "monomer_")):
                self.unmapped_concept = self.unmapped_concept or code
                self.unmapped_reason = (
                    self.unmapped_reason
                    or "canonical_field_code must be an exact dictionary code or null."
                )
                self.canonical_field_code = None
        if self.canonical_field_code is None and not self.unmapped_concept:
            self.unmapped_concept = "unspecified_formulation_concept"
            self.unmapped_reason = self.unmapped_reason or "Model omitted field code and concept."
        return self


class LocalProcedureStep(BaseModel):
    local_ref: str
    local_sample_refs: list[str] = Field(default_factory=list)
    action_raw: str
    operation: ProcedureOperation | None = None
    canonical_field_code: str | None = None
    unmapped_concept: str | None = None
    unmapped_reason: str | None = None
    temperature_raw: str | None = None
    duration_raw: str | None = None
    evidence_ids: list[str] = Field(min_length=1)
    reason: str


class LocalTestMethod(BaseModel):
    local_ref: str
    property_name_raw: str
    canonical_property_code: str | None = None
    unmapped_concept: str | None = None
    unmapped_reason: str | None = None
    conditioning_state: ConditioningState = ConditioningState.UNKNOWN
    conditioning_medium: str | None = None
    conditioning_duration: str | float | None = None
    test_temperature: str | float | None = None
    test_humidity: str | float | None = None
    peel_angle: float | None = None
    specimen_width: float | None = None
    specimen_width_unit: str | None = None
    substrate_pair: list[str] = Field(default_factory=list)
    test_rate: str | None = None
    missing_conditions: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(min_length=1)
    reason: str


class LocalMeasurement(BaseModel):
    local_ref: str
    local_sample_ref: str
    local_test_method_ref: str
    property_name_raw: str
    canonical_property_code: str | None = None
    unmapped_concept: str | None = None
    unmapped_reason: str | None = None
    raw_value: float | str | None = None
    raw_unit: str | None = None
    missing_reason: MissingReason | None = None
    evidence_ids: list[str] = Field(min_length=1)
    table_id: str | None = None
    cell_evidence_ids: list[str] = Field(default_factory=list)
    row_header_evidence_ids: list[str] = Field(default_factory=list)
    column_header_evidence_ids: list[str] = Field(default_factory=list)
    header_path: list[str] = Field(default_factory=list)
    reason: str


class SampleFormulationExtractionResponse(BaseModel):
    samples: list[LocalSampleMention] = Field(default_factory=list)
    formulation_facts: list[LocalFormulationFact] = Field(default_factory=list)


class ProcedureExtractionResponse(BaseModel):
    procedure_steps: list[LocalProcedureStep] = Field(default_factory=list)


class TestMeasurementExtractionResponse(BaseModel):
    test_methods: list[LocalTestMethod] = Field(default_factory=list)
    measurements: list[LocalMeasurement] = Field(default_factory=list)


class CompletenessMiss(BaseModel):
    evidence_ids: list[str] = Field(default_factory=list)
    context_pack_id: str | None = None
    table_id: str | None = None
    row_index: int | None = Field(default=None, ge=0)
    note: str


class CompletenessAuditResponse(BaseModel):
    misses: list[CompletenessMiss] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ExtractionCandidate(BaseModel):
    candidate_id: str
    candidate_type: CandidateType
    document_id: str
    context_pack_id: str
    origin_context_pack_id: str | None = None
    supporting_context_pack_ids: list[str] = Field(default_factory=list)
    extraction_batch_id: str
    raw_payload: dict[str, Any]
    evidence_ids: list[str] = Field(min_length=1)
    source_scope: CandidateSourceScope
    validation_status: CandidateValidationStatus
    issue_codes: list[IssueCode] = Field(default_factory=list)
    disposition: CandidateDisposition | None = None
    provider_run_ids: list[str] = Field(default_factory=list)
    prompt_version: str
    schema_version: str = LITERATURE_V2_STAGE3A_SCHEMA_VERSION
    routing_policy_version: str
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_version: str = LITERATURE_V2_STAGE3A_ARTIFACT_VERSION
    local_ref: str | None = None
    depends_on_candidate_ids: list[str] = Field(default_factory=list)
    canonical_field_code: str | None = None
    unmapped_concept: str | None = None
    unmapped_reason: str | None = None
    model_field_code_raw: str | None = None
    sample_creation_basis: SampleCreationBasis | None = None
    review_required: bool = False
    stage2_context_unresolved: bool = False
    duplicate_of: str | None = None
    conflict_group_id: str | None = None
    normalization_status: NormalizationStatus = NormalizationStatus.PENDING
    table_id: str | None = None
    cell_evidence_ids: list[str] = Field(default_factory=list)
    row_header_evidence_ids: list[str] = Field(default_factory=list)
    column_header_evidence_ids: list[str] = Field(default_factory=list)
    header_path: list[str] = Field(default_factory=list)
    sequence: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def sync_origin_pack(self) -> ExtractionCandidate:
        # Unique origin is authoritative when present; never invent one when absent
        # (cross-pack quarantine leaves origin_context_pack_id=None).
        if self.origin_context_pack_id:
            self.context_pack_id = self.origin_context_pack_id
        return self


class ExtractionIssue(BaseModel):
    issue_id: str
    document_id: str
    issue_code: IssueCode
    severity: Literal["error", "warning", "info"] = "error"
    message: str
    candidate_id: str | None = None
    context_pack_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class TableRowCoverage(BaseModel):
    table_id: str
    row_index: int = Field(ge=0)
    status: CoverageRowStatus
    notes: str | None = None
    candidate_ids: list[str] = Field(default_factory=list)


class PackCoverage(BaseModel):
    context_pack_id: str
    extractor_kind: Stage3AExtractorKind
    processed: bool
    candidate_count: int = Field(default=0, ge=0)
    notes: str | None = None


class ExtractionCoverageReport(BaseModel):
    document_id: str
    schema_version: str = LITERATURE_V2_STAGE3A_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_STAGE3A_ARTIFACT_VERSION
    primary_pack_count: int = Field(ge=0)
    processed_primary_pack_count: int = Field(ge=0)
    data_table_count: int = Field(ge=0)
    table_row_coverage: list[TableRowCoverage] = Field(default_factory=list)
    pack_coverage: list[PackCoverage] = Field(default_factory=list)
    completeness_audit_ran: bool = False
    completeness_repair_count: int = Field(default=0, ge=0, le=1)
    missed_evidence_ids: list[str] = Field(default_factory=list)


class Stage3AArtifactMetadata(BaseModel):
    document_id: str
    source_hash: str
    stage2_artifact_version: str
    schema_version: str = LITERATURE_V2_STAGE3A_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_version: str = LITERATURE_V2_STAGE3A_ARTIFACT_VERSION
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    routing_policy_version: str
    provider_provenance: ArtifactExecutionProvenance
    provider_runs: list[ProviderProvenance] = Field(default_factory=list)


class Stage3AUsageReport(Stage3AArtifactMetadata):
    provider_calls: int = Field(default=0, ge=0)
    real_provider_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    routes: list[str] = Field(default_factory=list)
    maximum_full_request_tokens: int = Field(default=0, ge=0)
    soft_limit_exceeded_count: int = Field(default=0, ge=0)
    mock_calls: int = Field(default=0, ge=0)
    fallback_calls: int = Field(default=0, ge=0)


class Stage3AReport(Stage3AArtifactMetadata):
    status: str
    candidate_counts: dict[str, int] = Field(default_factory=dict)
    validated_count: int = Field(default=0, ge=0)
    unmapped_count: int = Field(default=0, ge=0)
    dropped_count: int = Field(default=0, ge=0)
    quarantined_count: int = Field(default=0, ge=0)
    conflict_count: int = Field(default=0, ge=0)
    unresolved_count: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    disposition_counts: dict[str, int] = Field(default_factory=dict)
    checkpoint_hits: int = Field(default=0, ge=0)
    completeness_repair_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_non_negative_counts(self) -> Stage3AReport:
        return self
