"""Stage 3C normalization and DerivedFeature contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.domain.literature_v2 import (
    LITERATURE_V2_LOCATOR_VERSION,
    ArtifactExecutionProvenance,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import MissingReason, ValueBasis
from backend.llm.routing.models import ProviderProvenance

LITERATURE_V2_STAGE3C_SCHEMA_VERSION = "literature-stage3c-v1.0"
LITERATURE_V2_STAGE3C_ARTIFACT_VERSION = "corpus-v2-stage3c-v1.0"


class UncertaintyMergeDisposition(StrEnum):
    MERGE_INTO_PLUS_MINUS = "merge_into_plus_minus"
    KEEP_SINGLE = "keep_single"
    CONFLICT = "conflict"


class SlashClassification(StrEnum):
    PAIRED_MOLE_RATIO_COMPONENTS = "paired_mole_ratio_components"
    SINGLE_MATERIAL_OVER_ZERO = "single_material_over_zero"
    AMBIGUOUS_COMPOUND = "ambiguous_compound"
    NOT_A_RATIO = "not_a_ratio"


class SlashDispositionStatus(StrEnum):
    SPLIT_PROMOTED = "split_promoted"
    QUARANTINED = "quarantined"
    SKIPPED = "skipped"


class MeasurementUncertaintyAuditRecord(BaseModel):
    audit_id: str
    document_id: str
    sample_id: str
    canonical_property_code: str
    test_method_id: str | None = None
    scalar_measurement_id: str | None = None
    plus_minus_measurement_id: str | None = None
    raw_value_text: str | None = None
    central_value: float | None = None
    uncertainty: float | None = None
    disposition: UncertaintyMergeDisposition
    kept_measurement_id: str | None = None
    dropped_measurement_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class SlashExpressionDisposition(BaseModel):
    disposition_id: str
    document_id: str
    candidate_id: str
    classification: SlashClassification
    status: SlashDispositionStatus
    material_name_raw: str | None = None
    raw_value_text: str | None = None
    left_material: str | None = None
    right_material: str | None = None
    left_value: float | None = None
    right_value: float | None = None
    sample_id: str | None = None
    split_fact_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = ""


class NormalizationRecord(BaseModel):
    normalization_id: str
    document_id: str
    entity_type: Literal[
        "formulation_fact",
        "measurement",
        "procedure_step",
        "slash_split_fact",
    ]
    entity_id: str
    sample_id: str | None = None
    canonical_field_code: str | None = None
    raw_value: float | str | None = None
    raw_unit: str | None = None
    value_basis: ValueBasis | None = None
    normalized_value: float | str | None = None
    normalized_unit: str | None = None
    normalized_basis: ValueBasis | None = None
    rule_version: str
    lineage_input_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    status: Literal["normalized", "identity", "not_normalizable", "failed"] = "normalized"


class Stage3CIssue(BaseModel):
    issue_id: str
    document_id: str
    issue_code: str
    severity: Literal["error", "warning", "info"] = "warning"
    message: str
    entity_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Stage3CArtifactMetadata(BaseModel):
    document_id: str
    source_hash: str
    stage3b_artifact_version: str
    schema_version: str = LITERATURE_V2_STAGE3C_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_version: str = LITERATURE_V2_STAGE3C_ARTIFACT_VERSION
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    routing_policy_version: str
    provider_provenance: ArtifactExecutionProvenance
    provider_runs: list[ProviderProvenance] = Field(default_factory=list)
    patent_inheritance_status: str = "patent_inheritance_real_pilot_pending"


class Stage3CUsageReport(Stage3CArtifactMetadata):
    provider_calls: int = Field(default=0, ge=0)
    real_provider_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    routes: list[str] = Field(default_factory=list)
    mock_calls: int = Field(default=0, ge=0)
    fallback_calls: int = Field(default=0, ge=0)


class Stage3CReport(Stage3CArtifactMetadata):
    status: str
    measurement_count_before_dedupe: int = Field(default=0, ge=0)
    measurement_count_after_dedupe: int = Field(default=0, ge=0)
    plus_minus_pairs_merged: int = Field(default=0, ge=0)
    slash_dispositions: dict[str, str] = Field(default_factory=dict)
    normalization_counts: dict[str, int] = Field(default_factory=dict)
    derived_feature_counts: dict[str, int] = Field(default_factory=dict)
    not_computable_counts: dict[str, int] = Field(default_factory=dict)
    formal_counts: dict[str, int] = Field(default_factory=dict)
    journal_relation_path_validated: bool = False
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class UnitBasisProposal(BaseModel):
    entity_id: str
    entity_type: str
    target_unit: str | None = None
    target_basis: ValueBasis | None = None
    convertible: bool = True
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)


class UnitBasisNormalizationResponse(BaseModel):
    proposals: list[UnitBasisProposal] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SlashExpressionProposal(BaseModel):
    candidate_id: str
    classification: SlashClassification
    left_material: str | None = None
    right_material: str | None = None
    left_value: float | None = None
    right_value: float | None = None
    accept_split: bool = False
    sample_code: str | None = None
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)


class SlashExpressionClassificationResponse(BaseModel):
    proposals: list[SlashExpressionProposal] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ChemistryDerivationAuditResponse(BaseModel):
    missing_inputs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    missing_reason: MissingReason | None = None
