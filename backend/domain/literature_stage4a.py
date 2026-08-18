"""Stage 4A human-review workbook and reviewed-package contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.domain.literature_stage3c import (
    LITERATURE_V2_STAGE3C_ARTIFACT_VERSION,
    LITERATURE_V2_STAGE3C_SCHEMA_VERSION,
)
from backend.domain.literature_v2 import (
    LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
    LITERATURE_V2_LOCATOR_VERSION,
    LITERATURE_V2_NORMALIZATION_VERSION,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION

LITERATURE_V2_STAGE4A_SCHEMA_VERSION = "literature-stage4a-v1.0"
LITERATURE_V2_STAGE4A_ARTIFACT_VERSION = "corpus-v2-stage4a-v1.0"
LITERATURE_REVIEW_WORKBOOK_VERSION = "literature-review-workbook-v1"
LITERATURE_REVIEW_DECISIONS_VERSION = "literature-review-decisions-v1"
LITERATURE_V2_CALCULATION_VERSION = (
    "nco-oh-v1|hard-segment-mass-fraction-v1|"
    "theoretical-solids-v1|process-tr-view-v1"
)

REVIEW_DECISIONS = ("pending", "accept", "correct", "reject", "defer")

REVIEWABLE_ENTITY_TYPES = (
    "sample",
    "formulation_fact",
    "procedure_step",
    "test_method",
    "measurement",
    "derived_feature",
)

WORKBOOK_SHEETS = (
    "Review_Summary",
    "Document",
    "Samples",
    "Formulation",
    "Procedures",
    "Test_Methods",
    "Measurements",
    "Derived_Features",
    "Unresolved_Quarantined",
    "Missing_Facts",
    "Evidence_Index",
    "Field_Dictionary",
    "__Manifest",
)

MISSING_FACT_ENTITY_TYPES = (
    "sample",
    "formulation_fact",
    "procedure_step",
    "test_method",
    "measurement",
)

MISSING_FACT_DISPOSITIONS = (
    "report_missing",
    "add_candidate",
    "defer",
)

MISSING_FACT_COLUMNS = (
    "missing_fact_id",
    "entity_type",
    "sample_id",
    "test_method_id",
    "canonical_field_code",
    "raw_value",
    "raw_unit",
    "evidence_ids",
    "page",
    "table_id",
    "cell_ref",
    "header_path",
    "source_quote",
    "reviewer_comment",
    "disposition",
)

IMMUTABLE_COLUMNS = (
    "review_row_id",
    "entity_id",
    "entity_type",
    "sample_id",
    "canonical_field_code",
    "raw_value",
    "raw_unit",
    "normalized_value",
    "normalized_unit",
    "fact_origin",
    "evidence_ids",
    "source_quote",
    "page",
    "table_id",
    "cell_ref",
    "header_path",
    "validation_status",
    "normalization_status",
    "calculation_status",
    "issue_codes",
    "formula_rule_version",
)

REVIEWER_COLUMNS = (
    "review_decision",
    "corrected_value",
    "corrected_unit",
    "corrected_sample_id",
    "corrected_field_code",
    "replacement_evidence_ids",
    "reviewer_comment",
)

# Advisory LLM suggestion columns — never imported as human decisions.
LLM_SUGGESTION_COLUMNS = (
    "llm_suggested_decision",
    "llm_suggested_corrected_value",
    "llm_suggested_corrected_unit",
    "llm_suggested_corrected_field_code",
    "llm_suggested_evidence_ids",
    "llm_suggestion_reason",
    "llm_suggestion_confidence",
    "llm_suggestion_risk_flags",
    "llm_suggestion_status",
)

ENTITY_SHEET_COLUMNS = IMMUTABLE_COLUMNS + REVIEWER_COLUMNS
ENTITY_SHEET_COLUMNS_WITH_LLM = ENTITY_SHEET_COLUMNS + LLM_SUGGESTION_COLUMNS


class ReviewDecisionValue(StrEnum):
    PENDING = "pending"
    ACCEPT = "accept"
    CORRECT = "correct"
    REJECT = "reject"
    DEFER = "defer"


class ReviewEntityType(StrEnum):
    SAMPLE = "sample"
    FORMULATION_FACT = "formulation_fact"
    PROCEDURE_STEP = "procedure_step"
    TEST_METHOD = "test_method"
    MEASUREMENT = "measurement"
    DERIVED_FEATURE = "derived_feature"
    UNRESOLVED = "unresolved"
    QUARANTINED = "quarantined"


class MissingFactDisposition(StrEnum):
    REPORT_MISSING = "report_missing"
    ADD_CANDIDATE = "add_candidate"
    DEFER = "defer"


class MissingFactRecord(BaseModel):
    missing_fact_id: str
    document_id: str
    entity_type: str
    sample_id: str | None = None
    test_method_id: str | None = None
    canonical_field_code: str | None = None
    raw_value: str | float | None = None
    raw_unit: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    page: str | None = None
    table_id: str | None = None
    cell_ref: str | None = None
    header_path: str | None = None
    source_quote: str | None = None
    reviewer_comment: str | None = None
    disposition: MissingFactDisposition
    import_status: Literal[
        "recorded",
        "added_to_package",
        "issue_only",
        "deferred",
        "reported_missing_unanchored",
    ] = "recorded"
    eligible_for_reviewed_package: bool = True
    created_entity_id: str | None = None
    provenance: Literal["human_reviewer_missing_fact"] = "human_reviewer_missing_fact"
    schema_version: str = LITERATURE_REVIEW_DECISIONS_VERSION


class WorkbookManifest(BaseModel):
    document_id: str
    source_hash: str
    stage3c_artifact_hashes: dict[str, str] = Field(default_factory=dict)
    schema_version: str = LITERATURE_V2_STAGE4A_SCHEMA_VERSION
    stage3c_schema_version: str = LITERATURE_V2_STAGE3C_SCHEMA_VERSION
    stage3c_artifact_version: str = LITERATURE_V2_STAGE3C_ARTIFACT_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_contract_version: str = LITERATURE_V2_ARTIFACT_CONTRACT_VERSION
    normalization_version: str = LITERATURE_V2_NORMALIZATION_VERSION
    calculation_version: str = LITERATURE_V2_CALCULATION_VERSION
    review_export_version: str = LITERATURE_REVIEW_WORKBOOK_VERSION
    review_decisions_version: str = LITERATURE_REVIEW_DECISIONS_VERSION
    artifact_version: str = LITERATURE_V2_STAGE4A_ARTIFACT_VERSION
    generated_at: str
    workbook_content_fingerprint: str
    immutable_row_fingerprint: str
    entity_counts: dict[str, int] = Field(default_factory=dict)
    summary_counts: dict[str, int | str | bool] = Field(default_factory=dict)
    relative_source_path: str | None = None
    patent_inheritance_status: str = "patent_inheritance_real_pilot_pending"
    provider_calls: int = 0

    @field_validator("generated_at", mode="before")
    @classmethod
    def coerce_legacy_excel_timestamp(cls, value: Any) -> str:
        """Accept historical Excel serial timestamps without changing the fingerprint."""

        return str(value)


class ReviewDecisionRecord(BaseModel):
    decision_id: str
    review_row_id: str
    document_id: str
    entity_id: str
    entity_type: str
    review_decision: ReviewDecisionValue
    corrected_value: str | float | None = None
    corrected_unit: str | None = None
    corrected_sample_id: str | None = None
    corrected_field_code: str | None = None
    replacement_evidence_ids: list[str] = Field(default_factory=list)
    reviewer_comment: str | None = None
    provenance: Literal["human_reviewer", "ai_final_reviewer"] = "human_reviewer"
    schema_version: str = LITERATURE_REVIEW_DECISIONS_VERSION


class ReviewIssue(BaseModel):
    issue_id: str
    document_id: str
    issue_code: str
    severity: Literal["error", "warning", "info"] = "error"
    message: str
    review_row_id: str | None = None
    entity_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Stage4AReport(BaseModel):
    document_id: str
    status: Literal["exported", "validated", "imported", "failed"]
    schema_version: str = LITERATURE_V2_STAGE4A_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_STAGE4A_ARTIFACT_VERSION
    review_export_version: str = LITERATURE_REVIEW_WORKBOOK_VERSION
    review_decisions_version: str = LITERATURE_REVIEW_DECISIONS_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_contract_version: str = LITERATURE_V2_ARTIFACT_CONTRACT_VERSION
    normalization_version: str = LITERATURE_V2_NORMALIZATION_VERSION
    calculation_version: str = LITERATURE_V2_CALCULATION_VERSION
    source_hash: str
    stage3c_package_hash: str
    workbook_path: str | None = None
    workbook_content_fingerprint: str | None = None
    sheet_row_counts: dict[str, int] = Field(default_factory=dict)
    summary_counts: dict[str, int | str | bool] = Field(default_factory=dict)
    decision_counts: dict[str, int] = Field(default_factory=dict)
    missing_fact_counts: dict[str, int] = Field(default_factory=dict)
    reviewed_package_counts: dict[str, int] = Field(default_factory=dict)
    stale_derived_feature_ids: list[str] = Field(default_factory=list)
    provider_calls: int = 0
    database_writes: int = 0
    patent_inheritance_status: str = "patent_inheritance_real_pilot_pending"
    journal_relation_path_validated: bool = True
    stage4b_recommended: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
