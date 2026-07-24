"""Stage 4A.2 post-review reconciliation contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.domain.literature_stage4a import (
    LITERATURE_REVIEW_DECISIONS_VERSION,
    LITERATURE_V2_STAGE4A_ARTIFACT_VERSION,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION

LITERATURE_V2_STAGE4A2_SCHEMA_VERSION = "literature-stage4a2-v1.0"
LITERATURE_V2_STAGE4A2_ARTIFACT_VERSION = "corpus-v2-stage4a2-v1.0"
STAGE3A_PRE_REPAIR_ARTIFACT_VERSION = "corpus-v2-stage3a-v1.1"


class TestMethodReconDisposition(StrEnum):
    PATCH_EXISTING_METHOD = "patch_existing_method"
    ADD_NEW_METHOD = "add_new_method"
    METHOD_ATTRIBUTE_ONLY = "method_attribute_only"
    DUPLICATE = "duplicate"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TARGET_METHOD_REJECTED = "target_method_rejected"
    UNRESOLVED = "unresolved"


class MeasurementLinkageStatus(StrEnum):
    LINKED = "linked"
    ORPHAN_SAMPLE = "orphan_sample"
    ORPHAN_METHOD = "orphan_method"
    REJECTED_METHOD = "rejected_method"
    QUARANTINED = "quarantined"


class CandidateDuplicateAuditEntry(BaseModel):
    candidate_id: str
    file: str
    line_numbers: list[int]
    candidate_type: str | None = None
    payload_hashes: list[str] = Field(default_factory=list)
    evidence_ids: list[list[str]] = Field(default_factory=list)
    context_pack_ids: list[str | None] = Field(default_factory=list)
    identical_payload: bool
    cross_reference_only: bool = False
    resolution: Literal[
        "keep_first_migrate_rest",
        "identical_dedup",
        "validator_scope_only",
        "unresolved",
    ]


class CandidateIdMigration(BaseModel):
    old_candidate_id: str
    new_candidate_id: str
    source_file: str
    source_line: int
    reason: str
    payload_hash: str


class ReviewRebaseReport(BaseModel):
    document_id: str
    stage3c_package_hash_before: str
    stage3c_package_hash_after: str
    stage3c_unchanged: bool
    review_row_ids_unchanged: bool
    entity_ids_unchanged: bool
    evidence_ids_unchanged: bool
    requires_rereview_entity_ids: list[str] = Field(default_factory=list)
    silent_drift_detected: bool = False
    notes: list[str] = Field(default_factory=list)


class MeasurementLinkageRow(BaseModel):
    measurement_id: str
    sample_id: str | None
    test_method_id: str | None
    method_review_decision: str | None = None
    property_code: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    linkage_status: MeasurementLinkageStatus


class TestMethodReconciliationRow(BaseModel):
    missing_fact_id: str
    disposition: TestMethodReconDisposition
    target_test_method_id: str | None = None
    patch_field: str | None = None
    reviewer_value: str | float | None = None
    reviewer_unit: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    method_identity_impact: bool = False
    identity_key_before: str | None = None
    identity_key_after: str | None = None
    review_provenance: str = "human_reviewer_missing_fact"
    provider_calls: int = 0
    notes: str | None = None


class Stage4A2Report(BaseModel):
    document_id: str
    status: Literal["reconciled", "failed"]
    schema_version: str = LITERATURE_V2_STAGE4A2_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_STAGE4A2_ARTIFACT_VERSION
    stage4a_artifact_version: str = LITERATURE_V2_STAGE4A_ARTIFACT_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    review_decisions_version: str = LITERATURE_REVIEW_DECISIONS_VERSION
    stage3c_package_hash: str
    stage3c_unchanged: bool
    candidate_duplicate_groups: int = 0
    candidate_migrations: int = 0
    measurement_linkage_counts: dict[str, int] = Field(default_factory=dict)
    orphan_measurement_count: int = 0
    test_method_reconciliation_counts: dict[str, int] = Field(default_factory=dict)
    stale_derived_isolated: int = 0
    recomputed_derived: int = 0
    reviewed_reconciled_counts: dict[str, int] = Field(default_factory=dict)
    provider_calls: int = 0
    mock_calls: int = 0
    fallback_calls: int = 0
    stage4b_recommended: bool = False
    artifacts_validate_green: bool | None = None
    errors: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
