"""Compatibility schemas for v3.1.1 LLM auditing and human review."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.domain.unified_extraction_schemas import HumanReviewState


class ApiStatus(StrEnum):
    NOT_CALLED = "not_called"
    SUCCESS = "success"
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"
    RATE_LIMITED = "rate_limited"
    FAILED = "failed"


class ResponseParseStatus(StrEnum):
    NOT_RUN = "not_run"
    PASSED = "passed"
    REPAIRED = "repaired"
    FAILED = "failed"


class SchemaContractStatus(StrEnum):
    NOT_RUN = "not_run"
    PASSED = "passed"
    FAILED_LOCAL_CONTRACT = "failed_local_contract"
    FAILED_BUSINESS_VALIDATION = "failed_business_validation"


class EvidenceSufficiency(StrEnum):
    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"
    NOT_EVALUATED = "not_evaluated"


class EvidenceSupportStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    UNABLE_TO_DETERMINE = "unable_to_determine"
    NOT_EVALUATED = "not_evaluated"


class AuditVerdict(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    CORRECTED = "corrected"
    AMBIGUOUS = "ambiguous"
    UNABLE_TO_VERIFY = "unable_to_verify"
    NOT_RUN = "not_run"


class GoldValidationStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"
    NOT_APPLICABLE = "not_applicable"


class DiffBaselineStatus(StrEnum):
    LOADED = "loaded"
    MISSING = "missing"
    UNREADABLE = "unreadable"
    SCHEMA_INCOMPATIBLE = "schema_incompatible"


class DocumentCheckResult(BaseModel):
    document_id: str
    check_code: str
    passed: bool
    entity_type: str | None = None
    entity_id: str | None = None
    details: str | None = None


class RawLLMResponse(BaseModel):
    """Permissive storage contract for a provider's original JSON object."""

    model_config = ConfigDict(extra="allow")

    task_result: Any = None
    raw_label: str | None = None
    explanation: Any = None
    candidates: list[Any] = Field(default_factory=list)
    audit_verdict: str | None = None
    evidence_sufficiency: str | None = None
    evidence_support_status: str | None = None
    referenced_entity_ids: list[str] = Field(default_factory=list)
    review_queue_item_ids: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    gold_override_attempted: bool = False
    gold_assertions_passed: bool | None = None
    evidence_supported: bool | None = None
    raw_content: str | None = None


class ValidatedDomainResult(BaseModel):
    """Normalized output isolated from production literature entities."""

    normalized_data: dict[str, Any] = Field(default_factory=dict)
    rejected_fields: list[str] = Field(default_factory=list)
    unsupported_fields: list[str] = Field(default_factory=list)
    evidence_entity_ids: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    business_validation_errors: list[str] = Field(default_factory=list)
    schema_contract_status: SchemaContractStatus = SchemaContractStatus.PASSED
    review_required: bool = False


class CompactProcedureBranchResult(BaseModel):
    procedure_id: str
    branch_id: str
    branch_name: str
    shared_step_ids: list[str] = Field(default_factory=list)
    branch_step_ids: list[str] = Field(default_factory=list)
    applies_to_sample_ids: list[str] = Field(default_factory=list)
    temperature_conditions: list[str | float] = Field(default_factory=list)
    duration_conditions: list[str | float] = Field(default_factory=list)
    stirring_conditions: list[str | float] = Field(default_factory=list)
    material_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    review_required: bool = False


class AuditEvidencePacket(BaseModel):
    audit_packet_id: str
    document_id: str
    audit_scope: str
    entity_type: str
    entity_ids: list[str] = Field(default_factory=list)
    entity_count: int = Field(ge=0)
    source_pages: list[int] = Field(default_factory=list)
    source_table_ids: list[str] = Field(default_factory=list)
    source_figure_ids: list[str] = Field(default_factory=list)
    validation_summary: dict[str, Any] = Field(default_factory=dict)
    gold_assertion_summary: dict[str, Any] = Field(default_factory=dict)
    gold_assertion_samples: list[dict[str, Any]] = Field(default_factory=list)
    evidence_samples: list[dict[str, Any]] = Field(default_factory=list)
    risk_items: list[dict[str, Any]] = Field(default_factory=list)
    conflict_items: list[dict[str, Any]] = Field(default_factory=list)
    missing_items: list[dict[str, Any]] = Field(default_factory=list)
    unsupported_items: list[dict[str, Any]] = Field(default_factory=list)
    review_queue_items: list[dict[str, Any]] = Field(default_factory=list)
    deterministic_check_results: list[dict[str, Any]] = Field(
        default_factory=list
    )
    previous_llm_audit_results: list[dict[str, Any]] = Field(
        default_factory=list
    )
    prompt_version: str
    schema_version: str


class ModularAuditResult(BaseModel):
    audit_result_id: str
    audit_packet_id: str
    document_id: str
    audit_scope: str
    api_status: ApiStatus = ApiStatus.NOT_CALLED
    response_parse_status: ResponseParseStatus = ResponseParseStatus.NOT_RUN
    schema_contract_status: SchemaContractStatus = SchemaContractStatus.NOT_RUN
    evidence_sufficiency: EvidenceSufficiency = (
        EvidenceSufficiency.NOT_EVALUATED
    )
    evidence_support_status: EvidenceSupportStatus = (
        EvidenceSupportStatus.NOT_EVALUATED
    )
    audit_verdict: AuditVerdict = AuditVerdict.NOT_RUN
    gold_validation_status: GoldValidationStatus = (
        GoldValidationStatus.NOT_RUN
    )
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    referenced_entity_ids: list[str] = Field(default_factory=list)
    review_queue_item_ids: list[str] = Field(default_factory=list)
    unsupported_field_count: int = 0
    notes: str | None = None


class LLMCallRecord(BaseModel):
    request_id: str
    retry_parent_request_id: str | None = None
    provider_request_id: str | None = None
    task_type: str
    audit_scope: str | None = None
    document_id: str
    routing_policy_version: str = "ds-routing-v1.2"
    route_reason_codes: list[str] = Field(default_factory=list)
    route_override: bool = False
    override_reason: str | None = None
    expected_model: str | None = None
    actual_model: str | None = None
    thinking_mode: str
    reasoning_effort: str | None = None
    api_called: bool = False
    api_status: ApiStatus = ApiStatus.NOT_CALLED
    http_status: int | None = None
    cache_hit: bool = False
    cache_bypassed: bool = False
    billable_api_call: bool = False
    included_in_quality_metrics: bool = False
    response_parse_status: ResponseParseStatus = ResponseParseStatus.NOT_RUN
    schema_contract_status: SchemaContractStatus = SchemaContractStatus.NOT_RUN
    evidence_sufficiency: EvidenceSufficiency = (
        EvidenceSufficiency.NOT_EVALUATED
    )
    evidence_support_status: EvidenceSupportStatus = (
        EvidenceSupportStatus.NOT_EVALUATED
    )
    audit_verdict: AuditVerdict = AuditVerdict.NOT_RUN
    gold_validation_status: GoldValidationStatus = (
        GoldValidationStatus.NOT_RUN
    )
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_seconds: float = 0.0
    retry_count: int = 0
    failure_type: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


class EvaluationSnapshot(BaseModel):
    report: dict[str, Any]
    diff_rows: list[dict[str, Any]] = Field(default_factory=list)
    document_check_rows: list[dict[str, Any]] = Field(default_factory=list)
    baseline_validation_rows: list[dict[str, Any]] = Field(default_factory=list)
    review_validation_rows: list[dict[str, Any]] = Field(default_factory=list)


class ArtifactManifestEntry(BaseModel):
    artifact_id: str
    artifact_family: str
    artifact_type: str
    path: str
    schema_version: str
    routing_policy_version: str
    native_schema_version: str
    native_routing_policy_version: str
    compatible_schema_versions: list[str] = Field(default_factory=list)
    compatible_routing_policy_versions: list[str] = Field(
        default_factory=list
    )
    metadata_source: str
    metadata_verified: bool
    registered_at: str
    artifact_created_at: str | None = None
    depends_on_artifact_ids: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    status: str
    supersedes: list[str] = Field(default_factory=list)
    checksum: str
    file_exists: bool
    checksum_valid: bool


class ArtifactManifest(BaseModel):
    generated_at: str
    current_schema_version: str
    current_routing_policy_version: str
    artifacts: list[ArtifactManifestEntry] = Field(default_factory=list)
