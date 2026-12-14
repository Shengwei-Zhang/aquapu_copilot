"""Public contracts for production literature-processing jobs and catalog reads."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.domain.literature_v2 import DocumentLanguage, DocumentType

PRODUCTION_ROUTING_PROFILES = {
    "journal-flash-plus-pro-disabled",
    "patent-pro-disabled-with-medium-inheritance-only",
    "thesis-local-projection-pro-disabled-with-medium-cross-chapter",
}

DEFAULT_PRODUCTION_ROUTING_PROFILE = {
    DocumentType.JOURNAL_ARTICLE: "journal-flash-plus-pro-disabled",
    DocumentType.PATENT: "patent-pro-disabled-with-medium-inheritance-only",
    DocumentType.MASTER_THESIS: "thesis-local-projection-pro-disabled-with-medium-cross-chapter",
    DocumentType.DOCTORAL_THESIS: "thesis-local-projection-pro-disabled-with-medium-cross-chapter",
}


class LiteratureJobStatus(StrEnum):
    PREFLIGHTING = "preflighting"
    READY = "ready"
    OCR_REQUIRED = "ocr_required"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED_FOR_BUDGET = "paused_for_budget"
    COMPLETED = "completed"
    COMPLETED_WITH_ISSUES = "completed_with_issues"
    FAILED = "failed"
    CANCELLED = "cancelled"


class LiteratureBatchStatus(StrEnum):
    READY = "ready"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    COMPLETED_WITH_ISSUES = "completed_with_issues"
    FAILED = "failed"


class LiteratureExecutionMode(StrEnum):
    MOCK_LOCAL = "mock-local"
    DEEPSEEK = "deepseek"


class LiteratureTargetStage(StrEnum):
    STAGE2 = "stage2"
    STAGE3A = "stage3a"
    STAGE3B = "stage3b"
    STAGE3C = "stage3c"
    STAGE4A = "stage4a"
    STAGE4B_AI = "stage4b_ai"


class LiteratureJobBudget(BaseModel):
    """Numeric run ceilings, enforced cumulatively unless explicitly disabled."""

    max_billable_calls: int = Field(gt=0, le=10_000)
    max_input_tokens: int = Field(gt=0, le=500_000_000)
    max_output_tokens: int = Field(gt=0, le=100_000_000)


class LiteratureBudgetStageEstimate(BaseModel):
    """Estimated remaining provider work for one requested pipeline stage."""

    stage: LiteratureTargetStage
    basis: str
    remaining_provider_units: int = Field(ge=0)
    estimated_input_tokens: int = Field(ge=0)
    configured_output_ceiling: int = Field(ge=0)


class LiteratureJobBudgetEstimate(BaseModel):
    """Task-sized cumulative budget recommendation for one persisted job."""

    schema_version: str = "literature-task-budget-estimate-v1"
    job_id: str
    document_id: str
    target_stage: LiteratureTargetStage
    current_usage: dict[str, int]
    remaining_semantic_units: int = Field(ge=0)
    structured_repair_reserve: int = Field(ge=0)
    transport_retry_reserve: int = Field(ge=0)
    stage_estimates: list[LiteratureBudgetStageEstimate]
    minimum_cumulative_budget: LiteratureJobBudget
    recommended_cumulative_budget: LiteratureJobBudget
    estimation_source: Literal["task_graph", "deepseek"] = "task_graph"
    deepseek_estimated_remaining_budget: LiteratureJobBudget | None = None
    estimation_usage: dict[str, int] = Field(default_factory=dict)
    sampled_page_numbers: list[int] = Field(default_factory=list)
    information_assessment: str | None = None
    estimation_policy: str = "task-derived-full-graph-literature-budget-v2"
    notes: list[str] = Field(default_factory=list)


class LiteratureBudgetAssessmentRequest(BaseModel):
    target_stage: LiteratureTargetStage
    confirm_real_api: bool = False


class LiteratureJobStartRequest(BaseModel):
    mode: LiteratureExecutionMode = LiteratureExecutionMode.MOCK_LOCAL
    target_stage: LiteratureTargetStage = LiteratureTargetStage.STAGE4A
    budget: LiteratureJobBudget | None = None
    enforce_cumulative_budget: bool = True
    confirm_real_api: bool = False
    confirm_ai_final_review: bool = False
    ai_final_minimum_confidence: float = Field(default=0.8, ge=0.5, le=1.0)
    routing_profile: str | None = None

    @model_validator(mode="after")
    def require_explicit_real_budget(self) -> LiteratureJobStartRequest:
        if self.mode == LiteratureExecutionMode.DEEPSEEK:
            if not self.confirm_real_api:
                raise ValueError("DeepSeek execution requires confirm_real_api=true")
            if self.budget is None:
                raise ValueError("DeepSeek execution requires a cumulative budget")
        elif not self.enforce_cumulative_budget:
            raise ValueError("Disabling cumulative budget enforcement requires DeepSeek execution")
        if self.target_stage == LiteratureTargetStage.STAGE4B_AI:
            if self.mode != LiteratureExecutionMode.DEEPSEEK:
                raise ValueError("stage4b_ai requires DeepSeek execution")
            if not self.confirm_ai_final_review:
                raise ValueError("stage4b_ai requires confirm_ai_final_review=true")
        if self.routing_profile not in {None, *PRODUCTION_ROUTING_PROFILES}:
            raise ValueError("Unknown production routing profile")
        return self


class LiteratureStageState(BaseModel):
    stage: LiteratureTargetStage
    status: str = "not_started"
    validation_status: str | None = None
    artifact_dir: str | None = None
    error: str | None = None
    progress_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    progress_phase: str | None = None
    progress_completed: int = Field(default=0, ge=0)
    progress_total: int = Field(default=0, ge=0)
    progress_unit: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class LiteratureJobRecord(BaseModel):
    schema_version: str = "literature-production-job-v1"
    job_id: str
    document_id: str
    title: str
    original_file_name: str
    source_path: str
    source_sha256: str
    manifest_path: str
    document_type: DocumentType
    language: DocumentLanguage
    status: LiteratureJobStatus
    execution_mode: LiteratureExecutionMode | None = None
    target_stage: LiteratureTargetStage | None = None
    rights_confirmed: bool = True
    native_text: bool = False
    page_count: int = Field(default=0, ge=0)
    block_count: int = Field(default=0, ge=0)
    table_count: int = Field(default=0, ge=0)
    ocr_required_page_count: int = Field(default=0, ge=0)
    ocr_blocking_page_count: int = Field(default=0, ge=0)
    native_text_page_exceptions: list[dict[str, Any]] = Field(default_factory=list)
    rag_indexed: bool = False
    stage_states: list[LiteratureStageState] = Field(default_factory=list)
    budget: LiteratureJobBudget | None = None
    # Existing persisted jobs remain fail-closed.  A caller must opt out again
    # through an explicit start/resume request before cumulative provider
    # ceilings are bypassed for a real run.
    enforce_cumulative_budget: bool = True
    routing_profile: str | None = None
    ai_final_review_delegated: bool = False
    ai_final_minimum_confidence: float = Field(default=0.8, ge=0.5, le=1.0)
    usage: dict[str, int] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None
    # Response-only registration hint. Existing persisted job files omit this
    # field and therefore retain the backward-compatible default.
    registration_disposition: str = "new"


class LiteratureJobListResponse(BaseModel):
    total: int = Field(ge=0)
    items: list[LiteratureJobRecord]


class LiteratureJobDeleteResponse(BaseModel):
    """Result of fully resetting one uploaded source and its local state."""

    schema_version: str = "literature-production-job-delete-v1"
    job_id: str
    document_id: str
    previous_status: LiteratureJobStatus
    deletion_mode: Literal["hard_delete"] = "hard_delete"
    recoverable: bool = False
    deleted_job_ids: list[str] = Field(default_factory=list)
    deleted_batch_ids: list[str] = Field(default_factory=list)
    deleted_document_ids: list[str] = Field(default_factory=list)
    removed_path_count: int = Field(default=0, ge=0)
    database_rows_deleted: dict[str, int] = Field(default_factory=dict)
    vector_collections_cleaned: list[str] = Field(default_factory=list)


class LiteratureBatchCreateRequest(BaseModel):
    """Frozen execution contract for an independently recoverable document batch."""

    job_ids: list[str] = Field(min_length=1, max_length=100)
    mode: LiteratureExecutionMode = LiteratureExecutionMode.MOCK_LOCAL
    target_stage: LiteratureTargetStage = LiteratureTargetStage.STAGE4A
    aggregate_budget: LiteratureJobBudget | None = None
    document_budgets: dict[str, LiteratureJobBudget] = Field(default_factory=dict)
    enforce_cumulative_budget: bool = True
    document_routing_profiles: dict[str, str] = Field(default_factory=dict)
    confirm_real_api: bool = False
    confirm_ai_final_review: bool = False
    ai_final_minimum_confidence: float = Field(default=0.8, ge=0.5, le=1.0)
    continue_on_document_error: bool = True

    @model_validator(mode="after")
    def validate_execution_contract(self) -> LiteratureBatchCreateRequest:
        if len(set(self.job_ids)) != len(self.job_ids):
            raise ValueError("Batch job_ids must be unique")
        if self.mode == LiteratureExecutionMode.DEEPSEEK:
            if not self.confirm_real_api:
                raise ValueError("DeepSeek batch execution requires confirm_real_api=true")
            if self.aggregate_budget is None:
                raise ValueError("DeepSeek batch execution requires an aggregate budget")
            if set(self.document_budgets) != set(self.job_ids):
                raise ValueError("DeepSeek batch requires exactly one budget per job")
            if self.document_routing_profiles and set(self.document_routing_profiles) != set(
                self.job_ids
            ):
                raise ValueError("DeepSeek batch routing profiles must cover every job")
            if any(
                profile not in PRODUCTION_ROUTING_PROFILES
                for profile in self.document_routing_profiles.values()
            ):
                raise ValueError("Unknown production routing profile")
            if self.enforce_cumulative_budget:
                totals = {
                    "max_billable_calls": sum(
                        value.max_billable_calls for value in self.document_budgets.values()
                    ),
                    "max_input_tokens": sum(
                        value.max_input_tokens for value in self.document_budgets.values()
                    ),
                    "max_output_tokens": sum(
                        value.max_output_tokens for value in self.document_budgets.values()
                    ),
                }
                for field, total in totals.items():
                    if total > getattr(self.aggregate_budget, field):
                        raise ValueError(f"Per-document {field} exceeds aggregate budget")
        elif (
            self.document_budgets
            or self.document_routing_profiles
            or self.aggregate_budget is not None
        ):
            raise ValueError("Mock-local batches do not accept provider budgets")
        elif not self.enforce_cumulative_budget:
            raise ValueError("Disabling cumulative budget enforcement requires DeepSeek execution")
        if self.target_stage == LiteratureTargetStage.STAGE4B_AI:
            if self.mode != LiteratureExecutionMode.DEEPSEEK:
                raise ValueError("stage4b_ai requires DeepSeek execution")
            if not self.confirm_ai_final_review:
                raise ValueError("stage4b_ai requires confirm_ai_final_review=true")
        return self


class LiteratureBatchItem(BaseModel):
    job_id: str
    document_id: str
    status: str = "not_started"
    quality_gate: str = "not_evaluated"
    usage: dict[str, int] = Field(default_factory=dict)
    error: str | None = None


class LiteratureBatchRecord(BaseModel):
    schema_version: str = "literature-production-batch-v1"
    batch_id: str
    status: LiteratureBatchStatus
    request: LiteratureBatchCreateRequest
    items: list[LiteratureBatchItem]
    aggregate_usage: dict[str, int] = Field(default_factory=dict)
    quality_summary: dict[str, int] = Field(default_factory=dict)
    report_path: str | None = None
    errors: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None


class LiteratureBatchListResponse(BaseModel):
    total: int = Field(ge=0)
    items: list[LiteratureBatchRecord]


class LiteratureCatalogDocument(BaseModel):
    document_id: str
    title: str | None = None
    document_type: str
    language: str
    source_sha256: str
    artifact_dir: str
    counts: dict[str, int]


class LiteratureCatalogResponse(BaseModel):
    total: int = Field(ge=0)
    totals: dict[str, int]
    items: list[LiteratureCatalogDocument]


class LiteratureFactSearchResponse(BaseModel):
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    items: list[dict[str, Any]]


class LiteratureReviewPreflightResponse(BaseModel):
    document_id: str
    workbook_sha256: str
    reference_workbook_sha256: str
    valid: bool
    decision_counts: dict[str, int] = Field(default_factory=dict)
    issue_counts: dict[str, int] = Field(default_factory=dict)
    issues: list[dict[str, Any]] = Field(default_factory=list)
    preflight_report_path: str
    provider_calls: int = 0


class LiteratureReviewImportResponse(BaseModel):
    document_id: str
    revision_id: str
    reviewed_package_sha256: str
    review_status: str
    entity_counts: dict[str, int]
    decision_counts: dict[str, int]
    unresolved_count: int = 0
    artifact_dir: str
    provider_calls: int = 0


class LiteratureAIFinalReviewRequest(BaseModel):
    """Explicit delegation of the final evidence-bound review to DeepSeek."""

    confirm_ai_final_review: bool = False
    budget: LiteratureJobBudget
    minimum_confidence: float = Field(default=0.8, ge=0.5, le=1.0)

    @model_validator(mode="after")
    def require_explicit_delegation(self) -> LiteratureAIFinalReviewRequest:
        if not self.confirm_ai_final_review:
            raise ValueError("AI final review requires confirm_ai_final_review=true")
        return self


class LiteratureAIFinalReviewResponse(BaseModel):
    document_id: str
    revision_id: str
    review_authority: Literal["ai_final_delegated"] = "ai_final_delegated"
    reviewed_package_sha256: str
    review_status: str
    entity_counts: dict[str, int]
    decision_counts: dict[str, int]
    unresolved_count: int = 0
    artifact_dir: str
    provider_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    raw_capture_count: int = 0
    human_accepted: bool = False


class LiteratureReleaseRequest(BaseModel):
    confirm_release: bool = False
    reviewer: str = Field(min_length=1, max_length=100)


class LiteratureReleaseResponse(BaseModel):
    release_id: str
    document_id: str
    status: str
    entity_count: int
    evidence_count: int
    package_sha256: str
    manifest_sha256: str
    vector_indexed_count: int
    database_writes: int
    idempotent_reuse: bool = False


class LiteratureReleaseListResponse(BaseModel):
    total: int = Field(ge=0)
    items: list[dict[str, Any]]


class LiteratureHybridSearchResponse(BaseModel):
    total: int = Field(ge=0)
    query: str
    vector_status: str
    items: list[dict[str, Any]]
