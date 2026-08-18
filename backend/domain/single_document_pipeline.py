"""Contracts for resumable single-document literature processing."""

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class PipelineMode(StrEnum):
    DRY_RUN = "dry-run"
    MOCK = "mock"
    REAL = "real"


class PipelineStage(StrEnum):
    PREFLIGHT = "preflight"
    INPUT_VALIDATION = "input_validation"
    PDF_PREPROCESSING = "pdf_preprocessing"
    PAGE_MAPPING = "page_mapping"
    TABLE_REGISTRATION = "table_registration"
    CANDIDATE_EXTRACTION = "candidate_extraction"
    SEMANTIC_EXTRACTION = "semantic_extraction"
    ENTITY_LINKING = "entity_linking"
    DETERMINISTIC_VALIDATION = "deterministic_validation"
    MACHINE_AUDIT = "machine_audit"
    PACKAGE_BUILD = "package_build"
    REVIEW_EXPORT = "review_export"
    REPORT_GENERATION = "report_generation"


PIPELINE_STAGES = tuple(PipelineStage)


class StageStatus(StrEnum):
    NOT_STARTED = "not_started"
    RUNNING = "running"
    PASSED = "passed"
    PASSED_WITH_WARNINGS = "passed_with_warnings"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"


PASSED_STAGE_STATUSES = {
    StageStatus.PASSED,
    StageStatus.PASSED_WITH_WARNINGS,
}


class StageExecutionRecord(BaseModel):
    stage_name: PipelineStage
    status: StageStatus = StageStatus.NOT_STARTED
    started_at: datetime | None = None
    completed_at: datetime | None = None
    input_artifacts: list[str] = Field(default_factory=list)
    output_artifacts: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0)
    cache_hit: bool = False
    billable_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    checksum: str | None = None
    input_checksum: str | None = None
    implementation: str | None = None


class PipelineUsageSummary(BaseModel):
    billable_calls: int = Field(default=0, ge=0)
    mock_calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_seconds: float = Field(default=0.0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    real_api_calls: int = Field(default=0, ge=0)


class DocumentQualityMetrics(BaseModel):
    ingestion_success: bool = False
    page_mapping_success: bool = False
    table_detection_count: int = Field(default=0, ge=0)
    table_cell_count: int = Field(default=0, ge=0)
    experiment_series_count: int = Field(default=0, ge=0)
    sample_count: int = Field(default=0, ge=0)
    measurement_count: int = Field(default=0, ge=0)
    procedure_branch_count: int = Field(default=0, ge=0)
    test_method_count: int = Field(default=0, ge=0)
    evidence_coverage: float = Field(default=0.0, ge=0, le=1)
    duplicate_primary_keys: int = Field(default=0, ge=0)
    orphan_foreign_keys: int = Field(default=0, ge=0)
    silent_fallback_count: int = Field(default=0, ge=0)
    unsupported_formal_field_count: int = Field(default=0, ge=0)
    evidence_locator_missing_for_accepted_record: int = Field(
        default=0,
        ge=0,
    )
    invalid_sample_measurement_link: int = Field(default=0, ge=0)
    critical_procedure_branch_conflict: int = Field(default=0, ge=0)
    key_table_alignment_failure: int = Field(default=0, ge=0)
    validation_issue_count: int = Field(default=0, ge=0)
    blocking_issue_count: int = Field(default=0, ge=0)
    machine_audit_verdict: str = "not_run"
    unable_to_verify: bool = False
    missing_supporting_information: bool = False
    generated_sample_ids: int = Field(default=0, ge=0)
    suspected_source_typo: int = Field(default=0, ge=0)
    partial_test_conditions: int = Field(default=0, ge=0)
    low_quality_figure: int = Field(default=0, ge=0)
    uncertain_table_orientation: int = Field(default=0, ge=0)


class DocumentQualityGateResult(BaseModel):
    document_id: str
    status: StageStatus
    passed: bool
    hard_failures: list[str] = Field(default_factory=list)
    review_queue_items: list[str] = Field(default_factory=list)
    metrics: DocumentQualityMetrics
    generated_at: datetime


class SingleDocumentRunState(BaseModel):
    schema_version: str = "single-document-pipeline-v1"
    document_id: str
    run_id: str
    mode: PipelineMode
    status: str
    current_stage: PipelineStage | None = None
    stages: list[StageExecutionRecord]
    source_pdf_checksum: str
    manifest_row_checksum: str
    pilot_checksums_before: dict[str, str]
    pilot_checksums_after: dict[str, str] = Field(default_factory=dict)
    gold_status: str = "not_available"
    provider_mode: str
    analysis_eligible: bool = False
    modeling_eligible: bool = False
    real_api_calls: int = Field(default=0, ge=0)
    created_at: datetime
    updated_at: datetime


class SingleDocumentRunResult(BaseModel):
    document_id: str
    run_id: str
    mode: PipelineMode
    status: str
    current_stage: PipelineStage | None = None
    completed_stages: list[PipelineStage] = Field(default_factory=list)
    failed_stage: PipelineStage | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    artifact_paths: dict[str, Path] = Field(default_factory=dict)
    usage_summary: PipelineUsageSummary = Field(default_factory=PipelineUsageSummary)
    quality_summary: dict[str, Any] = Field(default_factory=dict)
    resume_available: bool
    real_api_calls: int = Field(default=0, ge=0)
    source_modified: bool = False
    pilot_artifacts_modified: bool = False
    gold_status: str = "not_available"
    provider_mode: str
    analysis_eligible: bool = False
    modeling_eligible: bool = False


class RealAPIBudget(BaseModel):
    max_billable_calls: int = Field(gt=0)
    max_input_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)
