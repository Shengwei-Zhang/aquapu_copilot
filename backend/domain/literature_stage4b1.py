"""Stage 4B-1 native-text heterogeneous pilot + evidence-bound LLM review contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

LITERATURE_V2_STAGE4B1_SCHEMA_VERSION = "literature-stage4b1-v1.0"
LITERATURE_V2_STAGE4B1_ARTIFACT_VERSION = "corpus-v2-stage4b1-v1.0"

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


class Stage4B1DocKind(StrEnum):
    PATENT_ZH = "patent_zh"
    THESIS_ZH = "thesis_zh"


class PreflightStatus(StrEnum):
    READY = "ready"
    UNSUPPORTED_FOR_CURRENT_PILOT = "unsupported_for_current_pilot"
    BUDGET_BLOCKED = "budget_blocked"
    FAILED = "failed"


class LLMSuggestionStatus(StrEnum):
    LLM_SUGGESTED = "llm_suggested"
    LLM_VALIDATED_PROVISIONAL = "llm_validated_provisional"
    UNRESOLVED = "unresolved"
    REJECTED_BY_VALIDATOR = "rejected_by_validator"


class NativeTextPreflightReport(BaseModel):
    document_id: str
    status: PreflightStatus
    native_text: bool = True
    ocr_required: bool = False
    ocr_status: Literal["not_required", "required_unavailable", "disabled"] = "not_required"
    page_count: int = 0
    total_native_characters: int = 0
    empty_page_indexes: list[int] = Field(default_factory=list)
    low_text_page_indexes: list[int] = Field(default_factory=list)
    critical_page_indexes: list[int] = Field(default_factory=list)
    critical_pages_ok: bool = False
    locator_available: bool = False
    provider_calls: int = 0
    estimated_billable_calls: int | None = None
    issues: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class LLMReviewSuggestion(BaseModel):
    suggestion_id: str
    document_id: str
    review_row_id: str
    entity_id: str
    entity_type: str
    suggested_decision: Literal["accept", "correct", "reject", "defer"]
    suggested_corrected_value: str | float | None = None
    suggested_corrected_unit: str | None = None
    suggested_corrected_field_code: str | None = None
    suggested_evidence_ids: list[str] = Field(default_factory=list)
    reason: str
    confidence: float = Field(ge=0, le=1)
    risk_flags: list[str] = Field(default_factory=list)
    suggestion_status: LLMSuggestionStatus = LLMSuggestionStatus.LLM_SUGGESTED
    extractor_reviewer_agree: bool | None = None
    provider_route: str | None = None
    schema_version: str = LITERATURE_V2_STAGE4B1_SCHEMA_VERSION


class Stage4B1Report(BaseModel):
    document_id: str
    document_kind: Stage4B1DocKind
    status: Literal[
        "completed",
        "failed",
        "unsupported_for_current_pilot",
        "budget_blocked",
        "budget_plan_exceeded",
        "downstream_budget_plan_exceeded",
        "partial",
    ]
    schema_version: str = LITERATURE_V2_STAGE4B1_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_STAGE4B1_ARTIFACT_VERSION
    source_hash: str
    page_count: int = 0
    total_native_characters: int = 0
    provider_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0
    mock_calls: int = 0
    fallback_calls: int = 0
    ocr_calls: int = 0
    resumed: bool = False
    resume_new_billable_calls: int | None = None
    workbook_path: str | None = None
    workbook_valid: bool | None = None
    llm_suggestion_counts: dict[str, int] = Field(default_factory=dict)
    stage_counts: dict[str, Any] = Field(default_factory=dict)
    patent_extras: dict[str, Any] = Field(default_factory=dict)
    thesis_extras: dict[str, Any] = Field(default_factory=dict)
    baseline_lit_hashes_unchanged: bool | None = None
    errors: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
