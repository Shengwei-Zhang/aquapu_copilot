"""Contracts for independent AI review without human-approval authority."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ReviewActorType(StrEnum):
    """Actor classes that may produce review records."""

    HUMAN = "human"
    LLM = "llm"


class AIReviewMetadata(BaseModel):
    """Private provenance for an independent AI review."""

    review_type: Literal["independent_ai_review"] = "independent_ai_review"
    review_model: str = "GPT-5.6 Thinking"
    source_workbook: str
    review_workbook: str
    review_requirements: str
    ai_review_completed: bool = True
    final_human_signoff: bool = False
    pilot_human_approved: bool = False
    data_release_status: Literal[
        "excluded_pending_human_review"
    ] = "excluded_pending_human_review"
    analysis_sandbox_ready: bool
    modeling_ready: bool = False
    created_at: datetime
    source_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    review_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    followup_completed: bool = False
    followup_entity_id: str | None = None
    followup_final_status: str | None = None


class AIReviewFollowupResolution(BaseModel):
    """Evidence-backed resolution for one AI review follow-up."""

    review_unit_id: str
    document_id: str
    entity_type: str
    entity_id: str
    final_status: Literal[
        "approved",
        "modified",
        "accepted_with_risk",
        "needs_followup",
    ]
    original_value: Any = None
    approved_value: Any = None
    change_reason: str
    review_comment: str
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
    analysis_eligibility: Literal["included", "excluded"]
    exclusion_reason: str | None = None
    modeling_eligibility: Literal["excluded"] = "excluded"
    requires_human_signoff: bool = True
    resolved_at: datetime


class AIReviewReadiness(BaseModel):
    """Separated AI-sandbox and human-release gate result."""

    status: Literal[
        "ready_for_analysis_sandbox",
        "needs_ai_review_followup",
        "ai_review_invalid",
        "not_ready_for_human_release",
    ]
    validation_passed: bool
    ai_review_gate_passed: bool
    ai_review_completed: bool = True
    final_human_signoff: bool = False
    pilot_human_approved: bool = False
    data_release_status: Literal[
        "excluded_pending_human_review"
    ] = "excluded_pending_human_review"
    analysis_sandbox_ready: bool
    modeling_ready: bool = False
    blocking_issues: list[str] = Field(default_factory=list)
    validation_failures: list[str] = Field(default_factory=list)
