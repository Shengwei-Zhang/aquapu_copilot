"""Read-only API contracts for pilot literature operations."""

from typing import Any

from pydantic import BaseModel, Field


class PilotStatusResponse(BaseModel):
    schema_version: str
    routing_policy_version: str
    document_ids: list[str]
    gold_assertions_passed: int
    gold_assertions_total: int
    pilot_machine_ready: bool
    pilot_human_approved: bool
    data_release_status: str
    primary_key_duplicates: int
    orphan_foreign_keys: int
    unsupported_field_count: int
    fallback_count: int


class DocumentReviewSummaryResponse(BaseModel):
    document_id: str
    filename: str
    check_results: list[dict[str, Any]] = Field(default_factory=list)
    p0_total: int
    p0_open: int
    review_unit_count: int
    latest_final_audit_verdict: str | None = None


class PilotReviewQueueResponse(BaseModel):
    total: int
    items: list[dict[str, Any]] = Field(default_factory=list)


class RoutingPolicyResponse(BaseModel):
    version: str
    flash_model: str
    pro_model: str
    allow_model_fallback: bool
    procedure_branch_default: dict[str, Any]
