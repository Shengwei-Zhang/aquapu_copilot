"""Read models for the active formal-literature sample explorer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FormalLiteratureEntity(BaseModel):
    """One immutable entity projected from an active literature release."""

    entity_id: str
    entity_type: str
    document_id: str
    sample_id: str | None = None
    test_method_id: str | None = None
    canonical_field_code: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class FormalSampleSummary(BaseModel):
    """Sample-level availability summary without inferred relationships."""

    release_id: str
    document_id: str
    sample_id: str
    sample_code: str
    display_name: str
    sample_role: str | None = None
    series_ids: list[str] = Field(default_factory=list)
    review_authority: str | None = None
    formulation_fact_count: int = Field(ge=0)
    procedure_step_count: int = Field(ge=0)
    test_method_count: int = Field(ge=0)
    measurement_count: int = Field(ge=0)
    formulation_status: str
    procedure_status: str
    test_method_status: str
    measurement_status: str
    missing_statuses: list[str] = Field(default_factory=list)
    document_unassigned_formulation_count: int = Field(ge=0)
    document_unassigned_procedure_count: int = Field(ge=0)
    document_unlinked_test_method_count: int = Field(ge=0)
    quantitative_ready: bool
    all_entity_groups_present: bool


class FormalSampleDetail(BaseModel):
    """Formal entities attached to one sample by explicit release relationships."""

    summary: FormalSampleSummary
    sample: FormalLiteratureEntity
    formulation_facts: list[FormalLiteratureEntity] = Field(default_factory=list)
    procedure_steps: list[FormalLiteratureEntity] = Field(default_factory=list)
    test_methods: list[FormalLiteratureEntity] = Field(default_factory=list)
    measurements: list[FormalLiteratureEntity] = Field(default_factory=list)
    experiment_series: list[FormalLiteratureEntity] = Field(default_factory=list)


class FormalSampleListResponse(BaseModel):
    """Paginated formal Sample collection from active releases only."""

    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    active_release_count: int = Field(ge=0)
    active_document_count: int = Field(ge=0)
    items: list[FormalSampleSummary] = Field(default_factory=list)
