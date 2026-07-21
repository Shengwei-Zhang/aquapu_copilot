"""Schemas for traceable Markdown report generation."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from backend.domain.recommendations import RecommendationResponse

ReportType = Literal[
    "experiment_comparison",
    "formulation_optimization",
    "failure_analysis",
    "project_progress",
]


class ReportGenerateRequest(BaseModel):
    """Inputs and source selections for a deterministic report."""

    report_type: ReportType
    title: str | None = Field(default=None, max_length=255)
    experiment_ids: list[str] = Field(default_factory=list, max_length=10)
    model_ids: list[str] = Field(default_factory=list, max_length=10)
    recommendation: RecommendationResponse | None = None

    @model_validator(mode="after")
    def validate_required_sources(self) -> "ReportGenerateRequest":
        if (
            self.report_type in {"experiment_comparison", "failure_analysis"}
            and not self.experiment_ids
        ):
            msg = f"{self.report_type} requires at least one experiment ID."
            raise ValueError(msg)
        return self


class ReportRead(BaseModel):
    """Persisted report returned by the API."""

    report_id: str
    report_type: ReportType
    title: str
    created_at: datetime
    markdown_content: str
    artifact_path: str
    source_references: list[str]


class ReportSummary(BaseModel):
    """Compact Report Center inventory row."""

    report_id: str
    report_type: str
    title: str
    created_at: datetime


class ReportListResponse(BaseModel):
    """Persisted report inventory."""

    total: int = Field(ge=0)
    items: list[ReportSummary]
