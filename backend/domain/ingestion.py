"""Schemas for review-first experiment imports."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ImportOptions(BaseModel):
    """User-selected source-to-system column mapping."""

    column_mapping: dict[str, str] = Field(default_factory=dict)


class ImportIssue(BaseModel):
    """One traceable validation or normalization message."""

    row_number: int = Field(ge=2)
    experiment_id: str | None = None
    field: str | None = None
    severity: Literal["warning", "error"]
    code: str
    message: str
    source_value: str | float | int | None = None
    normalized_value: str | float | int | None = None


class ImportRowPreview(BaseModel):
    """Normalized row shown for human review before persistence."""

    row_number: int = Field(ge=2)
    experiment_id: str | None
    normalized_data: dict[str, Any]
    issues: list[ImportIssue]
    can_import: bool


class ImportPreviewResponse(BaseModel):
    """Import preview with mapping and complete validation report."""

    filename: str
    source_columns: list[str]
    canonical_fields: list[str]
    detected_mapping: dict[str, str]
    total_rows: int = Field(ge=0)
    valid_rows: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    ready_to_import: bool
    rows: list[ImportRowPreview]


class ImportCommitResponse(BaseModel):
    """Result returned only after explicit import confirmation."""

    filename: str
    total_rows: int = Field(ge=0)
    inserted: int = Field(ge=0)
    skipped: int = Field(ge=0)
    error_count: int = Field(ge=0)
    message: str
    issues: list[ImportIssue]
