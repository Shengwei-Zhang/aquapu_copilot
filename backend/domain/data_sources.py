"""Reproducible source manifests for datasets and literature."""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class DataSourceEntry(BaseModel):
    """One licensed and checksum-pinned product data source."""

    source_id: str
    kind: Literal["experiment_dataset", "literature"]
    title: str
    source_url: HttpUrl | None = None
    doi: str | None = None
    license_name: str
    redistributable: bool
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    downloaded_at: date | None = None
    local_path: Path
    field_mapping: dict[str, str] = Field(default_factory=dict)
    notes: str | None = None


class DataSourceManifest(BaseModel):
    """Versioned collection of approved data sources."""

    manifest_version: int = Field(ge=1)
    sources: list[DataSourceEntry]
