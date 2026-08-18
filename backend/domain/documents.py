"""Knowledge-document ingestion and retrieval schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

VectorCollection = Literal[
    "literature_chunks",
    "literature_chunks_real",
    "experiment_note_chunks",
    "safety_and_method_chunks",
]
CorpusSource = Literal["synthetic", "real"]


class DocumentMetadata(BaseModel):
    """Human-supplied metadata confirmed before vector ingestion."""

    title: str = Field(min_length=1, max_length=255)
    document_type: str = Field(default="technical_note", min_length=1, max_length=50)
    collection_name: VectorCollection = "literature_chunks"
    publication_year: int | None = Field(default=None, ge=1900, le=2100)
    formulation_family: str | None = Field(default=None, max_length=100)
    substrate: str | None = Field(default=None, max_length=100)
    property_tags: list[str] = Field(default_factory=list, max_length=20)
    corpus_source: CorpusSource = "synthetic"


class DocumentChunkPreview(BaseModel):
    """One traceable text chunk shown before persistence."""

    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    token_count: int = Field(ge=1)
    text: str


class DocumentPreviewResponse(BaseModel):
    """Non-persistent parsed-document preview."""

    filename: str
    page_count: int = Field(ge=1)
    character_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    chunks: list[DocumentChunkPreview]
    warnings: list[str]


class DocumentRead(BaseModel):
    """Persisted knowledge-document metadata."""

    document_id: str
    title: str
    filename: str
    document_type: str
    collection_name: str
    publication_year: int | None
    chunk_count: int
    ingested_at: datetime


class DocumentIngestResponse(BaseModel):
    """Result of confirmed document ingestion."""

    document: DocumentRead
    replaced_existing: bool
    message: str


class DocumentListResponse(BaseModel):
    """Knowledge-document inventory."""

    total: int = Field(ge=0)
    items: list[DocumentRead]
