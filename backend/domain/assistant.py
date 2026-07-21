"""Schemas for evidence-grounded R&D assistant answers."""

from pydantic import BaseModel, Field

from backend.domain.enums import QueryRoute


class AssistantQueryRequest(BaseModel):
    """User question and optional explicit route override."""

    question: str = Field(min_length=3, max_length=2000)
    route: QueryRoute | None = None
    top_k: int = Field(default=6, ge=1, le=12)


class AnswerCitation(BaseModel):
    """A source quote supporting one or more answer statements."""

    source_id: str
    title: str
    source_type: str
    page_number: int | None = None
    chunk_id: str | None = None
    quote: str
    relevance_score: float = Field(ge=-1, le=1)


class AssistantQueryResponse(BaseModel):
    """Structured answer that preserves evidence categories."""

    route: QueryRoute
    conclusion: str
    experiment_evidence: list[str]
    literature_evidence: list[str]
    conflicting_or_missing_evidence: str
    suggested_verification: list[str]
    sources: list[AnswerCitation]
    insufficient_evidence: bool
    rendered_markdown: str
