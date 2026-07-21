"""Evidence-first schemas for literature metadata and experiment extraction."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from backend.domain.enums import ComponentRole
from backend.domain.unified_extraction_schemas import ReviewState

ReviewStatus = ReviewState

ScalarOrList = str | list[str] | float | int | None


class ExtractionStatus(StrEnum):
    """Field-level extraction outcome."""

    EXTRACTED = "extracted"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    PARSE_ERROR = "parse_error"
    VALIDATION_ERROR = "validation_error"
    NEEDS_REVIEW = "needs_review"


class ExtractedField(BaseModel):
    """One value plus the exact evidence needed to audit it."""

    raw_value: ScalarOrList = None
    normalized_value: ScalarOrList = None
    raw_unit: str | None = None
    normalized_unit: str | None = None
    sample_width_mm: float | None = Field(default=None, gt=0)
    status: ExtractionStatus
    confidence: float = Field(default=0.0, ge=0, le=1)
    source_quote: str | None = None
    pdf_page_index: int | None = Field(default=None, ge=0)
    printed_page_label: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    table_id: str | None = None
    extraction_method: str
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence_and_nullability(self) -> "ExtractedField":
        if self.status == ExtractionStatus.EXTRACTED and (
            not self.source_quote
            or (self.pdf_page_index is None and self.page_number is None)
        ):
            raise ValueError("extracted fields require source_quote and a PDF page reference")
        if self.status == ExtractionStatus.NOT_FOUND and (
            self.raw_value is not None or self.normalized_value is not None
        ):
            raise ValueError("not_found fields must keep raw and normalized values null")
        return self

    @classmethod
    def not_found(cls, method: str) -> "ExtractedField":
        """Create an explicit missing field without fabricating evidence."""

        return cls(
            status=ExtractionStatus.NOT_FOUND,
            confidence=0.0,
            extraction_method=method,
        )


class DoiCandidate(BaseModel):
    """A deterministic DOI regex match and its source location."""

    value: str
    page_number: int
    source_quote: str


class LiteratureMetadataExtraction(BaseModel):
    """Review artifact containing only fields that an LLM may extract."""

    document_id: str
    title: ExtractedField
    authors: ExtractedField
    year: ExtractedField
    language: ExtractedField
    document_type: ExtractedField
    journal_or_university: ExtractedField
    doi: ExtractedField
    abstract: ExtractedField
    keywords: ExtractedField
    research_topic: ExtractedField
    polymer_system: ExtractedField
    substrate_types: ExtractedField
    target_properties: ExtractedField
    doi_candidates: list[DoiCandidate] = Field(default_factory=list)
    source_url: None = None
    access_type: None = None
    license: None = None
    prompt_version: str
    schema_version: str
    model_name: str
    review_status: ReviewStatus = ReviewStatus.PENDING
    warnings: list[str] = Field(default_factory=list)


class CandidateSection(BaseModel):
    """Locally selected page range suitable for bounded model context."""

    section_id: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    matched_keywords: list[str]
    related_table_ids: list[str] = Field(default_factory=list)
    relevance_score: float = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)


class ExperimentCandidates(BaseModel):
    """Candidate sections generated without an LLM."""

    document_id: str
    candidate_sections: list[CandidateSection]
    warnings: list[str] = Field(default_factory=list)


class EvidenceValidationResult(BaseModel):
    """Result of matching model evidence back to parsed source artifacts."""

    quote_found: bool
    page_valid: bool
    table_valid: bool
    value_supported: bool
    hallucination_suspected: bool
    warnings: list[str] = Field(default_factory=list)

    @property
    def accepted(self) -> bool:
        """Return whether evidence is sufficient for human review."""

        return (
            self.quote_found
            and self.page_valid
            and self.table_valid
            and self.value_supported
            and not self.hallucination_suspected
        )


class ExtractedComponent(BaseModel):
    """One source formulation component without inferred chemistry."""

    name_raw: str
    name_normalized: str | None = None
    abbreviation: str | None = None
    role: ComponentRole = ComponentRole.OTHER
    mass: ExtractedField | None = None
    mass_fraction: ExtractedField | None = None
    molar_amount: ExtractedField | None = None
    equivalent_weight: ExtractedField | None = None
    supplier_grade: ExtractedField | None = None
    source_pages: list[int] = Field(default_factory=list)
    source_pdf_page_indices: list[int] = Field(default_factory=list)
    source_printed_page_labels: list[str] = Field(default_factory=list)
    source_table_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class LiteratureExperimentExtraction(BaseModel):
    """One review-first experiment assembled from a bounded source context."""

    document_id: str
    source_experiment_id: ExtractedField
    experiment_name: ExtractedField
    formulation_family: ExtractedField
    substrate_a: ExtractedField
    substrate_b: ExtractedField
    components: list[ExtractedComponent] = Field(default_factory=list)
    process_conditions: dict[str, ExtractedField] = Field(default_factory=dict)
    characterization_results: dict[str, ExtractedField] = Field(default_factory=dict)
    test_conditions: dict[str, ExtractedField] = Field(default_factory=dict)
    source_table_ids: list[str] = Field(default_factory=list)
    source_section_id: str | None = None
    document_test_context_ids: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    overall_confidence: float = Field(default=0.0, ge=0, le=1)
    review_status: ReviewStatus = ReviewStatus.PENDING
    prompt_version: str
    schema_version: str
    model_name: str


class LiteratureExperimentBatch(BaseModel):
    """Structured provider response for one section or table context."""

    experiments: list[LiteratureExperimentExtraction] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ExtractionReport(BaseModel):
    """Per-document extraction accounting and validation summary."""

    document_id: str
    raw_extraction_count: int
    merged_experiment_count: int
    extracted_field_count: int
    not_found_count: int
    ambiguous_count: int
    validation_failure_count: int
    invalid_page_count: int = 0
    missing_page_reference_count: int = 0
    unsupported_component_count: int = 0
    failed_section_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class DocumentTestContext(BaseModel):
    """Deterministic document-level method context; never an approval."""

    context_id: str
    test_type: str
    source_quote: str
    pdf_page_index: int = Field(ge=0)
    printed_page_label: str | None = None
    applies_to_keywords: list[str] = Field(default_factory=list)
    inherited_fields: dict[str, ExtractedField] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    """Auditable human decision for an extraction or one of its fields."""

    extraction_id: str
    field_path: str | None = None
    status: ReviewStatus
    reviewed_by: str
    reviewed_at: str
    original_value: Any = None
    reviewed_value: Any = None
    notes: str | None = None


class ReviewDecisionRequest(BaseModel):
    """Validated API input for a human review action."""

    extraction_id: str
    field_path: str | None = None
    status: ReviewStatus
    reviewed_by: str = Field(min_length=1, max_length=100)
    original_value: Any = None
    reviewed_value: Any = None
    notes: str | None = None


class ReviewQueueStageResponse(BaseModel):
    metadata_documents: int
    experiments: int
