"""Provider-neutral contracts for Literature Extraction V2 parse foundations."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import CanonicalEvidenceLocator
from backend.llm.routing.models import ProviderProvenance

LITERATURE_V2_SCHEMA_VERSION = "literature-v2.0"
LITERATURE_V2_ARTIFACT_VERSION = "corpus-v2"
LITERATURE_V2_LOCATOR_VERSION = "evidence-locator-v1.0"
LITERATURE_V2_ARTIFACT_CONTRACT_VERSION = "corpus-v2-artifact-v1.0"
LITERATURE_V2_PARSE_ARTIFACT_TYPE = "literature_v2_parse"
LITERATURE_V2_NORMALIZATION_VERSION = "literature-text-normalization-v1"
LITERATURE_V2_STAGE2_SCHEMA_VERSION = "literature-stage2-v1.1"
LITERATURE_V2_STAGE2_ARTIFACT_VERSION = "corpus-v2-stage2-v1.1"


class DocumentType(StrEnum):
    JOURNAL_ARTICLE = "journal_article"
    PATENT = "patent"
    MASTER_THESIS = "master_thesis"
    DOCTORAL_THESIS = "doctoral_thesis"
    SUPPORTING_INFORMATION = "supporting_information"
    REPORT = "report"
    UNKNOWN = "unknown"


class DocumentLanguage(StrEnum):
    ZH = "zh"
    EN = "en"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class SourceFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "markdown"


class ParseStatus(StrEnum):
    PENDING = "pending"
    PARSED = "parsed"
    PARTIAL = "partial"
    EMPTY = "empty"
    FAILED = "failed"
    UNSUPPORTED_ENCODING = "unsupported_encoding"


class OCRStatus(StrEnum):
    NOT_REQUIRED = "not_required"
    REQUIRED_UNAVAILABLE = "required_unavailable"
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    DISABLED = "disabled"


class PageTextSource(StrEnum):
    NATIVE = "native"
    OCR = "ocr"
    NONE = "none"


class PageQualityIssueType(StrEnum):
    EMPTY_PAGE = "empty_page"
    TOO_LITTLE_TEXT = "too_little_text"
    SUSPECTED_SCAN = "suspected_scan"
    REPLACEMENT_CHARACTERS = "replacement_characters"
    LOW_LANGUAGE_CONTENT = "low_language_content"
    FRAGMENTED_LINES = "fragmented_lines"
    DUPLICATE_HEADERS = "duplicate_headers"
    SUSPECTED_TWO_COLUMN = "suspected_two_column"
    UNSUPPORTED_ENCODING = "unsupported_encoding"
    PARSER_ERROR = "parser_error"


class ManifestStatus(StrEnum):
    PENDING = "pending"
    VALID = "valid"
    DUPLICATE = "duplicate"
    EXCLUDED_GOLD = "excluded_gold"
    MISSING = "missing"
    INVALID = "invalid"
    PARSED = "parsed"
    FAILED = "failed"


class ArtifactValidationStatus(StrEnum):
    VALID = "valid"
    VALID_LEGACY = "valid_legacy"
    INCOMPLETE = "incomplete"
    INCOMPATIBLE = "incompatible"
    CORRUPT = "corrupt"
    EXCLUDED_GOLD = "excluded_gold"


class ArtifactExecutionProvenance(StrEnum):
    LOCAL_DETERMINISTIC = "local_deterministic"
    MOCK_LOCAL = "mock_local"
    PROVIDER = "provider"
    DEEPSEEK = "deepseek"


class SectionRole(StrEnum):
    METADATA = "metadata"
    ABSTRACT = "abstract"
    INTRODUCTION_BACKGROUND = "introduction_background"
    MATERIALS = "materials"
    SAMPLE_DEFINITION = "sample_definition"
    FORMULATION = "formulation"
    SYNTHESIS_PROCEDURE = "synthesis_procedure"
    DISPERSION_PROCEDURE = "dispersion_procedure"
    COATING_BONDING_PROCEDURE = "coating_bonding_procedure"
    CURING_CONDITIONING = "curing_conditioning"
    TEST_METHOD = "test_method"
    MEASUREMENT_RESULTS = "measurement_results"
    OBSERVATION = "observation"
    DISCUSSION = "discussion"
    CONCLUSION_SECONDARY_SUMMARY = "conclusion_secondary_summary"
    PATENT_DESCRIPTION = "patent_description"
    PATENT_CLAIMS = "patent_claims"
    PATENT_EXAMPLE = "patent_example"
    PATENT_COMPARATIVE_EXAMPLE = "patent_comparative_example"
    THESIS_LITERATURE_REVIEW = "thesis_literature_review"
    THESIS_EXPERIMENTAL_CHAPTER = "thesis_experimental_chapter"
    REFERENCE = "reference"
    IRRELEVANT = "irrelevant"
    AMBIGUOUS = "ambiguous"


class ChunkCategory(StrEnum):
    DOCUMENT_METADATA = "document_metadata"
    SAMPLE_DEFINITION = "sample_definition"
    FORMULATION = "formulation"
    PROCEDURE = "procedure"
    TEST_METHOD = "test_method"
    MEASUREMENT = "measurement"
    OBSERVATION = "observation"
    TABLE = "table"
    FIGURE_CAPTION = "figure_caption"
    DISCUSSION_ONLY = "discussion_only"
    CLAIMS_ONLY = "claims_only"
    SECONDARY_SUMMARY = "secondary_summary"
    REFERENCE = "reference"
    IRRELEVANT = "irrelevant"
    AMBIGUOUS = "ambiguous"


class DocumentRelationship(StrEnum):
    MAIN_ARTICLE = "main_article"
    SUPPORTING_INFORMATION = "supporting_information"
    PATENT = "patent"
    THESIS = "thesis"


class TableCandidateType(StrEnum):
    DATA_TABLE = "data_table"
    FIGURE_AXIS = "figure_axis"
    LAYOUT_NOISE = "layout_noise"
    UNCERTAIN = "uncertain"


class TablePurpose(StrEnum):
    FORMULATION = "formulation"
    SAMPLE_DEFINITION = "sample_definition"
    PROCEDURE = "procedure"
    TEST_CONDITION = "test_condition"
    MEASUREMENT = "measurement"
    UNRELATED = "unrelated"
    UNRESOLVED = "unresolved"


class ContextPackScope(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    REVIEW = "review"


class BlockType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    TABLE_CAPTION = "table_caption"
    FIGURE_CAPTION = "figure_caption"
    FOOTNOTE = "footnote"
    HEADER = "header"
    FOOTER = "footer"
    PAGE_NUMBER = "page_number"
    CLAIMS = "claims"
    EXAMPLE = "example"
    COMPARATIVE_EXAMPLE = "comparative_example"
    PREPARATION_EXAMPLE = "preparation_example"
    CODE_BLOCK = "code_block"
    UNKNOWN = "unknown"


class PaginationStatus(StrEnum):
    AVAILABLE = "available"
    LOGICAL = "logical"
    UNAVAILABLE = "unavailable"


class TextCorrection(BaseModel):
    document_id: str
    page_index: int | None = Field(default=None, ge=0)
    block_id: str | None = None
    correction_type: str
    before: str
    after: str
    rule_version: str


class PageQualityMetrics(BaseModel):
    native_char_count: int = Field(default=0, ge=0)
    replacement_character_ratio: float = Field(default=0.0, ge=0, le=1)
    alphanumeric_or_cjk_ratio: float = Field(default=0.0, ge=0, le=1)
    whitespace_ratio: float = Field(default=0.0, ge=0, le=1)
    short_line_ratio: float = Field(default=0.0, ge=0, le=1)
    fragmented_line_ratio: float = Field(default=0.0, ge=0, le=1)
    duplicate_line_ratio: float = Field(default=0.0, ge=0, le=1)
    suspicious_symbol_ratio: float = Field(default=0.0, ge=0, le=1)
    estimated_column_count: int = Field(default=1, ge=0, le=8)
    has_text: bool = False
    likely_scanned: bool = False
    likely_garbled: bool = False
    likely_two_column: bool = False


class PageQualityIssue(BaseModel):
    issue_type: PageQualityIssueType
    message: str
    metric_name: str | None = None
    observed_value: float | int | bool | None = None
    threshold: float | int | bool | None = None


class OCRDecision(BaseModel):
    required: bool = False
    reason: str | None = None
    adapter_available: bool = False
    attempted: bool = False
    status: OCRStatus = OCRStatus.NOT_REQUIRED
    selected_source: PageTextSource = PageTextSource.NATIVE
    confidence: float | None = Field(default=None, ge=0, le=1)
    warnings: list[str] = Field(default_factory=list)


class CorpusManifestEntry(BaseModel):
    """One human-maintainable source row; paths are always corpus-relative."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(pattern=r"^[A-Z][A-Z0-9_-]{2,63}$")
    original_file_name: str = Field(min_length=1, max_length=500)
    relative_path: str
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    file_size_bytes: int = Field(ge=0)
    language: DocumentLanguage = DocumentLanguage.UNKNOWN
    document_type: DocumentType = DocumentType.UNKNOWN
    parent_document_id: str | None = None
    has_supporting_information: bool = False
    is_scanned: bool = False
    gold_candidate: bool = False
    priority: int = Field(default=0, ge=0)
    status: ManifestStatus = ManifestStatus.PENDING
    classification_confidence: float | None = Field(default=None, ge=0, le=1)
    classification_reason: str | None = None
    notes: str | None = None
    schema_version: str = LITERATURE_V2_SCHEMA_VERSION
    duplicate_of: str | None = None
    source_format: SourceFormat
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        return _relative_posix_path(value)

    @field_validator("original_file_name")
    @classmethod
    def validate_file_name(cls, value: str) -> str:
        if PurePosixPath(value.replace("\\", "/")).name != value.replace("\\", "/"):
            raise ValueError("original_file_name must not contain a directory")
        return value

    @field_validator("discovered_at")
    @classmethod
    def validate_discovered_at(cls, value: datetime) -> datetime:
        return _aware_datetime(value)


class SourceDocument(BaseModel):
    document_id: str
    original_file_name: str
    relative_path: str
    source_format: SourceFormat
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    file_size_bytes: int = Field(ge=0)
    language: DocumentLanguage = DocumentLanguage.UNKNOWN
    document_type: DocumentType = DocumentType.UNKNOWN
    parent_document_id: str | None = None
    schema_version: str = LITERATURE_V2_SCHEMA_VERSION

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        return _relative_posix_path(value)


class DocumentProfile(BaseModel):
    document_id: str
    document_type: DocumentType = DocumentType.UNKNOWN
    language: DocumentLanguage = DocumentLanguage.UNKNOWN
    title: str | None = None
    authors_or_inventors: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1500, le=2200)
    doi: str | None = None
    patent_number: str | None = None
    institution: str | None = None
    journal_or_assignee: str | None = None
    page_count: int = Field(default=0, ge=0)
    source_hash: str
    profile_confidence: float = Field(default=0.0, ge=0, le=1)
    profile_evidence_ids: list[str] = Field(default_factory=list)


class SourcePage(BaseModel):
    document_id: str
    source_page_id: str | None = None
    page_index: int | None = Field(default=None, ge=0)
    printed_page_label: str | None = None
    pagination_status: PaginationStatus = PaginationStatus.AVAILABLE
    native_text: str = ""
    ocr_text: str | None = None
    selected_text: str = ""
    selected_text_source: PageTextSource = PageTextSource.NONE
    cleaned_text: str = ""
    width: float | None = Field(default=None, ge=0)
    height: float | None = Field(default=None, ge=0)
    native_char_count: int = Field(default=0, ge=0)
    ocr_char_count: int = Field(default=0, ge=0)
    quality_metrics: PageQualityMetrics = Field(default_factory=PageQualityMetrics)
    quality_issues: list[PageQualityIssue] = Field(default_factory=list)
    ocr_decision: OCRDecision = Field(default_factory=OCRDecision)
    parse_status: ParseStatus = ParseStatus.PENDING
    source_checksum: str

    @property
    def page_number(self) -> int | None:
        """Return a one-based display page without changing the stored locator."""

        return self.page_index + 1 if self.page_index is not None else None


class SourceBlock(BaseModel):
    block_id: str
    document_id: str
    page_index: int | None = Field(default=None, ge=0)
    section_id: str | None = None
    block_type: BlockType = BlockType.UNKNOWN
    reading_order: int = Field(ge=0)
    raw_text: str
    cleaned_text: str
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    previous_block_id: str | None = None
    next_block_id: str | None = None
    parent_block_id: str | None = None
    source_text_kind: PageTextSource = PageTextSource.NATIVE
    quality_issues: list[PageQualityIssue] = Field(default_factory=list)
    source_checksum: str
    style_name: str | None = None
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)


class SourceTableCell(BaseModel):
    cell_id: str
    table_id: str
    document_id: str
    page_index: int | None = Field(default=None, ge=0)
    row_index: int = Field(ge=0)
    column_index: int = Field(ge=0)
    raw_text: str
    cleaned_text: str
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    source_checksum: str


class SourceTable(BaseModel):
    table_id: str
    document_id: str
    page_index: int | None = Field(default=None, ge=0)
    source_page_id: str | None = None
    pdf_page_index: int | None = Field(default=None, ge=0)
    block_id: str | None = None
    caption: str | None = None
    caption_bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    caption_evidence_id: str | None = None
    cells: list[SourceTableCell] = Field(default_factory=list)
    row_count: int = Field(default=0, ge=0)
    column_count: int = Field(default=0, ge=0)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    header_row_count: int = Field(default=0, ge=0)
    continuation_group_id: str | None = None
    is_cross_page_continuation: bool = False
    candidate_origin: str = "pymupdf_find_tables"
    review_issues: list[str] = Field(default_factory=list)
    extraction_method: str
    source_checksum: str


class ParseRunSummary(BaseModel):
    document_id: str
    parser_name: str
    parser_version: str
    source_checksum: str
    status: ParseStatus
    page_count: int = Field(default=0, ge=0)
    block_count: int = Field(default=0, ge=0)
    table_count: int = Field(default=0, ge=0)
    correction_count: int = Field(default=0, ge=0)
    ocr_required_page_count: int = Field(default=0, ge=0)
    failed_page_count: int = Field(default=0, ge=0)
    started_at: datetime
    completed_at: datetime

    @field_validator("started_at", "completed_at")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        return _aware_datetime(value)


class CorpusInventorySummary(BaseModel):
    corpus_name: str
    corpus_root: str
    manifest_path: str
    total_entries: int = Field(default=0, ge=0)
    valid_entries: int = Field(default=0, ge=0)
    duplicate_entries: int = Field(default=0, ge=0)
    excluded_gold_entries: int = Field(default=0, ge=0)
    missing_entries: int = Field(default=0, ge=0)
    invalid_entries: int = Field(default=0, ge=0)
    proposed_entries: int = Field(default=0, ge=0)
    by_document_type: dict[str, int] = Field(default_factory=dict)
    by_language: dict[str, int] = Field(default_factory=dict)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    warnings: list[str] = Field(default_factory=list)

    @field_validator("corpus_root", "manifest_path")
    @classmethod
    def validate_report_path(cls, value: str) -> str:
        return _relative_posix_path(value)

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value: datetime) -> datetime:
        return _aware_datetime(value)


class ParseOptions(BaseModel):
    enable_ocr: bool = False
    normalize_full_width: bool = True
    preserve_native_text: bool = True
    preserve_ocr_text: bool = True


class ParsedDocumentArtifact(BaseModel):
    source_document: SourceDocument
    profile: DocumentProfile
    pages: list[SourcePage]
    blocks: list[SourceBlock]
    tables: list[SourceTable]
    corrections: list[TextCorrection]
    summary: ParseRunSummary
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = LITERATURE_V2_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_ARTIFACT_VERSION
    parser_version: str

    @model_validator(mode="after")
    def require_page_artifact(self) -> ParsedDocumentArtifact:
        if not self.pages:
            raise ValueError("Parser artifacts must contain at least one SourcePage")
        return self


class ProfileFieldResolution(BaseModel):
    value: str | int | list[str] | None = None
    unresolved: bool = False
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str | None = None

    @model_validator(mode="after")
    def require_evidence_or_unresolved(self) -> ProfileFieldResolution:
        # An empty collection with no evidence cannot prove absence.  Preserve
        # the provider statement as an explicit unresolved field instead of
        # triggering a semantic JSON-repair call that may invent evidence.
        if self.value == [] and not self.evidence_ids:
            self.value = None
            self.unresolved = True
        # A provider may express the same absence as JSON null while leaving
        # the boolean at its schema default.  Treat that representation as
        # unresolved too; it cannot promote a fact and needs no LLM repair.
        if self.value is None and not self.evidence_ids:
            self.unresolved = True
        if self.value is None and not self.unresolved:
            raise ValueError("Null profile fields must be explicitly unresolved")
        if self.value is not None and not self.evidence_ids:
            raise ValueError("Resolved profile fields require evidence_ids")
        if self.unresolved and self.value is not None:
            raise ValueError("Unresolved profile fields cannot carry a value")
        return self


class Stage2DocumentProfile(BaseModel):
    document_id: str
    source_hash: str
    document_type: ProfileFieldResolution
    primary_language: ProfileFieldResolution
    title: ProfileFieldResolution
    authors_or_inventors: ProfileFieldResolution
    year: ProfileFieldResolution
    doi_or_patent_number: ProfileFieldResolution
    journal_institution_or_assignee: ProfileFieldResolution
    document_relationship: ProfileFieldResolution
    likely_experimental_regions: ProfileFieldResolution
    ambiguous_section_titles: ProfileFieldResolution
    schema_version: str = LITERATURE_V2_STAGE2_SCHEMA_VERSION

    @model_validator(mode="before")
    @classmethod
    def normalize_scalar_list_fields(cls, value: object) -> object:
        """Wrap scalar strings for profile fields whose contract is a string list."""

        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        for name in (
            "authors_or_inventors",
            "likely_experimental_regions",
            "ambiguous_section_titles",
        ):
            field = normalized.get(name)
            if not isinstance(field, dict):
                continue
            field_value = field.get("value")
            if isinstance(field_value, str):
                normalized[name] = {**field, "value": [field_value]}
        return normalized

    @model_validator(mode="after")
    def validate_field_types(self) -> Stage2DocumentProfile:
        _require_profile_enum(self.document_type, DocumentType, "document_type")
        _require_profile_enum(
            self.primary_language,
            DocumentLanguage,
            "primary_language",
        )
        _require_profile_enum(
            self.document_relationship,
            DocumentRelationship,
            "document_relationship",
        )
        for name in (
            "authors_or_inventors",
            "likely_experimental_regions",
            "ambiguous_section_titles",
        ):
            value = getattr(self, name).value
            if value is not None and not isinstance(value, list):
                raise ValueError(f"{name} must resolve to a list of strings")
        for name in (
            "title",
            "doi_or_patent_number",
            "journal_institution_or_assignee",
        ):
            value = getattr(self, name).value
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must resolve to a string")
        year = self.year.value
        if year is not None and (
            not isinstance(year, int) or isinstance(year, bool) or not 1000 <= year <= 2100
        ):
            raise ValueError("year must resolve to an integer from 1000 through 2100")
        return self


def _require_profile_enum(
    field: ProfileFieldResolution,
    enum_type: type[StrEnum],
    name: str,
) -> None:
    if field.value is None:
        return
    allowed = {item.value for item in enum_type}
    if not isinstance(field.value, str) or field.value not in allowed:
        raise ValueError(f"{name} must resolve to one of {sorted(allowed)}")


class SectionMapEntry(BaseModel):
    section_id: str
    role: SectionRole
    title: str | None = None
    source_block_ids: list[str] = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    reason: str


class SectionMapResponse(BaseModel):
    document_id: str
    sections: list[SectionMapEntry]

    @model_validator(mode="after")
    def unique_sections(self) -> SectionMapResponse:
        ids = [section.section_id for section in self.sections]
        if len(ids) != len(set(ids)):
            raise ValueError("section_id values must be unique")
        return self


class TableCellProvenance(BaseModel):
    source_table_id: str
    source_cell_id: str
    row_index: int = Field(ge=0)
    column_index: int = Field(ge=0)
    header_path: list[str] = Field(default_factory=list)
    raw_text: str = ""
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    evidence_id: str
    locator: CanonicalEvidenceLocator


class TableHeaderSemanticMapping(BaseModel):
    source_cell_id: str
    normalized_label: str | None = None
    semantic_role: str | None = None
    parent_header_cell_ids: list[str] = Field(default_factory=list)


class TableSemanticClassification(BaseModel):
    table_id: str
    candidate_type: TableCandidateType
    purposes: list[TablePurpose] = Field(min_length=1)
    header_cell_ids: list[str] = Field(default_factory=list)
    sample_column_cell_ids: list[str] = Field(default_factory=list)
    material_row_cell_ids: list[str] = Field(default_factory=list)
    header_mappings: list[TableHeaderSemanticMapping] = Field(default_factory=list)
    review_required: bool = False
    review_issues: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reason: str
    evidence_ids: list[str] = Field(min_length=1)


class TableSemanticClassificationBatch(BaseModel):
    results: list[TableSemanticClassification]

    @model_validator(mode="after")
    def unique_table_results(self) -> TableSemanticClassificationBatch:
        ids = [result.table_id for result in self.results]
        if len(ids) != len(set(ids)):
            raise ValueError("Table semantics contain duplicate table_id")
        return self


class ChunkSourceSpan(BaseModel):
    source_block_id: str
    source_page_id: str | None = None
    pdf_page_index: int | None = Field(default=None, ge=0)
    character_start: int = Field(ge=0)
    character_end: int = Field(ge=0)
    evidence_id: str

    @model_validator(mode="after")
    def validate_range(self) -> ChunkSourceSpan:
        if self.character_end <= self.character_start:
            raise ValueError("Chunk source span must be non-empty")
        return self


class StructureAwareChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document_id: str
    source_hash: str
    text: str
    token_estimate: int = Field(gt=0)
    section_roles: list[SectionRole] = Field(default_factory=list)
    source_page_ids: list[str] = Field(default_factory=list)
    source_block_ids: list[str] = Field(default_factory=list)
    source_table_ids: list[str] = Field(default_factory=list)
    source_cell_ids: list[str] = Field(default_factory=list)
    source_spans: list[ChunkSourceSpan] = Field(default_factory=list)
    table_cells: list[TableCellProvenance] = Field(default_factory=list)
    evidence_ids: list[str] = Field(min_length=1)
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None
    relation_statement_preserved: bool = False
    schema_version: str = LITERATURE_V2_STAGE2_SCHEMA_VERSION


class ChunkClassification(BaseModel):
    chunk_id: str
    relevant: bool
    categories: list[ChunkCategory]
    sample_names: list[str] = Field(default_factory=list)
    requires_previous_context: bool = False
    requires_next_context: bool = False
    requires_table_context: bool = False
    secondary_mention: bool = False
    confidence: float = Field(ge=0, le=1)
    reason: str
    evidence_ids: list[str]

    @model_validator(mode="after")
    def require_category_and_evidence(self) -> ChunkClassification:
        if not self.categories:
            raise ValueError("Every chunk classification requires a category")
        if not self.evidence_ids:
            raise ValueError("Every chunk classification requires evidence_ids")
        return self


class ChunkClassificationBatch(BaseModel):
    results: list[ChunkClassification]

    @model_validator(mode="after")
    def unique_chunk_results(self) -> ChunkClassificationBatch:
        ids = [result.chunk_id for result in self.results]
        if len(ids) != len(set(ids)):
            raise ValueError("Chunk classification contains duplicate chunk_id")
        return self


class CandidateContextPack(BaseModel):
    context_pack_id: str
    document_id: str
    chunk_ids: list[str] = Field(min_length=1)
    categories: list[ChunkCategory]
    token_estimate: int = Field(gt=0)
    context_scope: ContextPackScope = ContextPackScope.PRIMARY
    table_context_ids: list[str] = Field(default_factory=list)
    canonical_semantic_identity: str
    requires_previous_context: bool = False
    requires_next_context: bool = False
    requires_table_context: bool = False
    evidence_ids: list[str] = Field(min_length=1)


class Stage2ArtifactMetadata(BaseModel):
    document_id: str
    source_hash: str
    schema_version: str = LITERATURE_V2_STAGE2_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_version: str = LITERATURE_V2_STAGE2_ARTIFACT_VERSION
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    routing_policy_version: str
    provider_provenance: ArtifactExecutionProvenance
    provider_runs: list[ProviderProvenance] = Field(default_factory=list)


class Stage2UsageReport(Stage2ArtifactMetadata):
    provider_calls: int = Field(default=0, ge=0)
    real_provider_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)
    routes: list[str] = Field(default_factory=list)
    maximum_full_request_tokens: int = Field(default=0, ge=0)
    soft_limit_exceeded_count: int = Field(default=0, ge=0)


class Stage2Report(Stage2ArtifactMetadata):
    status: str
    preflight_status: str
    profile_fields_resolved: int = Field(default=0, ge=0)
    section_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    classified_chunk_count: int = Field(default=0, ge=0)
    candidate_context_pack_count: int = Field(default=0, ge=0)
    checkpoint_hits: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class V2ArtifactFile(BaseModel):
    relative_path: str
    sha256: str
    record_count: int = Field(default=1, ge=0)

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        return _relative_posix_path(value)


class V2ArtifactManifest(BaseModel):
    document_id: str
    schema_version: str = LITERATURE_V2_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_ARTIFACT_VERSION
    source_checksum: str
    parser_version: str
    files: list[V2ArtifactFile]
    artifact_type: str | None = None
    field_dictionary_version: str | None = None
    locator_version: str | None = None
    artifact_contract_version: str | None = None
    source_hash: str | None = None
    normalization_version: str | None = None
    execution_provenance: ArtifactExecutionProvenance | None = None
    provider_name: str | None = None
    prompt_version: str | None = None
    routing_policy_version: str | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("generated_at")
    @classmethod
    def validate_generated_at(cls, value: datetime) -> datetime:
        return _aware_datetime(value)

    @property
    def is_legacy(self) -> bool:
        return self.artifact_contract_version is None


class V2ArtifactValidationReport(BaseModel):
    document_id: str | None = None
    artifact_path: str
    status: ArtifactValidationStatus
    checks: dict[str, bool] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status in {
            ArtifactValidationStatus.VALID,
            ArtifactValidationStatus.VALID_LEGACY,
            ArtifactValidationStatus.EXCLUDED_GOLD,
        }


class ManifestValidationIssue(BaseModel):
    code: str
    message: str
    row_number: int | None = Field(default=None, ge=2)
    document_id: str | None = None
    relative_path: str | None = None


class ManifestValidationReport(BaseModel):
    manifest_path: str
    valid: bool
    entry_count: int = Field(default=0, ge=0)
    issues: list[ManifestValidationIssue] = Field(default_factory=list)
    duplicate_groups: dict[str, list[str]] = Field(default_factory=dict)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("manifest_path")
    @classmethod
    def validate_manifest_path(cls, value: str) -> str:
        return _relative_posix_path(value)


class PageQualityConfig(BaseModel):
    minimum_native_characters: int = Field(default=80, ge=0)
    maximum_replacement_character_ratio: float = Field(default=0.02, ge=0, le=1)
    minimum_alphanumeric_or_cjk_ratio: float = Field(default=0.20, ge=0, le=1)
    maximum_fragmented_line_ratio: float = Field(default=0.65, ge=0, le=1)
    flag_empty_page: bool = True
    flag_suspected_two_column: bool = True


class OCRConfig(BaseModel):
    enabled: bool = False
    mode: str = "unavailable"
    preserve_native_text: bool = True
    preserve_ocr_text: bool = True
    require_explicit_enable: bool = True


class Stage2ChunkingConfig(BaseModel):
    target_tokens: int = Field(default=700, gt=0)
    max_tokens: int = Field(default=1200, gt=0)
    overlap_tokens: int = Field(default=120, ge=0)
    short_block_merge_tokens: int = Field(default=180, ge=0)
    max_context_pack_tokens: int = Field(default=8000, gt=0)
    classification_batch_min: int = Field(default=6, ge=1)
    classification_batch_max: int = Field(default=10, ge=1)
    table_semantics_batch_max: int = Field(default=8, ge=1)

    @model_validator(mode="after")
    def validate_chunk_limits(self) -> Stage2ChunkingConfig:
        if self.target_tokens > self.max_tokens:
            raise ValueError("target_tokens cannot exceed max_tokens")
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        if self.classification_batch_min > self.classification_batch_max:
            raise ValueError("classification batch minimum cannot exceed maximum")
        return self


class GoldCompatibilityConfig(BaseModel):
    excluded_document_ids: list[str] = Field(default_factory=list)
    excluded_source_hashes: list[str] = Field(default_factory=list)

    @field_validator("excluded_source_hashes")
    @classmethod
    def validate_hashes(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            candidate = value.strip().casefold()
            if not 12 <= len(candidate) <= 64:
                raise ValueError("Gold source hashes must contain 12 to 64 hexadecimal digits")
            if any(character not in "0123456789abcdef" for character in candidate):
                raise ValueError("Gold source hashes must be hexadecimal")
            normalized.append(candidate)
        return normalized


class Stage3AConfig(BaseModel):
    extraction_batch_max_packs: int = Field(default=4, ge=1)
    max_context_tokens: int = Field(default=10000, gt=0)
    completeness_repair_max: int = Field(default=1, ge=0, le=1)


class Stage3BConfig(BaseModel):
    relation_batch_max_samples: int = Field(default=20, ge=1)
    max_context_tokens: int = Field(default=10000, gt=0)


class LiteratureV2Config(BaseModel):
    schema_version: str = LITERATURE_V2_SCHEMA_VERSION
    artifact_version: str = LITERATURE_V2_ARTIFACT_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION
    locator_version: str = LITERATURE_V2_LOCATOR_VERSION
    artifact_contract_version: str = LITERATURE_V2_ARTIFACT_CONTRACT_VERSION
    normalization_version: str = LITERATURE_V2_NORMALIZATION_VERSION
    default_corpus_name: str = "literature_v2"
    supported_extensions: list[str]
    document_types: list[DocumentType]
    languages: list[DocumentLanguage]
    gold_compatibility: GoldCompatibilityConfig
    page_quality: PageQualityConfig
    ocr: OCRConfig
    stage2_chunking: Stage2ChunkingConfig = Field(default_factory=Stage2ChunkingConfig)
    stage3a: Stage3AConfig = Field(default_factory=Stage3AConfig)
    stage3b: Stage3BConfig = Field(default_factory=Stage3BConfig)


def _relative_posix_path(value: str) -> str:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Path must be relative to the corpus root")
    if not path.parts or normalized in {"", "."}:
        raise ValueError("Path must identify a corpus-relative file or directory")
    return path.as_posix()


def _aware_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone")
    return value


def model_json_dict(model: BaseModel) -> dict[str, Any]:
    """Return a JSON-safe dictionary for artifact writers."""

    return model.model_dump(mode="json")
