"""Unified review-first schemas for text, tables, figures, and procedures."""

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.domain.pu_literature_fields import (
    PU_FIELD_DICTIONARY_VERSION,
    StorageCategory,
    require_storage_category,
)

UNIFIED_SCHEMA_VERSION = "unified-multimodal-v1"
UNIFIED_V2_SCHEMA_VERSION = "unified-literature-pilot-correction-v2"
UNIFIED_V3_SCHEMA_VERSION = "unified-literature-semantic-gold-v3"
UNIFIED_V31_SCHEMA_VERSION = "unified-literature-semantic-hardening-v3.1"
UNIFIED_V311_SCHEMA_VERSION = "unified-literature-pilot-finalization-v3.1.1"
PU_SEMANTIC_SCHEMA_VERSION = "pu-literature-semantic-v1.0"
EVIDENCE_LOCATOR_VERSION = "evidence-locator-v1.0"
ScientificValueT = TypeVar("ScientificValueT")


class ExtractionState(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class MachineValidationState(StrEnum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


class MachineAuditState(StrEnum):
    NOT_AUDITED = "not_audited"
    VERIFIED = "verified"
    CORRECTED = "corrected"
    UNSUPPORTED = "unsupported"
    AMBIGUOUS = "ambiguous"


class HumanReviewState(StrEnum):
    NOT_REVIEWED = "not_reviewed"
    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"
    NEEDS_FOLLOWUP = "needs_followup"


class ReviewPriority(StrEnum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"


class DataReleaseState(StrEnum):
    EXCLUDED = "excluded"
    EXCLUDED_PENDING_HUMAN_REVIEW = "excluded_pending_human_review"
    RAG_ONLY = "rag_only"
    EDA_READY = "eda_ready"
    EDA_READY_OPTIONAL = "eda_ready_optional"
    MODELING_READY = "modeling_ready"


class ReviewState(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    MODIFIED = "modified"
    REJECTED = "rejected"
    NEEDS_REPROCESSING = "needs_reprocessing"


class FactOrigin(StrEnum):
    SOURCE = "source"
    DERIVED = "derived"


class MissingReason(StrEnum):
    NOT_REPORTED = "not_reported"
    NOT_APPLICABLE = "not_applicable"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED_REFERENCE = "unresolved_reference"
    PARSE_FAILED = "parse_failed"
    CONFLICTING_SOURCES = "conflicting_sources"


class NormalizationStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    PENDING = "pending"
    NORMALIZED = "normalized"
    PARTIAL = "partial"
    NOT_NORMALIZABLE = "not_normalizable"
    FAILED = "failed"


class ValueBasis(StrEnum):
    MASS = "mass"
    VOLUME = "volume"
    SOLIDS = "solids"
    PHR = "phr"
    EQUIVALENT = "equivalent"
    MOLAR = "molar"
    TOTAL_FORMULATION = "total_formulation"
    DRY_POLYMER = "dry_polymer"
    AS_REPORTED = "as_reported"
    OTHER = "other"


class SampleRole(StrEnum):
    CONTROL = "control"
    EXAMPLE = "example"
    COMPARATIVE_EXAMPLE = "comparative_example"
    COMMERCIAL_REFERENCE = "commercial_reference"
    INTERMEDIATE = "intermediate"
    FINAL_PRODUCT = "final_product"
    UNKNOWN = "unknown"


class SampleRelationType(StrEnum):
    SAME_AS = "same_as"
    PREPARED_SIMILARLY_TO = "prepared_similarly_to"
    MODIFIED_FROM = "modified_from"
    CONTROL_FOR = "control_for"
    INTERMEDIATE_FOR = "intermediate_for"


class InheritanceStatus(StrEnum):
    EXPLICIT = "explicit"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    FORBIDDEN = "forbidden"


class CalculationStatus(StrEnum):
    COMPUTED = "computed"
    NOT_COMPUTABLE = "not_computable"
    STALE = "stale"


class EvidenceLocatorType(StrEnum):
    PDF_PAGE = "pdf_page"
    PDF_PAGE_BBOX = "pdf_page_bbox"
    TABLE_CELL = "table_cell"
    LOGICAL_LINE = "logical_line"
    SOURCE_BLOCK = "source_block"
    CHARACTER_RANGE = "character_range"


class EvidenceSourceClassification(StrEnum):
    PRIMARY_EXPERIMENT = "primary_experiment"
    PRIMARY_TEST_METHOD = "primary_test_method"
    ABSTRACT = "abstract"
    CONCLUSION = "conclusion"
    PATENT_CLAIM = "patent_claim"
    REFERENCE = "reference"
    MODEL_GENERATED_SUMMARY = "model_generated_summary"
    OTHER = "other"


class ConditioningState(StrEnum):
    DRY = "dry"
    WET = "wet"
    IMMERSED = "immersed"
    AGED = "aged"
    AS_PREPARED = "as_prepared"
    UNKNOWN = "unknown"


class ProcedureOperation(StrEnum):
    DRY = "dry"
    CHARGE = "charge"
    DISSOLVE = "dissolve"
    MIX = "mix"
    HEAT = "heat"
    REACT = "react"
    FEED = "feed"
    NEUTRALIZE = "neutralize"
    DISPERSE = "disperse"
    CHAIN_EXTEND = "chain_extend"
    DEGAS = "degas"
    COAT = "coat"
    PRESS = "press"
    CURE = "cure"
    AGE = "age"
    WASH = "wash"
    TEST_PRECONDITION = "test_precondition"
    OTHER = "other"


class SectionKind(StrEnum):
    FRONT_MATTER = "front_matter"
    ABSTRACT = "abstract"
    LITERATURE_REVIEW = "literature_review"
    MATERIALS = "materials"
    EXPERIMENTAL = "experimental"
    SYNTHESIS = "synthesis"
    TEST_METHOD = "test_method"
    RESULTS = "results"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    REFERENCES = "references"
    SUPPLEMENTARY = "supplementary"


class FigureType(StrEnum):
    DATA_TABLE = "data_table"
    FLOWCHART = "flowchart"
    REACTION_SCHEME = "reaction_scheme"
    LINE_CHART = "line_chart"
    BAR_CHART = "bar_chart"
    SPECTRUM = "spectrum"
    THERMAL_CURVE = "thermal_curve"
    MICROGRAPH = "micrograph"
    PHOTOGRAPH = "photograph"
    QUALITATIVE_DIAGRAM = "qualitative_diagram"
    UNKNOWN = "unknown"
    SYNTHESIS_FLOWCHART = "synthesis_flowchart"
    CHEMICAL_STRUCTURE = "chemical_structure"
    GROUPED_BAR_CHART = "grouped_bar_chart"
    RHEOLOGY_CURVE = "rheology_curve"
    FTIR_SPECTRUM = "ftir_spectrum"
    TGA_CURVE = "tga_curve"
    DSC_CURVE = "dsc_curve"
    GPC_CURVE = "gpc_curve"
    SWELLING_PHOTOGRAPH = "swelling_photograph"
    RESIDUAL_ADHESIVE_PHOTOGRAPH = "residual_adhesive_photograph"
    POLYMER_NETWORK_DIAGRAM = "polymer_network_diagram"
    QUALITATIVE_STRUCTURE_DIAGRAM = "qualitative_structure_diagram"


class CanonicalEvidenceLocator(BaseModel):
    locator_type: EvidenceLocatorType
    locator_version: Literal["evidence-locator-v1.0"] = "evidence-locator-v1.0"
    source_page_id: str | None = None
    pdf_page_index: int | None = Field(default=None, ge=0)
    source_block_id: str | None = None
    source_table_id: str | None = None
    source_cell_ids: list[str] = Field(default_factory=list)
    table_row_index: int | None = Field(default=None, ge=0)
    table_column_index: int | None = Field(default=None, ge=0)
    table_header_path: list[str] = Field(default_factory=list)
    character_start: int | None = Field(default=None, ge=0)
    character_end: int | None = Field(default=None, ge=0)
    source_table_cell_id: str | None = None
    table_id: str | None = None
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    source_checksum: str | None = None
    parse_method: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_canonical_locator(self) -> "CanonicalEvidenceLocator":
        if self.table_id and not self.source_table_id:
            self.source_table_id = self.table_id
        if self.source_table_cell_id and not self.source_cell_ids:
            self.source_cell_ids = [self.source_table_cell_id]
        if self.locator_type == EvidenceLocatorType.PDF_PAGE:
            if self.pdf_page_index is None and not self.source_page_id:
                raise ValueError("PDF page locators require source_page_id or pdf_page_index")
        elif self.locator_type == EvidenceLocatorType.PDF_PAGE_BBOX:
            if self.pdf_page_index is None or self.bbox is None:
                raise ValueError("PDF page locators require pdf_page_index and bbox")
        elif self.locator_type == EvidenceLocatorType.TABLE_CELL:
            if not self.source_table_id or not self.source_cell_ids:
                raise ValueError("Table-cell locators require source_table_id and source_cell_ids")
        elif self.locator_type == EvidenceLocatorType.LOGICAL_LINE:
            if self.line_start is None or self.line_end is None:
                raise ValueError("Logical-line locators require line_start and line_end")
        elif self.locator_type == EvidenceLocatorType.SOURCE_BLOCK and not self.source_block_id:
            raise ValueError("Source-block locators require source_block_id")
        elif self.locator_type == EvidenceLocatorType.CHARACTER_RANGE and (
            self.character_start is None or self.character_end is None
        ):
            raise ValueError("Character-range locators require character_start and character_end")
        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("line_end must not precede line_start")
        if (
            self.character_start is not None
            and self.character_end is not None
            and self.character_end < self.character_start
        ):
            raise ValueError("character_end must not precede character_start")
        return self


class EvidenceAnchor(BaseModel):
    document_id: str
    pdf_page_index: int = Field(default=0, ge=0)
    printed_page_label: str | None = None
    source_quote: str | None = None
    table_id: str | None = None
    figure_id: str | None = None
    section_id: str | None = None
    evidence_method: str
    provider_page_number: int | None = None
    prompt_version: str | None = None
    schema_version: str = UNIFIED_V2_SCHEMA_VERSION
    evidence_id: str | None = None
    canonical_locator: CanonicalEvidenceLocator | None = None
    parse_method: str | None = None
    ocr_confidence: float | None = Field(default=None, ge=0, le=1)
    evidence_source: EvidenceSourceClassification = EvidenceSourceClassification.OTHER

    @model_validator(mode="after")
    def synchronize_legacy_locator(self) -> "EvidenceAnchor":
        locator = self.canonical_locator
        if locator is None:
            return self
        if locator.pdf_page_index is None and locator.locator_type in {
            EvidenceLocatorType.PDF_PAGE,
            EvidenceLocatorType.PDF_PAGE_BBOX,
            EvidenceLocatorType.TABLE_CELL,
        }:
            locator.pdf_page_index = self.pdf_page_index
        if not locator.source_table_id and self.table_id:
            locator.source_table_id = self.table_id
        if self.parse_method is None:
            self.parse_method = locator.parse_method
        if self.ocr_confidence is None:
            self.ocr_confidence = locator.ocr_confidence
        return self


class VerifiedChemicalIdentity(BaseModel):
    """CAS/SMILES provenance; unverified identifiers are forbidden."""

    cas_number: str | None = None
    smiles: str | None = None
    verified: bool = False
    verification_source: str | None = None
    verification_evidence_ids: list[str] = Field(default_factory=list)
    identity_kind: (
        Literal["small_molecule", "polymer", "industrial_material", "unresolved"] | None
    ) = None
    pubchem_cid: int | None = Field(default=None, gt=0)
    inchikey: str | None = None
    repeat_unit_smiles: str | None = None
    end_groups: str | None = None
    number_average_molar_mass_g_mol: float | None = Field(default=None, gt=0)
    grade_as_reported: str | None = None
    needs_review: bool | None = None

    @model_validator(mode="after")
    def require_verified_source(self) -> "VerifiedChemicalIdentity":
        if (self.cas_number or self.smiles or self.pubchem_cid or self.inchikey) and (
            not self.verified or not self.verification_source
        ):
            raise ValueError("CAS/SMILES require a verified dictionary or approved source")
        return self


class ProcedureParameter(BaseModel):
    canonical_field_code: str
    raw_value: float | str | None = None
    raw_unit: str | None = None
    normalized_value: float | str | None = None
    normalized_unit: str | None = None
    value_basis: ValueBasis = ValueBasis.AS_REPORTED
    missing_reason: MissingReason | None = None
    normalization_status: NormalizationStatus = NormalizationStatus.NOT_REQUESTED
    evidence_ids: list[str] = Field(default_factory=list)

    @field_validator("raw_value", "normalized_value")
    @classmethod
    def reject_na_value(cls, value: float | str | None) -> float | str | None:
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_value_state(self) -> "ProcedureParameter":
        _validate_value_or_missing(self.raw_value, self.normalized_value, self.missing_reason)
        if (
            self.raw_value is not None or self.normalized_value is not None
        ) and not self.evidence_ids:
            raise ValueError("Source procedure parameters require evidence_ids")
        return self


class Document(BaseModel):
    document_id: str
    filename: str
    source_path: str
    sha256: str
    language: str
    document_type: str
    title: str | None = None
    main_document_id: str | None = None
    supplementary_document_ids: list[str] = Field(default_factory=list)
    missing_supporting_references: list[str] = Field(default_factory=list)
    page_count: int = Field(ge=1)
    review_state: ReviewState = ReviewState.PENDING


class Section(BaseModel):
    section_id: str
    document_id: str
    title: str
    kind: SectionKind
    page_start_index: int = Field(ge=0)
    page_end_index: int = Field(ge=0)
    author_experiment_eligible: bool
    source_quote: str | None = None
    warnings: list[str] = Field(default_factory=list)


class Table(BaseModel):
    table_id: str
    document_id: str
    caption: str | None = None
    pdf_page_index: int = Field(ge=0)
    printed_page_label: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str | None]] = Field(default_factory=list)
    column_count_valid: bool = True
    extraction_method: str
    source_quote: str | None = None
    review_state: ReviewState = ReviewState.PENDING
    warnings: list[str] = Field(default_factory=list)
    table_number: str | None = None
    caption_raw: str | None = None
    caption_normalized: str | None = None
    section_title: str | None = None
    table_type: str = "unknown"
    orientation: str = "row_samples"
    sample_axis: str | None = None
    property_axis: str | None = None
    parse_quality: float = Field(default=1.0, ge=0, le=1)
    extraction_status: ExtractionState = ExtractionState.COMPLETED
    machine_validation_status: MachineValidationState = MachineValidationState.PASSED
    machine_audit_status: MachineAuditState = MachineAuditState.NOT_AUDITED
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"

    @model_validator(mode="after")
    def validate_column_counts(self) -> "Table":
        expected = len(self.headers)
        if expected and any(len(row) != expected for row in self.rows):
            self.column_count_valid = False
        return self


class TableCell(BaseModel):
    cell_id: str
    table_id: str
    document_id: str
    pdf_page_index: int = Field(ge=0)
    printed_page_label: str | None = None
    row_index: int = Field(ge=0)
    column_index: int = Field(ge=0)
    row_label_raw: str
    row_label_normalized: str
    column_label_raw: str
    column_label_normalized: str
    cell_value_raw: str
    cell_value_normalized: str | float | None = None
    cell_bbox: list[float] | None = None
    sample_id: str | None = None
    property_name: str | None = None
    extraction_method: str
    validation_status: str = "passed"
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    review_basis: str = "deterministic_only"


class FigureDataPoint(BaseModel):
    data_point_id: str
    figure_id: str
    sample_id: str | None = None
    property_name: str
    value: float | None = None
    unit: str | None = None
    condition_label: str | None = None
    estimated: bool = True
    review_state: ReviewState = ReviewState.NEEDS_REPROCESSING
    evidence: EvidenceAnchor
    extraction_method: str = "chart_digitization"
    value_exactness: str = "estimated"
    uncertainty: float | None = None
    human_review_required: bool = True


class Figure(BaseModel):
    figure_id: str
    document_id: str
    figure_label: str
    figure_type: FigureType
    pdf_page_index: int = Field(ge=0)
    printed_page_label: str | None = None
    caption: str | None = None
    image_path: str
    ocr_text: str | None = None
    legend_text: str | None = None
    related_table_ids: list[str] = Field(default_factory=list)
    validation_only: bool = False
    data_points: list[FigureDataPoint] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    figure_number: str | None = None
    caption_cn: str | None = None
    caption_en: str | None = None
    caption_normalized: str | None = None
    bounding_box: list[float] | None = None
    crop_path: str | None = None
    linked_series_ids: list[str] = Field(default_factory=list)
    linked_sample_ids: list[str] = Field(default_factory=list)
    contains_unique_information: bool = False
    duplicate_of: str | None = None
    visual_extraction_status: str = "not_processed"
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    figure_classification_status: str = "unresolved"
    figure_classification_confidence: float = Field(default=0.0, ge=0, le=1)
    figure_classification_evidence: str | None = None
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"


class ExperimentSeries(BaseModel):
    series_id: str
    document_id: str
    name: str
    sample_ids: list[str] = Field(default_factory=list)
    variable_name: str | None = None
    source_section_ids: list[str] = Field(default_factory=list)
    review_state: ReviewState = ReviewState.PENDING
    series_name: str | None = None
    series_type: str | None = None
    independent_variable_name: str | None = None
    independent_variable_unit: str | None = None
    shared_formulation_context: dict[str, Any] = Field(default_factory=dict)
    shared_procedure_id: str | None = None
    source_section: str | None = None
    source_pages: list[int] = Field(default_factory=list)
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED


class Sample(BaseModel):
    sample_id: str
    document_id: str
    sample_code: str
    normalized_sample_code: str
    series_id: str | None = None
    creation_basis: str
    variable_level: str | float | None = None
    evidence: list[EvidenceAnchor] = Field(default_factory=list)
    review_state: ReviewState = ReviewState.PENDING
    source_sample_label: str | None = None
    display_name: str | None = None
    variable_name: str | None = None
    raw_variable_value: str | float | None = None
    raw_variable_unit: str | None = None
    normalized_variable_value: str | float | None = None
    normalized_variable_unit: str | None = None
    sample_label_origin: str = "source"
    source_table_ids: list[str] = Field(default_factory=list)
    source_pages: list[int] = Field(default_factory=list)
    extraction_status: ExtractionState = ExtractionState.COMPLETED
    machine_validation_status: MachineValidationState = MachineValidationState.PASSED
    machine_audit_status: MachineAuditState = MachineAuditState.VERIFIED
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    source_variable_cell_id: str | None = None
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"
    canonical_sample_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    sample_role: SampleRole = SampleRole.UNKNOWN
    base_sample_id: str | None = None
    relation_type: SampleRelationType | None = None
    explicit_changes: list[str] = Field(default_factory=list)
    inheritance_status: InheritanceStatus = InheritanceStatus.EXPLICIT
    identity_evidence_ids: list[str] = Field(default_factory=list)
    relation_evidence_ids: list[str] = Field(default_factory=list)
    relation_missing_reason: MissingReason | None = None
    schema_version: str | None = None
    field_dictionary_version: str | None = None

    @model_validator(mode="after")
    def require_explicit_identity(self) -> "Sample":
        allowed = {"exact_sample_code", "formulation_table_position", "explicit_variable_level"}
        if self.creation_basis not in allowed:
            raise ValueError("Sample requires an explicit code, table position, or variable level")
        if self.field_dictionary_version is not None:
            if self.field_dictionary_version != PU_FIELD_DICTIONARY_VERSION:
                raise ValueError("Unsupported PU field-dictionary version")
            if not self.identity_evidence_ids and self.evidence:
                self.identity_evidence_ids = [
                    _ensure_evidence_id(anchor) for anchor in self.evidence
                ]
            if not self.identity_evidence_ids:
                raise ValueError("Stage 1A sample identities require evidence_ids")
            if self.relation_type is not None and not self.base_sample_id:
                raise ValueError("Sample relations require base_sample_id")
            if self.base_sample_id and not self.relation_type:
                raise ValueError("base_sample_id requires relation_type")
            if (
                self.inheritance_status == InheritanceStatus.UNRESOLVED
                and self.relation_missing_reason
                not in {
                    MissingReason.AMBIGUOUS,
                    MissingReason.UNRESOLVED_REFERENCE,
                    MissingReason.CONFLICTING_SOURCES,
                }
            ):
                raise ValueError("Unresolved sample relations require a relation missing_reason")
            if self.relation_type is not None and not self.relation_evidence_ids:
                raise ValueError("Source sample relations require evidence_ids")
        return self


class Material(BaseModel):
    material_id: str
    document_id: str
    name_raw: str
    canonical_name: str | None = None
    abbreviation: str | None = None
    role: str | None = None
    evidence: list[EvidenceAnchor] = Field(default_factory=list)
    review_state: ReviewState = ReviewState.PENDING
    material_scope: str = "unknown"


class FormulationComponent(BaseModel):
    component_id: str
    sample_id: str
    material_id: str
    raw_value: float | str | None = None
    raw_unit: str | None = None
    normalized_value: float | None = None
    normalized_unit: str | None = None
    evidence: EvidenceAnchor
    review_state: ReviewState = ReviewState.PENDING
    material_name_raw: str | None = None
    material_name_normalized: str | None = None
    component_role: str | None = None
    basis: str | None = None
    component_presence: bool = True
    source_table_id: str | None = None
    source_page: int | None = None
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    source_cell_id: str | None = None
    formulation_completeness: str = "unknown"
    composition_completeness: str = "unknown"
    process_auxiliary_completeness: str = "unknown"
    batch_reproducibility: str = "unknown"
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"


class ProcedureStep(BaseModel):
    step_id: str
    procedure_id: str
    sequence: int = Field(ge=1)
    action: str
    temperature_c: float | None = None
    duration_min: float | None = None
    generic_time_raw: str | None = None
    evidence: EvidenceAnchor
    review_state: ReviewState = ReviewState.PENDING
    applies_to_sample_ids: list[str] = Field(default_factory=list)
    branch_id: str | None = None
    parent_step_id: str | None = None
    step_order: int | None = None
    stage: str | None = None
    materials_involved: list[str] = Field(default_factory=list)
    temperature: str | None = None
    duration: str | None = None
    pressure: str | None = None
    stirring_speed: str | None = None
    source_page: int | None = None
    source_figure_id: str | None = None
    source_quote: str | None = None
    material_ids: list[str] = Field(default_factory=list)
    material_roles_in_step: dict[str, str] = Field(default_factory=dict)
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    review_basis: str = "deterministic_only"
    operation: ProcedureOperation | None = None
    canonical_field_code: str | None = None
    parameters: list[ProcedureParameter] = Field(default_factory=list)
    atmosphere: str | None = None
    feed_rate: str | None = None
    endpoint: str | None = None
    equipment: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    normalization_status: NormalizationStatus = NormalizationStatus.NOT_REQUESTED
    schema_version: str | None = None
    field_dictionary_version: str | None = None

    @model_validator(mode="after")
    def validate_stage_1a_contract(self) -> "ProcedureStep":
        if self.field_dictionary_version is None:
            return self
        if self.field_dictionary_version != PU_FIELD_DICTIONARY_VERSION:
            raise ValueError("Unsupported PU field-dictionary version")
        if not self.canonical_field_code:
            raise ValueError("Stage 1A procedure steps require canonical_field_code")
        require_storage_category(self.canonical_field_code, StorageCategory.PROCEDURE_STEP)
        if not self.evidence_ids:
            self.evidence_ids = [_ensure_evidence_id(self.evidence)]
        if not self.evidence_ids:
            raise ValueError("Source procedure steps require evidence_ids")
        return self


class ProcedureBranch(BaseModel):
    branch_id: str
    procedure_id: str
    branch_name: str
    applies_to_sample_ids: list[str]
    parent_branch_id: str | None = None
    source_pages: list[int] = Field(default_factory=list)
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED


class SynthesisProcedure(BaseModel):
    procedure_id: str
    document_id: str
    name: str
    sample_ids: list[str] = Field(default_factory=list)
    steps: list[ProcedureStep] = Field(default_factory=list)
    source_figure_ids: list[str] = Field(default_factory=list)
    review_state: ReviewState = ReviewState.PENDING


class TestMethod(BaseModel):
    test_method_id: str
    document_id: str
    property_name: str
    standard: str | None = None
    temperature_c: float | None = None
    conditions: dict[str, str | float | int | None] = Field(default_factory=dict)
    evidence: list[EvidenceAnchor] = Field(default_factory=list)
    review_state: ReviewState = ReviewState.PENDING
    standard_raw: str | None = None
    standard_normalized: str | None = None
    standard_source_quote: str | None = None
    standard_source_page: int | None = None
    standard_validation_status: str = "not_found"
    human_review_required: bool = False
    extraction_status: ExtractionState = ExtractionState.COMPLETED
    machine_validation_status: MachineValidationState = MachineValidationState.PASSED
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    standard_canonical: str | None = None
    canonicalization_status: str = "unknown"
    canonicalization_notes: str | None = None
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"
    property_family: str | None = None
    canonical_property_code: str | None = None
    instrument: str | None = None
    specimen_geometry: str | None = None
    specimen_dimensions: dict[str, str | float] = Field(default_factory=dict)
    substrate_pair: list[str] = Field(default_factory=list)
    surface_treatment: str | None = None
    film_thickness: str | None = None
    coat_weight: str | None = None
    curing_conditions: str | None = None
    bonding_conditions: str | None = None
    conditioning_conditions: str | None = None
    test_environment: str | None = None
    test_rate: str | None = None
    aging_or_immersion: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    normalization_status: NormalizationStatus = NormalizationStatus.NOT_REQUESTED
    schema_version: str | None = None
    field_dictionary_version: str | None = None
    conditioning_state: ConditioningState = ConditioningState.UNKNOWN
    conditioning_medium: str | None = None
    conditioning_duration: str | float | None = None
    test_temperature: str | float | None = None
    test_humidity: str | float | None = None
    peel_angle: float | None = Field(default=None, ge=0, le=360)
    specimen_width: float | None = Field(default=None, gt=0)
    specimen_width_unit: str | None = None

    @property
    def method_identity_key(self) -> tuple[object, ...]:
        """Return deterministic test context identity without changing property code."""

        return (
            self.canonical_property_code or self.property_name,
            self.conditioning_state.value,
            self.conditioning_medium,
            self.conditioning_duration,
            self.test_temperature,
            self.test_humidity,
            tuple(self.substrate_pair),
            self.peel_angle,
            self.specimen_width,
            self.specimen_width_unit,
            self.test_rate,
        )

    @model_validator(mode="after")
    def validate_stage_1a_contract(self) -> "TestMethod":
        if self.field_dictionary_version is None:
            return self
        if self.field_dictionary_version != PU_FIELD_DICTIONARY_VERSION:
            raise ValueError("Unsupported PU field-dictionary version")
        if not self.canonical_property_code:
            raise ValueError("Stage 1A test methods require canonical_property_code")
        definition = require_storage_category(
            self.canonical_property_code,
            StorageCategory.MEASUREMENT,
        )
        if definition.storage_category != StorageCategory.MEASUREMENT:
            raise ValueError("Test methods must describe a registered measurement property")
        if not self.evidence_ids and self.evidence:
            self.evidence_ids = [_ensure_evidence_id(anchor) for anchor in self.evidence]
        if not self.evidence_ids:
            raise ValueError("Source test methods require evidence_ids")
        return self


class Measurement(BaseModel):
    measurement_id: str
    document_id: str
    sample_id: str
    test_method_id: str | None = None
    property_name: str
    raw_value: float | str | None = None
    raw_unit: str | None = None
    normalized_value: float | None = None
    normalized_unit: str | None = None
    temperature_c: float | None = None
    measurement_scope: str
    estimated: bool = False
    source_priority: str = "table"
    evidence: EvidenceAnchor
    review_state: ReviewState = ReviewState.PENDING
    test_temperature_c: float | None = None
    machine_validation_status: MachineValidationState = MachineValidationState.PASSED
    human_review_required: bool = False
    extraction_status: ExtractionState = ExtractionState.COMPLETED
    machine_audit_status: MachineAuditState = MachineAuditState.VERIFIED
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    source_cell_id: str | None = None
    row_label: str | None = None
    column_label: str | None = None
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"
    canonical_property_code: str | None = None
    storage_category: Literal[StorageCategory.MEASUREMENT] = StorageCategory.MEASUREMENT
    fact_origin: Literal[FactOrigin.SOURCE] = FactOrigin.SOURCE
    value_basis: ValueBasis = ValueBasis.AS_REPORTED
    missing_reason: MissingReason | None = None
    normalization_status: NormalizationStatus = NormalizationStatus.NOT_REQUESTED
    evidence_ids: list[str] = Field(default_factory=list)
    replicate_count: int | None = Field(default=None, ge=1)
    statistic: str | None = None
    uncertainty: float | None = Field(default=None, ge=0)
    failure_mode: str | None = None
    schema_version: str | None = None
    field_dictionary_version: str | None = None

    @field_validator("raw_value", "normalized_value")
    @classmethod
    def reject_na_value(cls, value: float | str | None) -> float | str | None:
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_stage_1a_contract(self) -> "Measurement":
        _validate_value_or_missing(self.raw_value, self.normalized_value, self.missing_reason)
        accepted = (
            self.review_state == ReviewState.APPROVED
            or self.human_review_status
            in {
                HumanReviewState.APPROVED,
                HumanReviewState.MODIFIED,
            }
            or self.data_release_status
            in {
                DataReleaseState.EDA_READY,
                DataReleaseState.EDA_READY_OPTIONAL,
                DataReleaseState.MODELING_READY,
            }
        )
        if accepted and (not self.sample_id or not self.test_method_id):
            raise ValueError("Accepted measurements require sample_id and test_method_id")
        if self.field_dictionary_version is None:
            return self
        if self.field_dictionary_version != PU_FIELD_DICTIONARY_VERSION:
            raise ValueError("Unsupported PU field-dictionary version")
        if not self.canonical_property_code:
            raise ValueError("Stage 1A measurements require canonical_property_code")
        require_storage_category(self.canonical_property_code, StorageCategory.MEASUREMENT)
        if not self.sample_id or not self.test_method_id:
            raise ValueError("Stage 1A measurements require sample_id and test_method_id")
        if not self.evidence_ids:
            self.evidence_ids = [_ensure_evidence_id(self.evidence)]
        if (
            self.raw_value is not None or self.normalized_value is not None
        ) and not self.evidence_ids:
            raise ValueError("Source measurements require evidence_ids")
        return self


class CategoricalMeasurement(BaseModel):
    categorical_measurement_id: str
    document_id: str
    sample_id: str
    test_method_id: str | None = None
    property_name: str
    value_type: str
    raw_text_value: str
    normalized_category: str | None = None
    ordinal_rank: int | None = None
    source_table_id: str
    source_cell_id: str
    source_page: int = Field(ge=0)
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    data_release_status: DataReleaseState = DataReleaseState.EXCLUDED
    assertion_type: str = "unknown"
    normalization_confidence: float = Field(default=0.0, ge=0, le=1)
    inference_rule_id: str | None = None
    modeling_eligible: bool = False
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    review_basis: str = "deterministic_only"


class CharacterizationObservation(BaseModel):
    observation_id: str
    document_id: str
    sample_id: str | None = None
    observation_type: str
    value: str
    evidence: EvidenceAnchor
    review_state: ReviewState = ReviewState.PENDING
    figure_id: str | None = None
    property_name: str | None = None
    raw_observation: str | None = None
    normalized_observation: str | None = None
    peak_position: float | None = None
    peak_unit: str | None = None
    assignment: str | None = None
    source_page: int | None = None
    source_quote: str | None = None
    extraction_method: str | None = None
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    sample_group_id: str | None = None
    table_id: str | None = None
    peak_range_start: float | None = None
    peak_range_end: float | None = None
    functional_group: str | None = None
    sample_or_curve_label: str | None = None
    interpretation: str | None = None
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"


class GoldValidation(BaseModel):
    assertion_id: str
    document_id: str
    assertion_type: str
    entity_id: str | None = None
    field_name: str
    expected_value: Any
    actual_value: Any
    passed: bool
    source: str
    message: str | None = None


class ReactionScheme(BaseModel):
    scheme_id: str
    document_id: str
    figure_id: str
    description: str | None = None
    smiles: None = None
    evidence: EvidenceAnchor
    review_state: ReviewState = ReviewState.PENDING
    reaction_scheme_id: str | None = None
    scheme_type: str = "qualitative_reaction"
    reactants: list[str] = Field(default_factory=list)
    functional_groups: list[str] = Field(default_factory=list)
    products_or_network: str | None = None
    transformation_description: str | None = None
    qualitative_only: bool = True
    source_page: int | None = None
    source_quote: str | None = None
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"


class VisualObservation(BaseModel):
    visual_observation_id: str
    figure_id: str
    document_id: str
    sample_id: str | None = None
    sample_group_id: str | None = None
    observation_type: str
    raw_observation: str
    normalized_observation: str
    evidence_type: str
    source_page: int
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    deterministic_validation_status: str = "passed"
    llm_audit_status: str = "not_run"
    review_basis: str = "deterministic_only"


class LiteratureClaim(BaseModel):
    claim_id: str
    document_id: str
    claim_type: str
    text: str
    supports_entity_ids: list[str] = Field(default_factory=list)
    cross_validation_only: bool = True
    evidence: EvidenceAnchor


class Provenance(BaseModel):
    provenance_id: str
    document_id: str
    entity_type: str
    entity_id: str
    field_name: str
    evidence: EvidenceAnchor
    prompt_version: str | None = None
    schema_version: str = UNIFIED_SCHEMA_VERSION
    model_name: str | None = None
    input_hash: str | None = None


class ReviewDecision(BaseModel):
    decision_id: str
    entity_type: str
    entity_id: str
    field_name: str | None = None
    status: ReviewState
    reviewed_value: Any = None
    reviewed_by: str | None = None
    reviewed_at: str | None = None
    notes: str | None = None
    document_id: str | None = None
    issue_type: str | None = None
    priority: str = "normal"
    human_review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    review_decision_id: str | None = None
    severity: str = "medium"
    description: str | None = None
    suggested_action: str | None = None
    source_page: int | None = None
    reviewer: str | None = None


class RecordLineage(BaseModel):
    lineage_id: str
    document_id: str
    parent_entity_type: str
    parent_entity_id: str
    child_entity_type: str
    child_entity_id: str
    relation_type: str
    source_table_id: str | None = None
    source_figure_id: str | None = None


class DocumentMetadataFact(BaseModel):
    """Atomic document-level metadata or analysis; never a sample measurement."""

    model_config = ConfigDict(extra="forbid")

    fact_id: str
    document_id: str
    canonical_field_code: str
    raw_value: float | str | list[str] | None = None
    normalized_value: float | str | list[str] | None = None
    missing_reason: MissingReason | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    normalization_status: NormalizationStatus = NormalizationStatus.NOT_REQUESTED
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    storage_category: Literal[StorageCategory.DOCUMENT_METADATA] = StorageCategory.DOCUMENT_METADATA
    fact_origin: Literal[FactOrigin.SOURCE] = FactOrigin.SOURCE
    schema_version: str = PU_SEMANTIC_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION

    @field_validator("raw_value", "normalized_value")
    @classmethod
    def reject_na_value(
        cls,
        value: float | str | list[str] | None,
    ) -> float | str | list[str] | None:
        if isinstance(value, list):
            return [_reject_na_token(item) for item in value]
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_contract(self) -> "DocumentMetadataFact":
        require_storage_category(
            self.canonical_field_code,
            StorageCategory.DOCUMENT_METADATA,
        )
        _validate_value_or_missing(self.raw_value, self.normalized_value, self.missing_reason)
        if (
            self.raw_value is not None or self.normalized_value is not None
        ) and not self.evidence_ids:
            raise ValueError("Source document metadata facts require evidence_ids")
        return self


class FormulationFact(BaseModel):
    """One source formulation fact linked to the existing Sample hierarchy."""

    model_config = ConfigDict(extra="forbid")

    fact_id: str
    document_id: str
    sample_id: str
    material_id: str | None = None
    canonical_field_code: str
    material_name_raw: str | None = None
    material_name_canonical: str | None = None
    abbreviation: str | None = None
    chemical_identity: VerifiedChemicalIdentity | None = None
    raw_value: float | str | None = None
    raw_unit: str | None = None
    normalized_value: float | str | None = None
    normalized_unit: str | None = None
    value_basis: ValueBasis = ValueBasis.AS_REPORTED
    missing_reason: MissingReason | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    extraction_confidence: float | None = Field(default=None, ge=0, le=1)
    normalization_status: NormalizationStatus = NormalizationStatus.NOT_REQUESTED
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    storage_category: Literal[StorageCategory.FORMULATION_FACT] = StorageCategory.FORMULATION_FACT
    fact_origin: Literal[FactOrigin.SOURCE] = FactOrigin.SOURCE
    schema_version: str = PU_SEMANTIC_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION

    @field_validator("raw_value", "normalized_value")
    @classmethod
    def reject_na_value(cls, value: float | str | None) -> float | str | None:
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_contract(self) -> "FormulationFact":
        require_storage_category(
            self.canonical_field_code,
            StorageCategory.FORMULATION_FACT,
        )
        _validate_value_or_missing(self.raw_value, self.normalized_value, self.missing_reason)
        has_source_content = any(
            value is not None
            for value in (
                self.material_name_raw,
                self.material_name_canonical,
                self.raw_value,
                self.normalized_value,
            )
        )
        if has_source_content and not self.evidence_ids:
            raise ValueError("Source formulation facts require evidence_ids")
        return self


class DerivedFeature(BaseModel):
    """Deterministic calculation or ordered-procedure view, separate from source facts."""

    model_config = ConfigDict(extra="forbid")

    feature_id: str
    document_id: str
    sample_id: str
    canonical_field_code: str
    normalized_value: float | str | None = None
    normalized_unit: str | None = None
    value_basis: ValueBasis = ValueBasis.AS_REPORTED
    calculation_status: CalculationStatus
    formula_version: str
    calculation_method: Literal["deterministic_python"] = "deterministic_python"
    input_fact_ids: list[str] = Field(default_factory=list)
    input_procedure_step_ids: list[str] = Field(default_factory=list)
    missing_reason: MissingReason | None = None
    calculation_warnings: list[str] = Field(default_factory=list)
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    storage_category: Literal[StorageCategory.DERIVED_FEATURE] = StorageCategory.DERIVED_FEATURE
    fact_origin: Literal[FactOrigin.DERIVED] = FactOrigin.DERIVED
    schema_version: str = PU_SEMANTIC_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION

    @field_validator("normalized_value")
    @classmethod
    def reject_na_value(cls, value: float | str | None) -> float | str | None:
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_contract(self) -> "DerivedFeature":
        require_storage_category(
            self.canonical_field_code,
            StorageCategory.DERIVED_FEATURE,
        )
        if self.calculation_status == CalculationStatus.COMPUTED:
            if self.normalized_value is None:
                raise ValueError("Computed derived features require normalized_value")
            if self.missing_reason is not None:
                raise ValueError("Computed derived features cannot have missing_reason")
            if self.canonical_field_code.startswith("derived.process."):
                if not self.input_procedure_step_ids:
                    raise ValueError("Tr1/Tr2/Tr3 require ordered ProcedureStep inputs")
            elif not self.input_fact_ids:
                raise ValueError("Calculated chemistry features require input_fact_ids")
        elif self.calculation_status == CalculationStatus.STALE:
            if self.normalized_value is not None:
                raise ValueError("stale derived features cannot retain a value")
            if self.missing_reason is None:
                raise ValueError("stale derived features require missing_reason")
        else:
            if self.normalized_value is not None:
                raise ValueError("not_computable features cannot contain a value")
            if self.missing_reason is None:
                raise ValueError("not_computable features require missing_reason")
        return self


class AggregateStatistic(BaseModel):
    """Dataset-level summary from a document; sample association is forbidden."""

    model_config = ConfigDict(extra="forbid")

    statistic_id: str
    document_id: str
    canonical_field_code: str
    target_field_code: str
    raw_value: float | str | None = None
    normalized_value: float | None = None
    normalized_unit: str | None = None
    population_description: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    missing_reason: MissingReason | None = None
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    storage_category: Literal[StorageCategory.AGGREGATE_STATISTIC] = (
        StorageCategory.AGGREGATE_STATISTIC
    )
    fact_origin: Literal[FactOrigin.SOURCE] = FactOrigin.SOURCE
    schema_version: str = PU_SEMANTIC_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION

    @field_validator("raw_value", "normalized_value")
    @classmethod
    def reject_na_value(cls, value: float | str | None) -> float | str | None:
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_contract(self) -> "AggregateStatistic":
        require_storage_category(
            self.canonical_field_code,
            StorageCategory.AGGREGATE_STATISTIC,
        )
        _validate_value_or_missing(self.raw_value, self.normalized_value, self.missing_reason)
        if (
            self.raw_value is not None or self.normalized_value is not None
        ) and not self.evidence_ids:
            raise ValueError("Source aggregate statistics require evidence_ids")
        return self


class ModelMetadata(BaseModel):
    """Reported model configuration; never a sample measurement."""

    model_config = ConfigDict(extra="forbid")

    metadata_id: str
    document_id: str
    model_family: str
    canonical_field_code: str
    raw_value: float | int | str | None = None
    normalized_value: float | int | str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    missing_reason: MissingReason | None = None
    review_status: HumanReviewState = HumanReviewState.NOT_REVIEWED
    storage_category: Literal[StorageCategory.MODEL_METADATA] = StorageCategory.MODEL_METADATA
    fact_origin: Literal[FactOrigin.SOURCE] = FactOrigin.SOURCE
    schema_version: str = PU_SEMANTIC_SCHEMA_VERSION
    field_dictionary_version: str = PU_FIELD_DICTIONARY_VERSION

    @field_validator("raw_value", "normalized_value")
    @classmethod
    def reject_na_value(cls, value: float | int | str | None) -> float | int | str | None:
        return _reject_na_token(value)

    @model_validator(mode="after")
    def validate_contract(self) -> "ModelMetadata":
        require_storage_category(
            self.canonical_field_code,
            StorageCategory.MODEL_METADATA,
        )
        _validate_value_or_missing(self.raw_value, self.normalized_value, self.missing_reason)
        if (
            self.raw_value is not None or self.normalized_value is not None
        ) and not self.evidence_ids:
            raise ValueError("Source model metadata requires evidence_ids")
        return self


class ValidationIssue(BaseModel):
    issue_id: str
    document_id: str
    severity: str
    code: str
    message: str
    entity_type: str | None = None
    entity_id: str | None = None
    review_state: ReviewState = ReviewState.PENDING


class ExtractionTaskRecord(BaseModel):
    task_id: str
    document_id: str
    task_type: str
    prompt_version: str
    schema_version: str
    model_name: str
    input_hash: str
    source_pages: list[int]
    latency_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cache_status: str
    success: bool
    error_type: str | None = None


class DocumentPackage(BaseModel):
    package_id: str
    schema_version: str = UNIFIED_SCHEMA_VERSION
    root_dir: Path
    document: Document
    sections: list[Section] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    figures: list[Figure] = Field(default_factory=list)
    experiment_series: list[ExperimentSeries] = Field(default_factory=list)
    samples: list[Sample] = Field(default_factory=list)
    materials: list[Material] = Field(default_factory=list)
    formulation_components: list[FormulationComponent] = Field(default_factory=list)
    procedures: list[SynthesisProcedure] = Field(default_factory=list)
    test_methods: list[TestMethod] = Field(default_factory=list)
    measurements: list[Measurement] = Field(default_factory=list)
    characterization_observations: list[CharacterizationObservation] = Field(default_factory=list)
    reaction_schemes: list[ReactionScheme] = Field(default_factory=list)
    literature_claims: list[LiteratureClaim] = Field(default_factory=list)
    provenance: list[Provenance] = Field(default_factory=list)
    review_decisions: list[ReviewDecision] = Field(default_factory=list)
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    extraction_tasks: list[ExtractionTaskRecord] = Field(default_factory=list)
    procedure_branches: list[ProcedureBranch] = Field(default_factory=list)
    record_lineage: list[RecordLineage] = Field(default_factory=list)
    table_cells: list[TableCell] = Field(default_factory=list)
    categorical_measurements: list[CategoricalMeasurement] = Field(default_factory=list)
    gold_validation: list[GoldValidation] = Field(default_factory=list)
    visual_observations: list[VisualObservation] = Field(default_factory=list)
    evidence_anchors: list[EvidenceAnchor] = Field(default_factory=list)
    document_metadata_facts: list[DocumentMetadataFact] = Field(default_factory=list)
    formulation_facts: list[FormulationFact] = Field(default_factory=list)
    derived_features: list[DerivedFeature] = Field(default_factory=list)
    aggregate_statistics: list[AggregateStatistic] = Field(default_factory=list)
    model_metadata: list[ModelMetadata] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_stage_1a_links(self) -> "DocumentPackage":
        for sample in self.samples:
            if not sample.identity_evidence_ids and sample.evidence:
                sample.identity_evidence_ids = [
                    _ensure_evidence_id(anchor) for anchor in sample.evidence
                ]
        for procedure in self.procedures:
            for step in procedure.steps:
                if not step.evidence_ids:
                    step.evidence_ids = [_ensure_evidence_id(step.evidence)]
        for method in self.test_methods:
            if not method.evidence_ids and method.evidence:
                method.evidence_ids = [_ensure_evidence_id(anchor) for anchor in method.evidence]
        for measurement in self.measurements:
            if not measurement.evidence_ids:
                measurement.evidence_ids = [_ensure_evidence_id(measurement.evidence)]
        inline_anchors = [
            *(anchor for sample in self.samples for anchor in sample.evidence),
            *(step.evidence for procedure in self.procedures for step in procedure.steps),
            *(anchor for method in self.test_methods for anchor in method.evidence),
            *(measurement.evidence for measurement in self.measurements),
        ]
        by_evidence_id = {
            _ensure_evidence_id(anchor): anchor
            for anchor in (*self.evidence_anchors, *inline_anchors)
        }
        self.evidence_anchors = list(by_evidence_id.values())
        sample_ids = {sample.sample_id for sample in self.samples}
        method_ids = {method.test_method_id for method in self.test_methods}
        evidence_ids = set(by_evidence_id)

        for sample in self.samples:
            if sample.field_dictionary_version is not None:
                _require_known_evidence(
                    sample.identity_evidence_ids,
                    evidence_ids,
                    sample.sample_id,
                )
                _require_known_evidence(
                    sample.relation_evidence_ids,
                    evidence_ids,
                    sample.sample_id,
                )
            if (
                sample.base_sample_id
                and sample.base_sample_id not in sample_ids
                and sample.inheritance_status != InheritanceStatus.UNRESOLVED
            ):
                raise ValueError(
                    f"Sample {sample.sample_id} references unknown base sample "
                    f"{sample.base_sample_id}"
                )

        for fact in self.formulation_facts:
            if fact.sample_id not in sample_ids:
                raise ValueError(f"FormulationFact {fact.fact_id} references unknown sample")
            _require_known_evidence(fact.evidence_ids, evidence_ids, fact.fact_id)

        for step in (step for procedure in self.procedures for step in procedure.steps):
            if step.field_dictionary_version is not None:
                unknown_samples = set(step.applies_to_sample_ids) - sample_ids
                if unknown_samples:
                    raise ValueError(f"ProcedureStep {step.step_id} references unknown samples")
                _require_known_evidence(step.evidence_ids, evidence_ids, step.step_id)

        for method in self.test_methods:
            if method.field_dictionary_version is not None:
                _require_known_evidence(method.evidence_ids, evidence_ids, method.test_method_id)

        for measurement in self.measurements:
            if measurement.field_dictionary_version is None:
                continue
            if measurement.sample_id not in sample_ids:
                raise ValueError(
                    f"Measurement {measurement.measurement_id} references unknown sample"
                )
            if measurement.test_method_id not in method_ids:
                raise ValueError(
                    f"Measurement {measurement.measurement_id} references unknown test method"
                )
            _require_known_evidence(
                measurement.evidence_ids,
                evidence_ids,
                measurement.measurement_id,
            )

        for document_fact in self.document_metadata_facts:
            _require_known_evidence(
                document_fact.evidence_ids,
                evidence_ids,
                document_fact.fact_id,
            )
        for statistic in self.aggregate_statistics:
            _require_known_evidence(
                statistic.evidence_ids,
                evidence_ids,
                statistic.statistic_id,
            )
        for metadata in self.model_metadata:
            _require_known_evidence(metadata.evidence_ids, evidence_ids, metadata.metadata_id)
        formulation_by_id = {fact.fact_id: fact for fact in self.formulation_facts}
        source_ids = set(formulation_by_id) | {
            measurement.measurement_id
            for measurement in self.measurements
            if measurement.field_dictionary_version is not None
        }
        step_ids = {step.step_id for procedure in self.procedures for step in procedure.steps}
        for feature in self.derived_features:
            if set(feature.input_fact_ids) - source_ids:
                raise ValueError(f"DerivedFeature {feature.feature_id} has unknown input facts")
            if feature.canonical_field_code == "derived.nco_oh_ratio" and any(
                formulation_by_id[input_id].canonical_field_code
                == "formulation.nco_oh_ratio.reported"
                for input_id in feature.input_fact_ids
                if input_id in formulation_by_id
            ):
                raise ValueError(
                    "Calculated NCO/OH cannot use the reported NCO/OH value as an input"
                )
            if set(feature.input_procedure_step_ids) - step_ids:
                raise ValueError(
                    f"DerivedFeature {feature.feature_id} has unknown ProcedureStep inputs"
                )
        return self


def _reject_na_token(value: ScientificValueT) -> ScientificValueT:
    if isinstance(value, str) and value.strip().casefold() in {
        "n/a",
        "na",
        "not available",
        "not applicable",
    }:
        raise ValueError("N/A-like tokens must be represented by missing_reason, not as values")
    return value


def _validate_value_or_missing(
    raw_value: Any,
    normalized_value: Any,
    missing_reason: MissingReason | None,
) -> None:
    if raw_value is None and normalized_value is None and missing_reason is None:
        raise ValueError("Missing values require missing_reason")
    if (raw_value is not None or normalized_value is not None) and missing_reason is not None:
        raise ValueError("A present scientific value cannot also have missing_reason")


def _require_known_evidence(
    referenced_ids: list[str],
    known_ids: set[str],
    entity_id: str,
) -> None:
    unknown = set(referenced_ids) - known_ids
    if unknown:
        raise ValueError(f"{entity_id} references unknown evidence IDs: {sorted(unknown)}")


def _ensure_evidence_id(anchor: EvidenceAnchor) -> str:
    if anchor.evidence_id:
        return anchor.evidence_id
    payload = {
        "document_id": anchor.document_id,
        "pdf_page_index": anchor.pdf_page_index,
        "printed_page_label": anchor.printed_page_label,
        "source_quote": anchor.source_quote,
        "table_id": anchor.table_id,
        "figure_id": anchor.figure_id,
        "section_id": anchor.section_id,
        "evidence_method": anchor.evidence_method,
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    anchor.evidence_id = f"EVD-{digest.upper()}"
    return anchor.evidence_id


def canonical_document_package_payload(package: DocumentPackage) -> dict[str, Any]:
    """Serialize new semantic artifacts with references plus one anchor shape.

    Runtime inline evidence remains available for frozen Pilot code, but the
    returned payload removes ProcedureStep/TestMethod/Measurement inline copies.
    """

    normalized = DocumentPackage.model_validate(package.model_dump(mode="python"))
    payload = normalized.model_dump(mode="json")
    payload["evidence_anchors"] = [
        _canonical_anchor_payload(anchor) for anchor in normalized.evidence_anchors
    ]
    for sample in payload["samples"]:
        sample.pop("evidence", None)
    for procedure in payload["procedures"]:
        for step in procedure["steps"]:
            step.pop("evidence", None)
    for method in payload["test_methods"]:
        method.pop("evidence", None)
    for measurement in payload["measurements"]:
        measurement.pop("evidence", None)
    return payload


def document_package_from_canonical_payload(payload: dict[str, Any]) -> DocumentPackage:
    """Read canonical reference-only payloads through the legacy model shape."""

    compatible = json.loads(json.dumps(payload))
    anchors = {
        str(item["evidence_id"]): _inline_anchor_payload(item)
        for item in compatible.get("evidence_anchors", [])
        if isinstance(item, dict) and item.get("evidence_id")
    }
    for sample in compatible.get("samples", []):
        sample["evidence"] = [
            anchors[evidence_id]
            for evidence_id in sample.get("identity_evidence_ids", [])
            if evidence_id in anchors
        ]
    for procedure in compatible.get("procedures", []):
        for step in procedure.get("steps", []):
            evidence_ids = step.get("evidence_ids", [])
            if evidence_ids:
                step["evidence"] = anchors[evidence_ids[0]]
    for method in compatible.get("test_methods", []):
        method["evidence"] = [
            anchors[evidence_id]
            for evidence_id in method.get("evidence_ids", [])
            if evidence_id in anchors
        ]
    for measurement in compatible.get("measurements", []):
        evidence_ids = measurement.get("evidence_ids", [])
        if evidence_ids:
            measurement["evidence"] = anchors[evidence_ids[0]]
    compatible["evidence_anchors"] = list(anchors.values())
    return DocumentPackage.model_validate(compatible)


def _canonical_anchor_payload(anchor: EvidenceAnchor) -> dict[str, Any]:
    locator = anchor.canonical_locator
    if locator is None:
        locator = CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.PDF_PAGE,
            pdf_page_index=anchor.pdf_page_index,
            source_table_id=anchor.table_id,
            parse_method=anchor.parse_method or anchor.evidence_method,
            ocr_confidence=anchor.ocr_confidence,
        )
    return {
        "evidence_id": _ensure_evidence_id(anchor),
        "document_id": anchor.document_id,
        "printed_page_label": anchor.printed_page_label,
        "source_quote": anchor.source_quote,
        "parse_method": anchor.parse_method or locator.parse_method or anchor.evidence_method,
        "ocr_confidence": anchor.ocr_confidence,
        "evidence_source": anchor.evidence_source.value,
        "locator": locator.model_dump(mode="json", exclude_none=True),
    }


def _inline_anchor_payload(payload: dict[str, Any]) -> dict[str, Any]:
    locator_payload = payload.get("locator")
    locator = (
        CanonicalEvidenceLocator.model_validate(locator_payload)
        if isinstance(locator_payload, dict)
        else None
    )
    return {
        "evidence_id": payload["evidence_id"],
        "document_id": payload["document_id"],
        "pdf_page_index": (
            locator.pdf_page_index
            if locator is not None and locator.pdf_page_index is not None
            else 0
        ),
        "printed_page_label": payload.get("printed_page_label"),
        "source_quote": payload.get("source_quote"),
        "table_id": locator.source_table_id if locator is not None else None,
        "evidence_method": payload.get("parse_method") or "canonical_locator",
        "parse_method": payload.get("parse_method"),
        "ocr_confidence": payload.get("ocr_confidence"),
        "evidence_source": payload.get("evidence_source", "other"),
        "canonical_locator": locator.model_dump(mode="json") if locator else None,
    }
