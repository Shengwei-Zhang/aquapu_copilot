"""Unified review-first schemas for text, tables, figures, and procedures."""

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

UNIFIED_SCHEMA_VERSION = "unified-multimodal-v1"
UNIFIED_V2_SCHEMA_VERSION = "unified-literature-pilot-correction-v2"
UNIFIED_V3_SCHEMA_VERSION = "unified-literature-semantic-gold-v3"
UNIFIED_V31_SCHEMA_VERSION = "unified-literature-semantic-hardening-v3.1"
UNIFIED_V311_SCHEMA_VERSION = "unified-literature-pilot-finalization-v3.1.1"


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


class EvidenceAnchor(BaseModel):
    document_id: str
    pdf_page_index: int = Field(ge=0)
    printed_page_label: str | None = None
    source_quote: str | None = None
    table_id: str | None = None
    figure_id: str | None = None
    section_id: str | None = None
    evidence_method: str
    provider_page_number: int | None = None
    prompt_version: str | None = None
    schema_version: str = UNIFIED_V2_SCHEMA_VERSION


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

    @model_validator(mode="after")
    def require_explicit_identity(self) -> "Sample":
        allowed = {"exact_sample_code", "formulation_table_position", "explicit_variable_level"}
        if self.creation_basis not in allowed:
            raise ValueError("Sample requires an explicit code, table position, or variable level")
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


class Measurement(BaseModel):
    measurement_id: str
    document_id: str
    sample_id: str
    test_method_id: str | None = None
    property_name: str
    raw_value: float | str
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
