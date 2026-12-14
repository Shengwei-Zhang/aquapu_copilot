"""SQLModel persistence entities for structured R&D data."""

from datetime import date, datetime

from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel


class Experiment(SQLModel, table=True):
    """Top-level experiment identity and traceability metadata."""

    __tablename__ = "experiments"

    experiment_id: str = Field(primary_key=True, max_length=64)
    experiment_date: date | None = None
    formulation_family: str | None = Field(default=None, index=True, max_length=100)
    substrate_a: str | None = Field(default=None, index=True, max_length=100)
    substrate_b: str | None = Field(default=None, index=True, max_length=100)
    operator: str | None = Field(default=None, max_length=100)
    source_type: str = Field(index=True, max_length=50)
    source_id: str | None = Field(default=None, max_length=255)
    notes: str | None = None
    data_quality_status: str = Field(index=True, max_length=30)


class FormulationComponent(SQLModel, table=True):
    """One material used in an experiment formulation."""

    __tablename__ = "formulation_components"
    __table_args__ = (
        UniqueConstraint(
            "experiment_id",
            "component_name",
            "component_role",
            name="uq_experiment_component",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    experiment_id: str = Field(foreign_key="experiments.experiment_id", index=True)
    component_name: str = Field(max_length=150)
    component_role: str = Field(index=True, max_length=50)
    mass_g: float | None = None
    solids_mass_g: float | None = None
    wt_pct_total: float | None = None
    wt_pct_solids: float | None = None
    equivalent_weight: float | None = None
    functional_group: str | None = Field(default=None, max_length=30)
    functionality: float | None = None
    smiles: str | None = None
    supplier_grade: str | None = Field(default=None, max_length=100)


class ImportedComponentAmount(SQLModel, table=True):
    """Reported ingredient quantities and grade details for structured file imports."""

    __tablename__ = "imported_component_amounts"
    experiment_id: str = Field(primary_key=True, foreign_key="experiments.experiment_id")
    component_name: str = Field(primary_key=True, max_length=150)
    component_role: str = Field(primary_key=True, max_length=50)
    reported_amount: float
    reported_unit: str
    volume_ml: float | None = None
    expanded_name: str | None = None
    mn_g_mol: float | None = None


class ProcessConditions(SQLModel, table=True):
    """Planned and observed synthesis and bonding conditions."""

    __tablename__ = "process_conditions"

    experiment_id: str = Field(
        primary_key=True,
        foreign_key="experiments.experiment_id",
    )
    nco_oh_ratio: float | None = None
    prepolymer_temperature_c: float | None = None
    prepolymer_time_min: float | None = None
    residual_nco_pct: float | None = None
    neutralization_degree_pct: float | None = None
    neutralization_temperature_c: float | None = None
    dispersion_temperature_c: float | None = None
    dispersion_speed_rpm: float | None = None
    water_addition_time_min: float | None = None
    chain_extension_temperature_c: float | None = None
    chain_extension_time_min: float | None = None
    curing_temperature_c: float | None = None
    curing_time_min: float | None = None
    coat_weight_g_m2: float | None = None
    drying_temperature_c: float | None = None
    drying_time_min: float | None = None
    activation_temperature_c: float | None = None
    bonding_pressure_mpa: float | None = None
    bonding_time_s: float | None = None
    conditioning_time_h: float | None = None


class CharacterizationResult(SQLModel, table=True):
    """Measured formulation and adhesive properties."""

    __tablename__ = "characterization_results"

    experiment_id: str = Field(
        primary_key=True,
        foreign_key="experiments.experiment_id",
    )
    solid_content_pct: float | None = None
    ph: float | None = None
    viscosity_mpas: float | None = None
    viscosity_temperature_c: float | None = None
    particle_size_nm: float | None = None
    zeta_potential_mv: float | None = None
    tg_c: float | None = None
    melting_temperature_c: float | None = None
    tensile_strength_mpa: float | None = None
    elongation_pct: float | None = None
    shore_hardness: float | None = None
    dry_peel_n_15mm: float | None = None
    wet_peel_n_15mm: float | None = None
    lap_shear_mpa: float | None = None
    water_absorption_pct: float | None = None
    open_time_min: float | None = None
    heat_resistance_c: float | None = None
    failure_mode: str | None = Field(default=None, max_length=100)
    test_standard: str | None = Field(default=None, max_length=100)
    replicate_count: int | None = None
    standard_deviation: float | None = None


class ProvenanceRecord(SQLModel, table=True):
    """Source-level traceability for extracted or generated values."""

    __tablename__ = "provenance_records"

    record_id: str = Field(primary_key=True, max_length=100)
    experiment_id: str | None = Field(
        default=None,
        foreign_key="experiments.experiment_id",
        index=True,
    )
    source_document: str = Field(max_length=255)
    page_number: int | None = None
    source_text: str | None = None
    extraction_method: str = Field(max_length=50)
    extraction_confidence: float | None = None
    reviewed_by: str | None = Field(default=None, max_length=100)
    reviewed_at: datetime | None = None


class ExtractionJob(SQLModel, table=True):
    """One resumable metadata or experiment extraction operation."""

    __tablename__ = "extraction_jobs"

    job_id: str = Field(primary_key=True, max_length=100)
    document_id: str = Field(index=True, max_length=100)
    task_type: str = Field(index=True, max_length=50)
    status: str = Field(index=True, max_length=30)
    model_name: str = Field(max_length=100)
    prompt_version: str = Field(max_length=100)
    schema_version: str = Field(max_length=100)
    created_at: datetime = Field(index=True)
    completed_at: datetime | None = None
    error_type: str | None = Field(default=None, max_length=100)


class DocumentMetadataExtractionRecord(SQLModel, table=True):
    """Queryable field-level metadata review record."""

    __tablename__ = "document_metadata_extractions"

    extraction_id: str = Field(primary_key=True, max_length=150)
    document_id: str = Field(index=True, max_length=100)
    field_name: str = Field(index=True, max_length=100)
    raw_value_json: str | None = None
    normalized_value_json: str | None = None
    status: str = Field(index=True, max_length=30)
    confidence: float
    source_quote: str | None = None
    page_number: int | None = None
    table_id: str | None = Field(default=None, max_length=150)
    extraction_method: str = Field(max_length=100)
    review_status: str = Field(index=True, max_length=30)
    reviewed_value_json: str | None = None
    reviewed_by: str | None = Field(default=None, max_length=100)
    reviewed_at: datetime | None = None


class LiteratureExperimentExtractionRecord(SQLModel, table=True):
    """Queryable top-level experiment extraction awaiting review."""

    __tablename__ = "literature_experiment_extractions"

    extraction_id: str = Field(primary_key=True, max_length=150)
    document_id: str = Field(index=True, max_length=100)
    source_experiment_id: str | None = Field(default=None, index=True, max_length=150)
    experiment_name: str | None = Field(default=None, max_length=255)
    formulation_family: str | None = Field(default=None, max_length=150)
    overall_confidence: float
    review_status: str = Field(index=True, max_length=30)
    artifact_path: str = Field(max_length=500)
    artifact_index: int
    created_at: datetime = Field(index=True)
    reviewed_by: str | None = Field(default=None, max_length=100)
    reviewed_at: datetime | None = None


class FieldExtractionRecord(SQLModel, table=True):
    """Queryable experiment component/process/property field."""

    __tablename__ = "field_extractions"

    field_id: str = Field(primary_key=True, max_length=180)
    extraction_id: str = Field(
        foreign_key="literature_experiment_extractions.extraction_id",
        index=True,
    )
    field_path: str = Field(index=True, max_length=255)
    raw_value_json: str | None = None
    normalized_value_json: str | None = None
    raw_unit: str | None = Field(default=None, max_length=50)
    normalized_unit: str | None = Field(default=None, max_length=50)
    status: str = Field(index=True, max_length=30)
    confidence: float
    source_quote: str | None = None
    page_number: int | None = None
    table_id: str | None = Field(default=None, max_length=150)
    extraction_method: str = Field(max_length=100)
    review_status: str = Field(index=True, max_length=30)


class ExtractionReviewRecord(SQLModel, table=True):
    """Append-only human review decision and optional edited value."""

    __tablename__ = "extraction_reviews"

    review_id: str = Field(primary_key=True, max_length=180)
    extraction_id: str = Field(index=True, max_length=150)
    field_path: str | None = Field(default=None, index=True, max_length=255)
    status: str = Field(index=True, max_length=30)
    original_value_json: str | None = None
    reviewed_value_json: str | None = None
    reviewed_by: str = Field(max_length=100)
    reviewed_at: datetime = Field(index=True)
    notes: str | None = None


class KnowledgeDocument(SQLModel, table=True):
    """Metadata for a source document indexed in the vector store."""

    __tablename__ = "knowledge_documents"

    document_id: str = Field(primary_key=True, max_length=100)
    title: str = Field(index=True, max_length=255)
    filename: str = Field(max_length=255)
    document_type: str = Field(index=True, max_length=50)
    collection_name: str = Field(index=True, max_length=80)
    publication_year: int | None = Field(default=None, index=True)
    source_path: str = Field(max_length=500)
    content_sha256: str = Field(max_length=64)
    chunk_count: int
    metadata_json: str = "{}"
    ingested_at: datetime


class TrainedModel(SQLModel, table=True):
    """Inventory metadata for a persisted exploratory model artifact."""

    __tablename__ = "trained_models"

    model_id: str = Field(primary_key=True, max_length=150)
    target: str = Field(index=True, max_length=50)
    model_scope: str = Field(index=True, max_length=50)
    selected_algorithm: str = Field(max_length=50)
    created_at: datetime = Field(index=True)
    sample_count: int
    baseline_outperformed: bool
    artifact_path: str = Field(max_length=500)
    model_card_json: str


class GeneratedReport(SQLModel, table=True):
    """Persisted Markdown report metadata and immutable content."""

    __tablename__ = "generated_reports"

    report_id: str = Field(primary_key=True, max_length=150)
    report_type: str = Field(index=True, max_length=50)
    title: str = Field(max_length=255)
    created_at: datetime = Field(index=True)
    markdown_content: str
    artifact_path: str = Field(max_length=500)
    source_references_json: str = "[]"


class LiteratureRelease(SQLModel, table=True):
    """One explicitly human-approved, immutable Literature V2 release."""

    __tablename__ = "literature_releases"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "package_sha256",
            name="uq_literature_release_document_package",
        ),
    )

    release_id: str = Field(primary_key=True, max_length=100)
    document_id: str = Field(index=True, max_length=100)
    source_sha256: str = Field(index=True, max_length=64)
    package_sha256: str = Field(index=True, max_length=64)
    review_revision_id: str = Field(max_length=160)
    review_artifact_path: str = Field(max_length=750)
    reviewer: str = Field(max_length=100)
    status: str = Field(index=True, max_length=40)
    entity_count: int = 0
    evidence_count: int = 0
    vector_indexed_count: int = 0
    manifest_json: str = "{}"
    created_at: datetime = Field(index=True)
    released_at: datetime | None = Field(default=None, index=True)


class LiteratureEntityRecord(SQLModel, table=True):
    """Versioned formal entity from a reviewed Literature V2 package."""

    __tablename__ = "literature_entities"
    __table_args__ = (
        UniqueConstraint(
            "release_id",
            "entity_type",
            "entity_id",
            name="uq_literature_release_entity",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    release_id: str = Field(foreign_key="literature_releases.release_id", index=True)
    document_id: str = Field(index=True, max_length=100)
    entity_type: str = Field(index=True, max_length=50)
    entity_id: str = Field(index=True, max_length=180)
    sample_id: str | None = Field(default=None, index=True, max_length=180)
    test_method_id: str | None = Field(default=None, index=True, max_length=180)
    canonical_field_code: str | None = Field(default=None, index=True, max_length=180)
    evidence_ids_json: str = "[]"
    searchable_text: str
    payload_json: str


class LiteratureEvidenceRecord(SQLModel, table=True):
    """Canonical evidence copied into one immutable literature release."""

    __tablename__ = "literature_evidence"
    __table_args__ = (
        UniqueConstraint(
            "release_id",
            "evidence_id",
            name="uq_literature_release_evidence",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    release_id: str = Field(foreign_key="literature_releases.release_id", index=True)
    document_id: str = Field(index=True, max_length=100)
    evidence_id: str = Field(index=True, max_length=180)
    page_number: int | None = Field(default=None, index=True)
    table_id: str | None = Field(default=None, index=True, max_length=180)
    cell_ref: str | None = Field(default=None, max_length=100)
    source_quote: str
    locator_json: str
