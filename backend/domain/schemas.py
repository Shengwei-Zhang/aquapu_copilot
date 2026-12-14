"""Explicit API schemas for experiment reads."""

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from backend.services.material_normalization import MaterialIdentityRecord


class ComponentRead(BaseModel):
    """Public formulation component representation."""

    model_config = ConfigDict(from_attributes=True)

    component_name: str
    component_role: str
    mass_g: float | None
    solids_mass_g: float | None
    wt_pct_total: float | None
    wt_pct_solids: float | None
    equivalent_weight: float | None
    functional_group: str | None
    functionality: float | None
    smiles: str | None
    supplier_grade: str | None
    reported_amount: float | None = None
    reported_unit: str | None = None
    volume_ml: float | None = None
    expanded_name: str | None = None
    mn_g_mol: float | None = None
    material_identity: MaterialIdentityRecord | None = None


class ProcessConditionsRead(BaseModel):
    """Public synthesis and bonding conditions."""

    model_config = ConfigDict(from_attributes=True)

    nco_oh_ratio: float | None
    prepolymer_temperature_c: float | None
    prepolymer_time_min: float | None
    residual_nco_pct: float | None
    neutralization_degree_pct: float | None
    neutralization_temperature_c: float | None
    dispersion_temperature_c: float | None
    dispersion_speed_rpm: float | None
    water_addition_time_min: float | None
    chain_extension_temperature_c: float | None
    chain_extension_time_min: float | None
    curing_temperature_c: float | None
    curing_time_min: float | None
    coat_weight_g_m2: float | None
    drying_temperature_c: float | None
    drying_time_min: float | None
    activation_temperature_c: float | None
    bonding_pressure_mpa: float | None
    bonding_time_s: float | None
    conditioning_time_h: float | None


class CharacterizationResultRead(BaseModel):
    """Public measured-property representation."""

    model_config = ConfigDict(from_attributes=True)

    solid_content_pct: float | None
    ph: float | None
    viscosity_mpas: float | None
    viscosity_temperature_c: float | None
    particle_size_nm: float | None
    zeta_potential_mv: float | None
    tg_c: float | None
    melting_temperature_c: float | None
    tensile_strength_mpa: float | None
    elongation_pct: float | None
    shore_hardness: float | None
    dry_peel_n_15mm: float | None
    wet_peel_n_15mm: float | None
    lap_shear_mpa: float | None
    water_absorption_pct: float | None
    open_time_min: float | None
    heat_resistance_c: float | None
    failure_mode: str | None
    test_standard: str | None
    replicate_count: int | None
    standard_deviation: float | None


class ExperimentSummary(BaseModel):
    """Compact experiment row used by search results."""

    experiment_id: str
    experiment_date: date | None
    formulation_family: str | None
    substrate_a: str | None
    substrate_b: str | None
    source_type: str = "synthetic"
    data_quality_status: str
    polyol: str | None
    diisocyanate: str | None
    nco_oh_ratio: float | None
    solid_content_pct: float | None
    viscosity_mpas: float | None
    dry_peel_n_15mm: float | None
    wet_peel_n_15mm: float | None


class ExperimentDetail(BaseModel):
    """Complete structured experiment response."""

    experiment_id: str
    experiment_date: date | None
    formulation_family: str | None
    substrate_a: str | None
    substrate_b: str | None
    operator: str | None
    source_type: str
    source_id: str | None
    notes: str | None
    data_quality_status: str
    components: list[ComponentRead]
    process_conditions: ProcessConditionsRead | None
    characterization_results: CharacterizationResultRead | None


class ExperimentListResponse(BaseModel):
    """Paginated experiment search response."""

    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    items: list[ExperimentSummary]


class NumericRange(BaseModel):
    """Observed minimum and maximum for a filterable numeric field."""

    minimum: float | None
    maximum: float | None


class ExperimentFilterOptions(BaseModel):
    """Distinct filter values and observed numeric ranges."""

    formulation_families: list[str]
    substrates: list[str]
    polyols: list[str]
    diisocyanates: list[str]
    source_types: list[str] = Field(default_factory=list)
    data_quality_statuses: list[str]
    nco_oh_ratio: NumericRange
    solid_content_pct: NumericRange
    viscosity_mpas: NumericRange


class SimilarExperiment(BaseModel):
    """One nearest historical experiment with an interpretable distance."""

    experiment: ExperimentSummary
    similarity_score: float = Field(ge=0, le=1)
    distance: float = Field(ge=0)
    shared_numeric_features: int = Field(ge=0)
    matching_categories: list[str]
    differing_categories: list[str]


class SimilarExperimentsResponse(BaseModel):
    """Ranked experiment neighbors and the feature basis used."""

    query_experiment_id: str
    feature_basis: list[str]
    items: list[SimilarExperiment]
