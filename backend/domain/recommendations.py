"""Schemas for bounded next-experiment recommendations."""

from pydantic import BaseModel, Field, model_validator


class VariableRange(BaseModel):
    """User-approved numeric search interval."""

    feature: str
    minimum: float
    maximum: float

    @model_validator(mode="after")
    def validate_order(self) -> "VariableRange":
        if self.minimum > self.maximum:
            msg = f"Minimum exceeds maximum for {self.feature}."
            raise ValueError(msg)
        return self


class RecommendationRequest(BaseModel):
    """Constraints and objectives for bounded candidate generation."""

    substrate_a: str = Field(min_length=1, max_length=100)
    substrate_b: str = Field(min_length=1, max_length=100)
    minimum_dry_peel_n_15mm: float = Field(default=4.5, ge=0)
    minimum_wet_peel_n_15mm: float = Field(default=2.5, ge=0)
    viscosity_min_mpas: float = Field(default=500, ge=0)
    viscosity_max_mpas: float = Field(default=5000, ge=0)
    minimum_solid_content_pct: float = Field(default=35, ge=0, le=100)
    approved_polyols: list[str] = Field(min_length=1)
    approved_diisocyanates: list[str] = Field(min_length=1)
    allow_crosslinker: bool = False
    variable_ranges: list[VariableRange] = Field(default_factory=list)
    candidate_pool_size: int = Field(default=1000, ge=100, le=5000)
    random_seed: int = 42

    @model_validator(mode="after")
    def validate_windows(self) -> "RecommendationRequest":
        if self.viscosity_min_mpas > self.viscosity_max_mpas:
            msg = "Viscosity minimum must not exceed maximum."
            raise ValueError(msg)
        names = [item.feature for item in self.variable_ranges]
        if len(names) != len(set(names)):
            msg = "Variable range features must be unique."
            raise ValueError(msg)
        return self


class PredictedProperty(BaseModel):
    """One model prediction with an empirical uncertainty estimate."""

    value: float
    uncertainty: float = Field(ge=0)
    model_id: str


class HistoricalNeighbor(BaseModel):
    """Nearest structured experiment supporting a candidate."""

    experiment_id: str
    similarity_score: float = Field(ge=0, le=1)
    dry_peel_n_15mm: float | None
    wet_peel_n_15mm: float | None
    viscosity_mpas: float | None


class RecommendationCandidate(BaseModel):
    """One bounded and ranked next-experiment hypothesis."""

    candidate_id: str
    substrate_pair: str
    formulation_variables: dict[str, str | float]
    process_variables: dict[str, float]
    estimated_solid_content_pct: float
    predicted_dry_peel: PredictedProperty
    predicted_wet_peel: PredictedProperty
    predicted_viscosity: PredictedProperty
    combined_score: float
    out_of_distribution_score: float = Field(ge=0, le=1)
    nearest_historical_experiments: list[HistoricalNeighbor]
    main_evidence: list[str]
    major_assumptions: list[str]
    risk_flags: list[str]
    recommended_validation_tests: list[str]


class RecommendationResponse(BaseModel):
    """Auditable recommendation result and generation summary."""

    generated_candidates: int = Field(ge=0)
    valid_candidates: int = Field(ge=0)
    selected_candidates: list[RecommendationCandidate]
    model_ids: dict[str, str]
    search_method: str
    disclaimer: str
