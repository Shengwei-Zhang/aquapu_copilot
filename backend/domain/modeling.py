"""Schemas for property analytics and baseline modeling."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

PropertyTarget = Literal["dry_peel_n_15mm", "wet_peel_n_15mm", "viscosity_mpas"]
ModelScope = Literal["pre_experiment", "post_characterization"]
ModelDataSource = Literal["synthetic", "file_import"]
ModelSplitStrategy = Literal["random_rows", "grouped_formulation"]


class DescriptiveStatistics(BaseModel):
    """Descriptive values for a selected target."""

    count: int = Field(ge=0)
    mean: float | None
    standard_deviation: float | None
    median: float | None
    minimum: float | None
    maximum: float | None
    q1: float | None
    q3: float | None


class GroupComparison(BaseModel):
    """Target summary for one categorical group."""

    group: str
    count: int = Field(ge=0)
    mean: float | None
    median: float | None
    standard_deviation: float | None


class CorrelationResult(BaseModel):
    """Spearman association with pairwise-complete sample count."""

    feature: str
    coefficient: float
    sample_count: int = Field(ge=2)


class PropertyAnalyticsResponse(BaseModel):
    """Missingness, statistics, groups, and correlations for one target."""

    target: PropertyTarget
    data_source: ModelDataSource = "synthetic"
    total_experiments: int = Field(ge=0)
    available_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    coverage_pct: float = Field(ge=0, le=100)
    statistics: DescriptiveStatistics
    grouped_by: str
    grouped_comparisons: list[GroupComparison]
    correlations: list[CorrelationResult]
    synthetic_data_warning: str


FormalPropertyGrouping = Literal["document_id", "sample", "test_method_id"]


class FormalPropertyOption(BaseModel):
    """One formal Measurement field available for descriptive analysis."""

    field_code: str
    label: str
    total_measurement_count: int = Field(ge=0)
    numeric_measurement_count: int = Field(ge=0)
    units: list[str] = Field(default_factory=list)


class FormalPropertyOptionsResponse(BaseModel):
    """Inventory of analyzable properties from active formal releases."""

    data_source: Literal["formal_reviewed_literature"] = "formal_reviewed_literature"
    active_release_count: int = Field(ge=0)
    total_measurement_count: int = Field(ge=0)
    properties: list[FormalPropertyOption] = Field(default_factory=list)


class FormalMeasurementAnalyticsRow(BaseModel):
    """Traceable formal Measurement included in one analysis."""

    measurement_id: str
    document_id: str
    sample_id: str
    sample_code: str
    test_method_id: str
    field_code: str
    numeric_value: float
    display_unit: str
    raw_value: Any = None
    raw_unit: str | None = None
    normalized_value: Any = None
    normalized_unit: str | None = None
    value_source: str
    evidence_ids: list[str] = Field(default_factory=list)


class FormalPropertyAnalyticsResponse(BaseModel):
    """Evidence-bound descriptive analysis for one formal field and unit."""

    data_source: Literal["formal_reviewed_literature"] = "formal_reviewed_literature"
    field_code: str
    field_label: str
    selected_unit: str
    total_measurement_count: int = Field(ge=0)
    available_count: int = Field(ge=0)
    non_numeric_count: int = Field(ge=0)
    other_unit_count: int = Field(ge=0)
    coverage_pct: float = Field(ge=0, le=100)
    statistics: DescriptiveStatistics
    grouped_by: FormalPropertyGrouping
    grouped_comparisons: list[GroupComparison] = Field(default_factory=list)
    correlations: list[CorrelationResult] = Field(default_factory=list)
    measurements: list[FormalMeasurementAnalyticsRow] = Field(default_factory=list)
    disclaimer: str


class TrainModelRequest(BaseModel):
    """Baseline model training configuration."""

    target: PropertyTarget
    model_scope: ModelScope = "pre_experiment"
    random_seed: int = 42
    data_source: ModelDataSource = "synthetic"
    experiment_ids: list[str] | None = Field(default=None, min_length=1)
    max_holdout_mae: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class ModelMetric(BaseModel):
    """Held-out and cross-validation metrics for one algorithm."""

    algorithm: str
    mae: float
    rmse: float
    r2: float | None
    cv_mae_mean: float
    cv_mae_std: float


class PredictionPoint(BaseModel):
    """One held-out prediction used by diagnostic plots."""

    experiment_id: str
    actual: float
    predicted: float
    residual: float


class FeatureImportance(BaseModel):
    """Transformed feature contribution or tree importance."""

    feature: str
    importance: float = Field(ge=0)


class NumericTrainingRange(BaseModel):
    """Observed training range used for future OOD checks."""

    feature: str
    minimum: float
    maximum: float


class ModelCard(BaseModel):
    """Persisted, reproducible model metadata and diagnostics."""

    model_id: str
    target: PropertyTarget
    model_scope: ModelScope
    data_source: ModelDataSource = "synthetic"
    selected_algorithm: str
    random_seed: int | None = None
    test_standard: str | None = None
    substrate_pair: str | None = None
    created_at: datetime
    sample_count: int = Field(ge=0)
    feature_names: list[str]
    categorical_features: list[str]
    numeric_features: list[str]
    numeric_training_ranges: list[NumericTrainingRange]
    missing_value_strategy: str
    metrics: list[ModelMetric]
    baseline_outperformed: bool
    holdout_baseline_outperformed: bool | None = None
    split_strategy: ModelSplitStrategy = "random_rows"
    training_experiment_ids: list[str] = Field(default_factory=list)
    holdout_experiment_ids: list[str] = Field(default_factory=list)
    training_groups: list[str] = Field(default_factory=list)
    holdout_groups: list[str] = Field(default_factory=list)
    max_holdout_mae: float | None = None
    meets_mae_threshold: bool | None = None
    reliability_warning: str
    predictions: list[PredictionPoint]
    feature_importance: list[FeatureImportance]
    artifact_path: str
    data_version: str
    synthetic_data_warning: str


class ModelSummary(BaseModel):
    """Compact persisted model inventory row."""

    model_id: str
    target: str
    model_scope: str
    data_source: ModelDataSource = "synthetic"
    selected_algorithm: str
    created_at: datetime
    sample_count: int
    baseline_outperformed: bool


class ModelListResponse(BaseModel):
    """Persisted model inventory."""

    total: int = Field(ge=0)
    items: list[ModelSummary]
